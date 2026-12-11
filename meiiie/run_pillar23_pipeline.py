"""1-Command Pillar 2 & Pillar 3 Post-Training Pipeline for Meiiie-1B v4.

Runs immediately once `best_base.pt` (25.00B tokens) finishes pretraining:
  Stage 0: Cross-lab UTF-8 BPB probe (`evaluate_cross_lab_bpb_texts`)
  Stage 1: Optional 2K -> 4K RoPE context length extension (theta scaling)
  Stage 2: 1-Epoch Assistant-only SFT v11 (`run_sft_stage`, Meiiie-1B v4 identity + anti-slop)
  Stage 3: Cadence-9B On-Policy Contrastive SimPO v6 (mines live SFT drafts as `rejected` vs
           pure Vietnamese pre-2022/literary `chosen` targets + curated `simpo_v6`)
  Stage 4: MiniMax CISPO Verifier RLVR (`run_grpo(..., use_cispo=True, clip_eps_low=0.2,
           clip_eps_high=0.28, kl_coef=0.02, use_naturalness_gate=True)`) on Math, Python AST,
           Causal STEM MCQ, Luc Bat, Format, Grounded & State Tracking verifiers.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from meiiie.build_sft_v11 import MIXED_ENGLISH_STUTTER_RE
from meiiie.chat_format import decode_assistant_reply, format_messages_prompt, get_stop_token_ids
from meiiie.config import MeiiieConfig
from meiiie.eval_vn import (
    cadence_byte_and_slop_audit,
    detect_subject_opener_repetition,
    evaluate_cross_lab_bpb_texts,
)
from meiiie.model import MeiiieV2, build_rope_cache
from meiiie.post_train import (
    _amp_context,
    _make_adamw,
    rlvr_passed,
    rlvr_prompt_text,
    run_grpo,
    run_sft_stage,
    run_simpo_stage,
)
from meiiie.tokenizer_v2 import KIEU_BENCHMARK
from meiiie.verifiers_vn import _FILLER as _ROBOTIC_FILLER_RE, dispatch_rlvr_reward


def _load_base_state_dict(model: MeiiieV2, state_dict: dict[str, torch.Tensor]) -> None:
    """Strictly load a base checkpoint, stripping any torch.compile `_orig_mod.` prefix."""
    cleaned = {
        (k[10:] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }
    res = model.load_state_dict(cleaned, strict=False)
    # Only non-persistent RoPE caches are allowed to be missing/unexpected
    bad_missing = [k for k in res.missing_keys if k not in {"rope_cos", "rope_sin"}]
    bad_unexpected = [k for k in res.unexpected_keys if k not in {"rope_cos", "rope_sin"}]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Base checkpoint key mismatch: missing={bad_missing[:6]}, unexpected={bad_unexpected[:6]}"
        )


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def save_checkpoint(model: MeiiieV2, out_path: Path, meta: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": model.cfg.to_dict(),
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(out_path)


def extend_model_context_length(
    model: MeiiieV2,
    *,
    target_seq_len: int = 4096,
    new_rope_theta: float = 500_000.0,
) -> MeiiieV2:
    """Extend RoPE context window cleanly (e.g. 2048 -> 4096) without touching learned weights."""
    if target_seq_len <= model.cfg.max_seq_len:
        return model
    model.cfg.max_seq_len = int(target_seq_len)
    model.cfg.rope_theta = float(new_rope_theta)
    device = next(model.parameters()).device
    cos, sin = build_rope_cache(model.cfg.max_seq_len, model.cfg.head_dim, model.cfg.rope_theta, device=device)
    model.register_buffer("rope_cos", cos, persistent=False)
    model.register_buffer("rope_sin", sin, persistent=False)
    return model


def run_4k_context_adaptation(
    model: MeiiieV2,
    adapt_bin: Path,
    device: torch.device,
    *,
    target_seq_len: int = 4096,
    new_rope_theta: float = 500_000.0,
    steps: int = 300,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 5e-5,
    seed: int = 20261209,
) -> dict:
    """Run real long-context RoPE continued pretraining after extending 2K -> 4K.

    Prevents zero-shot perplexity degradation when shifting `rope_theta` (100k -> 500k)
    by adapting the model on packed `uint16` token streams at `target_seq_len`.
    """
    extend_model_context_length(model, target_seq_len=target_seq_len, new_rope_theta=new_rope_theta)
    arr = np.memmap(adapt_bin, dtype=np.uint16, mode="r")
    seq_len = int(model.cfg.max_seq_len)
    chunk_len = seq_len + 1
    n_chunks = len(arr) // chunk_len
    if n_chunks < 1:
        raise ValueError(f"adapt_bin {adapt_bin} has {len(arr)} tokens, need >= {chunk_len}")

    rng = random.Random(seed)
    opt = _make_adamw(model, lr=lr, weight_decay=0.01)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model.train()
    losses: list[float] = []
    warmup = max(1, int(0.08 * steps))

    for step in range(steps):
        if step < warmup:
            cur_lr = lr * float(step + 1) / float(warmup)
        else:
            frac = (step - warmup) / max(steps - warmup - 1, 1)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(max(1, grad_accum)):
            xs = []
            ys = []
            for _b in range(batch_size):
                idx = rng.randrange(0, n_chunks)
                sl = np.asarray(arr[idx * chunk_len : (idx + 1) * chunk_len], dtype=np.int64)
                xs.append(sl[:-1])
                ys.append(sl[1:])
            x = torch.from_numpy(np.stack(xs)).to(device=device, dtype=torch.long)
            y = torch.from_numpy(np.stack(ys)).to(device=device, dtype=torch.long)
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(x, y, respect_doc_boundaries=False, ignore_index_present=False, return_logits=False)["loss"]
            else:
                loss = model(x, y, respect_doc_boundaries=False, ignore_index_present=False, return_logits=False)["loss"]
            scaled = loss / max(1, grad_accum)
            if not torch.isfinite(scaled):
                raise RuntimeError(f"Non-finite 4K adaptation loss at step {step+1}: {loss.item()}")
            scaled.backward()
            step_loss += float(loss.detach().item()) / max(1, grad_accum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(step_loss)
        if step == 0 or (step + 1) % max(1, steps // 10) == 0 or step + 1 == steps:
            print(f"[4K-Adapt] step {step+1}/{steps} | loss={step_loss:.4f} | lr={cur_lr:.2e}", flush=True)

    return {
        "stage": "context_4k_adaptation",
        "target_seq_len": seq_len,
        "rope_theta": float(model.cfg.rope_theta),
        "steps": steps,
        "tokens_seen": int(steps * batch_size * max(1, grad_accum) * seq_len),
        "first_loss": round(losses[0], 4),
        "last_loss": round(losses[-1], 4),
    }


def detect_span_repetition_loop(text: str, *, min_span_words: int = 2, max_span_words: int = 12, min_repeats: int = 3) -> bool:
    """Detect LFM3/Antidoom-style contiguous span repetition loops even in short generations."""
    stripped = re.sub(r"```.*?```|\$[^$\n]+\$", " ", text or "", flags=re.DOTALL)
    words = re.findall(r"[^\W_]+", stripped.casefold())
    n = len(words)
    if n < min_span_words * min_repeats:
        return False
    upper = min(max_span_words, n // min_repeats)
    for span in range(min_span_words, upper + 1):
        for i in range(0, n - span * min_repeats + 1):
            chunk = words[i : i + span]
            if all(words[i + k * span : i + (k + 1) * span] == chunk for k in range(1, min_repeats)):
                return True
    return False


def audit_humanities_draft_failure(draft: str) -> tuple[bool, list[str]]:
    """Detect real humanities/literary draft failures (slop, loops, stutter) with 0% foreign teacher."""
    text = (draft or "").strip()
    reasons: list[str] = []
    if len(text) < 12:
        reasons.append("too_short")
    audit = cadence_byte_and_slop_audit(text)
    if not audit["passed"]:
        reasons.extend(audit["issues"])
    if detect_span_repetition_loop(text):
        reasons.append("span_repetition_loop")
    if detect_subject_opener_repetition(text):
        reasons.append("subject_opener_repetition")
    if MIXED_ENGLISH_STUTTER_RE.search(text):
        reasons.append("english_stutter")
    if _ROBOTIC_FILLER_RE.search(text):
        reasons.append("robotic_filler")
    return len(reasons) > 0, reasons


@torch.no_grad()
def mine_onpolicy_simpo_pairs(
    model: MeiiieV2,
    tok,
    seeds: list[dict],
    device: torch.device,
    *,
    max_pairs: int = 400,
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    top_p: float = 0.9,
    failure_upsample: int = 2,
    seed: int = 20261209,
) -> list[dict]:
    """Cadence-9B + Capability-Aware Failure Mining for pure Vietnamese Humanities SimPO v6.

    Upsamples on-policy drafts where the SFT model exhibits AI slop, trigram repetition loops,
    or mixed-English stutter so SimPO concentrates updates on real defects without foreign teachers.
    """
    rng = random.Random(seed)
    pool = list(seeds)
    rng.shuffle(pool)
    eos_id = tok.token_to_id("<eos>") or 3
    stop_ids = get_stop_token_ids(tok)
    mined: list[dict] = []
    upsample_n = max(1, int(failure_upsample))
    amp_ctx = _amp_context(device)
    model.eval()
    for row in pool:
        if len(mined) >= max_pairs:
            break
        msgs = row.get("messages") or []
        chosen = str(row.get("chosen", "")).strip()
        if not msgs or not chosen:
            continue
        prompt_text = format_messages_prompt(msgs, domain_tag=row.get("domain_tag", "<|hoithoai|>"))
        p_ids = tok.encode(prompt_text, add_special_tokens=False).ids
        if not p_ids or len(p_ids) >= model.cfg.max_seq_len - 16:
            continue
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        with amp_ctx:
            gen = model.generate(
                x,
                max_new_tokens=min(max_new_tokens, model.cfg.max_seq_len - len(p_ids)),
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=1.05,
                eos_token_id=eos_id,
                stop_token_ids=stop_ids,
                use_cache=True,
            )
        draft = decode_assistant_reply(tok, gen[0, len(p_ids) :].tolist()).strip()
        if not draft or draft.lower() == chosen.lower():
            continue
        is_fail, reasons = audit_humanities_draft_failure(draft)
        pair = {
            "domain_tag": row.get("domain_tag", "<|hoithoai|>"),
            "messages": msgs,
            "chosen": chosen,
            "rejected": draft,
            "source": f"onpolicy_fail_{row.get('source', 'cadence')}" if is_fail else f"onpolicy_{row.get('source', 'cadence')}",
            "failure_reasons": reasons,
        }
        copies = upsample_n if is_fail else 1
        for _ in range(copies):
            if len(mined) >= max_pairs:
                break
            mined.append(dict(pair))
    return mined


@torch.no_grad()
def mine_rlvr_failure_curriculum(
    model: MeiiieV2,
    tok,
    rlvr_rows: list[dict],
    device: torch.device,
    *,
    probe_n: int = 160,
    max_new_tokens: int = 128,
    failure_upsample: int = 2,
    seed: int = 20261209,
) -> tuple[list[dict], dict]:
    """Capability-Aware STEM/Verifier Failure Mining before MiniMax CISPO RLVR.

    Probes `probe_n` prompts with deterministic verifiers and upsamples failed items (`reward <= 0`)
    so RLVR spends GPU compute on unsolved STEM/verifier weaknesses rather than easy solved prompts.
    """
    if probe_n <= 0 or not rlvr_rows:
        return list(rlvr_rows), {"probed": 0, "failed": 0, "upsampled_added": 0}
    rng = random.Random(seed)
    indices = list(range(len(rlvr_rows)))
    rng.shuffle(indices)
    probe_indices = indices[: min(probe_n, len(rlvr_rows))]
    eos_id = tok.token_to_id("<eos>") or 3
    stop_ids = get_stop_token_ids(tok)
    extra: list[dict] = []
    failed_count = 0
    probed_actual = 0
    extra_copies = max(0, int(failure_upsample) - 1)
    amp_ctx = _amp_context(device)
    model.eval()

    for idx in probe_indices:
        row = rlvr_rows[idx]
        prompt_text = rlvr_prompt_text(row)
        p_ids = tok.encode(prompt_text, add_special_tokens=False).ids
        if not p_ids or len(p_ids) >= model.cfg.max_seq_len - 16:
            continue
        probed_actual += 1
        row_stop_ids = (eos_id,) if prompt_text.startswith("<|tho|>") else stop_ids
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        with amp_ctx:
            gen = model.generate(
                x,
                max_new_tokens=min(max_new_tokens, model.cfg.max_seq_len - len(p_ids)),
                temperature=0.0,
                top_p=1.0,
                repetition_penalty=1.0,
                eos_token_id=eos_id,
                stop_token_ids=row_stop_ids,
                use_cache=True,
            )
        reply = decode_assistant_reply(tok, gen[0, len(p_ids) :].tolist()).strip()
        reward = float(dispatch_rlvr_reward(reply, row))
        if not rlvr_passed(row, reply, reward):
            failed_count += 1
            for _ in range(extra_copies):
                extra.append(dict(row))

    combined = list(rlvr_rows) + extra
    return combined, {
        "probed": probed_actual,
        "failed": failed_count,
        "upsampled_added": len(extra),
    }


def run_pillar23_pipeline(
    *,
    base_ckpt: Path,
    tokenizer_path: Path,
    sft_train: Path,
    sft_eval: Path,
    simpo_train: Path,
    simpo_seeds: Path | None,
    rlvr_train: Path,
    out_dir: Path,
    device: torch.device,
    extend_4k: bool = False,
    adapt_4k_bin: Path | None = None,
    adapt_4k_steps: int = 300,
    adapt_4k_batch: int = 2,
    adapt_4k_grad_accum: int = 8,
    sft_steps: int = 1200,
    sft_batch: int = 8,
    sft_grad_accum: int = 4,
    sft_lr: float = 6e-5,
    sft_max_len: int = 1024,
    mine_onpolicy_n: int = 250,
    simpo_steps: int = 260,
    simpo_batch: int = 4,
    simpo_lr: float = 2e-5,
    cispo_steps: int = 250,
    cispo_group: int = 4,
    cispo_max_new: int = 128,
    cispo_lr: float = 1.5e-5,
    rlvr_failure_probe_n: int = 160,
    checkpoint_blocks: bool | None = None,
    seed: int = 20261209,
) -> dict:
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    # Fail fast before spending hours in SFT/SimPO if CISPO's required naturalness gate model is missing
    if cispo_steps > 0:
        from meiiie.vn_naturalness_gate import MODEL as _NAT_GATE_MODEL

        if not _NAT_GATE_MODEL.is_file():
            raise FileNotFoundError(
                f"CISPO requires {_NAT_GATE_MODEL} (not in git); copy it before launching Pillar 2/3."
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tokenizer_path))

    obj = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    cfg = MeiiieConfig(**obj["config"])
    model = MeiiieV2(cfg)
    _load_base_state_dict(model, obj["model"])
    model = model.to(device=device)
    model.checkpoint_blocks = (device.type == "cuda") if checkpoint_blocks is None else bool(checkpoint_blocks)
    report: dict = {
        "base_ckpt": str(base_ckpt),
        "base_step": obj.get("step"),
        "checkpoint_blocks": model.checkpoint_blocks,
        "stages": {},
    }
    if extend_4k:
        if adapt_4k_bin is not None and adapt_4k_bin.exists() and adapt_4k_steps > 0:
            adapt_m = run_4k_context_adaptation(
                model,
                adapt_4k_bin,
                device,
                target_seq_len=4096,
                new_rope_theta=500_000.0,
                steps=adapt_4k_steps,
                batch_size=adapt_4k_batch,
                grad_accum=adapt_4k_grad_accum,
                seed=seed,
            )
            report["stages"]["context_4k_adaptation"] = adapt_m
            save_checkpoint(model, out_dir / "meiiie_1b_v4_base_4k.pt", adapt_m)
        else:
            extend_model_context_length(model, target_seq_len=4096, new_rope_theta=500_000.0)

    # Stage 0: Cross-lab UTF-8 BPB on Truyện Kiều probe
    bpb_res = evaluate_cross_lab_bpb_texts(
        model,
        lambda s: tok.encode(s, add_special_tokens=False).ids,
        [KIEU_BENCHMARK],
        device,
        max_seq_len=min(2048, model.cfg.max_seq_len),
    )
    report["stages"]["base_bpb_kieu"] = bpb_res
    print(f"[Pillar23] Base Kieu BPB={bpb_res['bpb']:.4f} (nll={bpb_res['nll_per_token']:.4f})", flush=True)

    # Stage 1: SFT v11 (pass --sft-steps 0 to resume directly into SimPO/CISPO from an existing SFT checkpoint)
    if sft_steps > 0:
        sft_rows = load_jsonl(sft_train)
        sft_ev = load_jsonl(sft_eval) if sft_eval.exists() else []
        sft_m = run_sft_stage(
            model,
            tok,
            sft_rows,
            sft_ev,
            device,
            steps=sft_steps,
            batch_size=sft_batch,
            lr=sft_lr,
            max_len=sft_max_len,
            seed=seed,
            grad_accum=sft_grad_accum,
        )
        report["stages"]["sft_v11"] = sft_m
        save_checkpoint(model, out_dir / "meiiie_1b_v4_sft_v11.pt", sft_m)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Stage 2: Cadence-9B On-Policy Contrastive SimPO v6
    simpo_rows = load_jsonl(simpo_train)
    onpolicy_mined = 0
    if simpo_seeds is not None and simpo_seeds.exists() and mine_onpolicy_n > 0:
        seeds_data = load_jsonl(simpo_seeds)
        mined = mine_onpolicy_simpo_pairs(
            model,
            tok,
            seeds_data,
            device,
            max_pairs=mine_onpolicy_n,
            seed=seed,
        )
        onpolicy_mined = len(mined)
        simpo_rows = simpo_rows + mined
        print(f"[Pillar23] Mined {onpolicy_mined} on-policy SimPO pairs from SFT v11", flush=True)

    simpo_m = run_simpo_stage(
        model,
        tok,
        simpo_rows,
        device,
        steps=simpo_steps,
        batch_size=simpo_batch,
        lr=simpo_lr,
        max_len=min(768, model.cfg.max_seq_len),
        seed=seed + 1,
    )
    simpo_m["onpolicy_mined"] = onpolicy_mined
    report["stages"]["simpo_v6"] = simpo_m
    save_checkpoint(model, out_dir / "meiiie_1b_v4_simpo_v6.pt", simpo_m)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 3: MiniMax CISPO Verifier RLVR (with Capability-Aware STEM/Verifier Failure Mining)
    rlvr_rows = load_jsonl(rlvr_train)
    rlvr_rows, rlvr_mine_stats = mine_rlvr_failure_curriculum(
        model,
        tok,
        rlvr_rows,
        device,
        probe_n=rlvr_failure_probe_n,
        max_new_tokens=cispo_max_new,
        seed=seed + 3,
    )
    cispo_m = run_grpo(
        model,
        tok,
        rlvr_rows,
        device,
        steps=cispo_steps,
        group_size=cispo_group,
        max_new_tokens=cispo_max_new,
        lr=cispo_lr,
        kl_coef=0.02,
        seed=seed + 2,
        use_kv_cache=True,
        use_naturalness_gate=True,
        use_cispo=True,
        clip_eps_low=0.2,
        clip_eps_high=0.28,
        rl_epochs=2,
    )
    cispo_m["failure_curriculum"] = rlvr_mine_stats
    report["stages"]["cispo_rlvr_v1"] = cispo_m
    save_checkpoint(model, out_dir / "meiiie_1b_v4_cispo_v1.pt", cispo_m)

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (out_dir / "pillar23_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Pillar 2 & 3 Post-Training Pipeline for Meiiie-1B v4")
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--sft-train", type=Path, required=True)
    ap.add_argument("--sft-eval", type=Path, required=True)
    ap.add_argument("--simpo-train", type=Path, required=True)
    ap.add_argument("--simpo-seeds", type=Path, default=None)
    ap.add_argument("--rlvr-train", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--extend-4k", action="store_true")
    ap.add_argument("--adapt-4k-bin", type=Path, default=None, help="Packed uint16 .bin shard for real 4K RoPE adaptation")
    ap.add_argument("--adapt-4k-steps", type=int, default=300)
    ap.add_argument("--adapt-4k-batch", type=int, default=2)
    ap.add_argument("--adapt-4k-grad-accum", type=int, default=8)
    ap.add_argument("--sft-steps", type=int, default=1200)
    ap.add_argument("--sft-batch", type=int, default=8)
    ap.add_argument("--sft-grad-accum", type=int, default=4)
    ap.add_argument("--sft-lr", type=float, default=6e-5)
    ap.add_argument("--sft-max-len", type=int, default=1024)
    ap.add_argument("--mine-onpolicy-n", type=int, default=250)
    ap.add_argument("--simpo-steps", type=int, default=260)
    ap.add_argument("--simpo-batch", type=int, default=4)
    ap.add_argument("--simpo-lr", type=float, default=2e-5)
    ap.add_argument("--cispo-steps", type=int, default=250)
    ap.add_argument("--cispo-group", type=int, default=4)
    ap.add_argument("--cispo-max-new", type=int, default=128)
    ap.add_argument("--cispo-lr", type=float, default=1.5e-5)
    ap.add_argument("--rlvr-failure-probe-n", type=int, default=160)
    ap.add_argument("--checkpoint-blocks", action=argparse.BooleanOptionalAction, default=None)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rep = run_pillar23_pipeline(
        base_ckpt=args.base_ckpt,
        tokenizer_path=args.tokenizer,
        sft_train=args.sft_train,
        sft_eval=args.sft_eval,
        simpo_train=args.simpo_train,
        simpo_seeds=args.simpo_seeds,
        rlvr_train=args.rlvr_train,
        out_dir=args.out_dir,
        device=device,
        extend_4k=args.extend_4k,
        adapt_4k_bin=args.adapt_4k_bin,
        adapt_4k_steps=args.adapt_4k_steps,
        adapt_4k_batch=args.adapt_4k_batch,
        adapt_4k_grad_accum=args.adapt_4k_grad_accum,
        sft_steps=args.sft_steps,
        sft_batch=args.sft_batch,
        sft_grad_accum=args.sft_grad_accum,
        sft_lr=args.sft_lr,
        sft_max_len=args.sft_max_len,
        mine_onpolicy_n=args.mine_onpolicy_n,
        simpo_steps=args.simpo_steps,
        simpo_batch=args.simpo_batch,
        simpo_lr=args.simpo_lr,
        cispo_steps=args.cispo_steps,
        cispo_group=args.cispo_group,
        cispo_max_new=args.cispo_max_new,
        cispo_lr=args.cispo_lr,
        rlvr_failure_probe_n=args.rlvr_failure_probe_n,
        checkpoint_blocks=args.checkpoint_blocks,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
