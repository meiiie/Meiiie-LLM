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
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from meiiie.chat_format import decode_assistant_reply, format_messages_prompt, get_stop_token_ids
from meiiie.config import MeiiieConfig
from meiiie.eval_vn import evaluate_cross_lab_bpb_texts
from meiiie.model import MeiiieV2
from meiiie.post_train import run_grpo, run_sft_stage, run_simpo_stage
from meiiie.tokenizer_v2 import KIEU_BENCHMARK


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
    if hasattr(model, "_build_rope"):
        device = next(model.parameters()).device
        cos, sin = model._build_rope(model.cfg.max_seq_len, model.cfg.head_dim, model.cfg.rope_theta, device)
        model.register_buffer("rope_cos", cos, persistent=False)
        model.register_buffer("rope_sin", sin, persistent=False)
    return model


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
    seed: int = 20261209,
) -> list[dict]:
    """Cadence-9B style On-Policy Contrastive SimPO mining: SFT live drafts vs pure VN chosen."""
    rng = random.Random(seed)
    pool = list(seeds)
    rng.shuffle(pool)
    eos_id = tok.token_to_id("<eos>") or 3
    stop_ids = get_stop_token_ids(tok)
    mined: list[dict] = []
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
        mined.append(
            {
                "domain_tag": row.get("domain_tag", "<|hoithoai|>"),
                "messages": msgs,
                "chosen": chosen,
                "rejected": draft,
                "source": f"onpolicy_{row.get('source', 'cadence')}",
            }
        )
    return mined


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
    seed: int = 20261209,
) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tokenizer_path))

    obj = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    cfg = MeiiieConfig(**obj["config"])
    model = MeiiieV2(cfg)
    model.load_state_dict(obj["model"], strict=False)
    model = model.to(device=device)
    if extend_4k:
        extend_model_context_length(model, target_seq_len=4096, new_rope_theta=500_000.0)

    report: dict = {"base_ckpt": str(base_ckpt), "base_step": obj.get("step"), "stages": {}}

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

    # Stage 1: SFT v11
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

    # Stage 3: MiniMax CISPO Verifier RLVR
    rlvr_rows = load_jsonl(rlvr_train)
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
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
