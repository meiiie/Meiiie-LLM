"""Post-training stack for Meiiie v2: Assistant-only SFT, SimPO (+ NLL anchor), and Verifier-Grounded Dr.GRPO (RSI)."""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from meiiie.chat_format import END_TOKEN, encode_multiturn_sft, format_messages_prompt, get_stop_token_ids
from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2
from meiiie.prosody import check_luc_bat
from meiiie.verifiers_vn import (
    dispatch_rlvr_reward,
    luc_bat_verifiable_reward as luc_bat_verifiable_reward,
    rlvr_fields as _rlvr_fields,
)


def _amp_context(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _make_grad_scaler(device: torch.device):
    # MeiiieV2 is pretrained in BF16/FP32 and overflows FP16 (65504 max); use BF16 when supported else FP32.
    return None


def _make_adamw(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float = 0.01,
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and not name.startswith(("embed.", "lm_head.", "engram.table.")):
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0})
    all_cuda = all(p.is_cuda for g in groups for p in g["params"])
    try:
        return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=eps, fused=all_cuda)
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=eps)


def per_token_logp(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    respect_doc_boundaries: bool = False,
) -> torch.Tensor:
    """Compute per-token log-probabilities [B, T] in FP32."""
    if isinstance(model, MeiiieV2):
        return model(input_ids, target_ids, respect_doc_boundaries=respect_doc_boundaries,
                     return_logits=False, return_token_logp=True)["token_logp"]
    logits = model(input_ids, respect_doc_boundaries=respect_doc_boundaries)["logits"].float()
    log_probs = F.log_softmax(logits, dim=-1)
    safe_targets = target_ids.clamp(min=0)
    return torch.gather(log_probs, dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)


def sequence_avg_logp(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    respect_doc_boundaries: bool = False,
) -> torch.Tensor:
    """Compute length-normalized average log-probability over masked response tokens [B]."""
    token_logp = per_token_logp(model, input_ids, target_ids, respect_doc_boundaries=respect_doc_boundaries)
    mask = loss_mask.float()
    denom = mask.sum(dim=-1).clamp(min=1.0)
    return (token_logp * mask).sum(dim=-1) / denom


def sequence_sum_logp(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    fixed_denom: float | None = None,
    respect_doc_boundaries: bool = False,
) -> torch.Tensor:
    """Compute sequence log-probability normalized by a fixed constant (Dr. GRPO) or response length."""
    token_logp = per_token_logp(model, input_ids, target_ids, respect_doc_boundaries=respect_doc_boundaries)
    mask = loss_mask.float()
    denom = float(fixed_denom) if fixed_denom is not None else mask.sum(dim=-1).clamp(min=1.0)
    return (token_logp * mask).sum(dim=-1) / denom


def sft_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    assistant_mask: torch.Tensor,
) -> torch.Tensor:
    """Assistant-only cross-entropy loss; prompt tokens (mask == 0) contribute zero gradient."""
    masked_targets = target_ids.masked_fill(assistant_mask == 0, -100)
    return model(input_ids, masked_targets, respect_doc_boundaries=False, ignore_index_present=True, return_logits=False)["loss"]


def simpo_loss(
    model: torch.nn.Module,
    chosen_in: torch.Tensor,
    chosen_tgt: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_in: torch.Tensor,
    rejected_tgt: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 0.5,
    nll_anchor_weight: float = 0.1,
    eos_token_id: int | None = None,
    stop_token_ids: tuple[int, ...] | None = None,
    collect_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reference-free length-normalized SimPO loss with chosen NLL anchor (CPO-SimPO).

    Excludes terminal stop tokens (`<eos>`, `<|end|>`) from preference averages to prevent
    early-stop collapse while retaining them in the chosen NLL anchor.
    """
    tok_lp_c = per_token_logp(model, chosen_in, chosen_tgt, respect_doc_boundaries=False)
    tok_lp_r = per_token_logp(model, rejected_in, rejected_tgt, respect_doc_boundaries=False)

    cm_full = chosen_mask.float()
    rm_full = rejected_mask.float()
    stops = set(stop_token_ids or ())
    if eos_token_id is not None:
        stops.add(int(eos_token_id))
    if stops:
        cm_keep = chosen_mask.bool()
        rm_keep = rejected_mask.bool()
        for sid in stops:
            cm_keep = cm_keep & (chosen_tgt != sid)
            rm_keep = rm_keep & (rejected_tgt != sid)
        cm_pref = cm_keep.float()
        rm_pref = rm_keep.float()
        # Fallback to full mask for any 1-token sequence
        cm_pref = torch.where(cm_pref.sum(dim=-1, keepdim=True) > 0, cm_pref, cm_full)
        rm_pref = torch.where(rm_pref.sum(dim=-1, keepdim=True) > 0, rm_pref, rm_full)
    else:
        cm_pref, rm_pref = cm_full, rm_full

    lp_chosen_pref = (tok_lp_c * cm_pref).sum(dim=-1) / cm_pref.sum(dim=-1).clamp(min=1.0)
    lp_rejected_pref = (tok_lp_r * rm_pref).sum(dim=-1) / rm_pref.sum(dim=-1).clamp(min=1.0)
    lp_chosen_full = (tok_lp_c * cm_full).sum(dim=-1) / cm_full.sum(dim=-1).clamp(min=1.0)

    margin = lp_chosen_pref - lp_rejected_pref
    pref_loss = -F.logsigmoid(beta * margin - gamma).mean()
    chosen_nll = -lp_chosen_full.mean()
    loss = pref_loss + nll_anchor_weight * chosen_nll if nll_anchor_weight > 0.0 else pref_loss
    if not collect_metrics:
        return loss, {}
    values = torch.stack((loss, pref_loss, chosen_nll, margin.mean(), (margin > 0).float().mean()))
    return loss, dict(zip(("simpo_loss", "pref_loss", "chosen_nll", "mean_margin", "win_rate"), values.detach().tolist(), strict=True))


def grpo_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    response_mask: torch.Tensor,
    rewards: torch.Tensor,
    old_avg_logp: torch.Tensor | None = None,
    old_token_logp: torch.Tensor | None = None,
    clip_eps: float = 0.2,
    clip_eps_high: float | None = None,
    use_dr_grpo: bool = True,
    use_cispo: bool = False,
    max_tokens_norm: float | None = None,
    current_token_logp: torch.Tensor | None = None,
    collect_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Critic-free Dr. GRPO / CISPO / GRPO loss over a group of G completions.

    - Dr. GRPO (Liu et al., 2025/2026) centers rewards (`r - mean(r)`) and normalizes
      token losses by a fixed generation budget `G * max_tokens_norm`.
    - CISPO (MiniMax Forge V2.0 / M1, 2025/2026) clips only the stop-gradient importance
      sampling weight `sg[clip(ratio, 1 - eps_low, 1 + eps_high)] * adv * logp` so rare
      reasoning/reflection tokens keep non-zero bounded gradients even under ratio clipping.
    """
    cur_tok_logp = current_token_logp
    if cur_tok_logp is None:
        cur_tok_logp = per_token_logp(model, input_ids, target_ids, respect_doc_boundaries=False)
    mask = response_mask.float()
    G = max(1, input_ids.size(0))
    fixed_d = float(max_tokens_norm or input_ids.size(1))
    eps_low = float(clip_eps)
    eps_high = float(clip_eps if clip_eps_high is None else clip_eps_high)

    r = rewards.float().to(cur_tok_logp.device)
    if use_dr_grpo:
        adv = r - r.mean()
    else:
        adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)

    if old_token_logp is not None and use_cispo:
        # MiniMax CISPO: clip importance-sampling weight inside stop-gradient; preserve gradient flow on all tokens
        log_ratio = (cur_tok_logp.detach() - old_token_logp.detach()).clamp(-10.0, 10.0)
        is_weight = torch.clamp(torch.exp(log_ratio), max(0.0, 1.0 - eps_low), 1.0 + eps_high).detach()
        per_tok = -(is_weight * adv.detach().unsqueeze(-1) * cur_tok_logp) * mask
        if use_dr_grpo:
            loss = per_tok.sum() / (G * fixed_d)
        else:
            loss = (per_tok.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)).mean()
    elif old_token_logp is not None:
        # Exact per-token PPO/Dr.GRPO ratio clipping (no sequence-average dilution)
        log_ratio = (cur_tok_logp - old_token_logp.detach()).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        adv_b = adv.detach().unsqueeze(-1)
        surr1 = ratio * adv_b
        surr2 = torch.clamp(ratio, max(0.0, 1.0 - eps_low), 1.0 + eps_high) * adv_b
        per_tok = -torch.minimum(surr1, surr2) * mask
        if use_dr_grpo:
            loss = per_tok.sum() / (G * fixed_d)
        else:
            loss = (per_tok.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)).mean()
    elif old_avg_logp is not None:
        # Backward-compatible sequence-level branch using matching denominator
        cur_avg = (cur_tok_logp * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        ratio = torch.exp((cur_avg - old_avg_logp.detach()).clamp(-10.0, 10.0))
        surr1 = ratio * adv.detach()
        surr2 = torch.clamp(ratio, max(0.0, 1.0 - eps_low), 1.0 + eps_high) * adv.detach()
        loss = -torch.minimum(surr1, surr2).mean()
    else:
        # Fresh on-policy Dr. GRPO: -(adv[:, None] * token_logp * mask).sum() / (G * max_new_tokens)
        per_tok = -(adv.detach().unsqueeze(-1) * cur_tok_logp) * mask
        if use_dr_grpo:
            loss = per_tok.sum() / (G * fixed_d)
        else:
            loss = (per_tok.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)).mean()

    if not collect_metrics:
        return loss, {}
    return loss, {
        "grpo_loss": float(loss.item()),
        "mean_reward": float(r.mean().item()),
        "max_reward": float(r.max().item()),
        "adv_std": float(adv.std(unbiased=False).item()),
        "dr_grpo": float(use_dr_grpo),
        "cispo": float(use_cispo),
    }


def _encode_pair(
    tok,
    prompt_text: str,
    response_text: str,
    eos_id: int,
    max_len: int,
    require_complete_eos: bool = True,
) -> tuple[list[int], list[int]] | None:
    p_ids = tok.encode(prompt_text, add_special_tokens=False).ids
    r_ids = [*tok.encode(response_text, add_special_tokens=False).ids, eos_id]
    if len(p_ids) >= max_len:
        return None
    full = p_ids + r_ids
    if len(full) > max_len + 1:
        if require_complete_eos:
            return None
        ids = full[: max_len + 1]
    else:
        ids = full
    prompt_len = min(len(p_ids), len(ids))
    # Mask aligns with target_ids = ids[1:]: positions >= prompt_len - 1 predict response tokens
    mask = [0] * max(0, prompt_len - 1) + [1] * max(0, len(ids) - 1 - max(0, prompt_len - 1))
    if sum(mask) == 0:
        return None
    return ids, mask


def _collate_masked(
    pairs: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
    *,
    max_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(len(ids) - 1 for ids, _ in pairs)
    max_t = max(max_t, 1)
    if max_len is not None:
        if max_t > max_len:
            raise ValueError("encoded sequence exceeds collation limit")
        max_t = min(max_len, math.ceil(max_t / 64) * 64)
    B = len(pairs)
    inp = torch.full((B, max_t), pad_id, dtype=torch.long)
    tgt = torch.full((B, max_t), -100, dtype=torch.long)
    msk = torch.zeros((B, max_t), dtype=torch.long)
    for i, (ids, mask) in enumerate(pairs):
        n = len(ids) - 1
        if n <= 0:
            continue
        inp[i, :n] = torch.tensor(ids[:-1], dtype=torch.long)
        tgt[i, :n] = torch.tensor(ids[1:], dtype=torch.long)
        msk[i, :n] = torch.tensor(mask[:n], dtype=torch.long)
    return inp.to(device), tgt.to(device), msk.to(device)


def _iter_shuffled_batches(items: list, batch_size: int, rng: random.Random, length=None):
    """Shuffle examples, group similar lengths in local pools, then shuffle whole batches."""
    pool = list(items)
    while True:
        rng.shuffle(pool)
        epoch = pool.copy()
        if len(epoch) >= batch_size and len(epoch) % batch_size:
            epoch.extend(pool[:batch_size - len(pool) % batch_size])
        batches = []
        window = 32 * batch_size
        for start in range(0, len(epoch), window):
            group = epoch[start:start + window]
            if length is not None:
                group.sort(key=length)
            batches.extend(group[i:i + batch_size] for i in range(0, len(group), batch_size))
        if length is not None:
            rng.shuffle(batches)
        yield from batches


def run_sft_stage(
    model: MeiiieV2,
    tok,
    train_rows: list[dict],
    eval_rows: list[dict],
    device: torch.device,
    steps: int = 400,
    batch_size: int = 8,
    lr: float = 1e-4,
    max_len: int = 512,
    seed: int = 20261130,
    neftune_alpha: float = 5.0,
    grad_accum: int = 1,
) -> dict:
    rng = random.Random(seed)
    eos_id = tok.token_to_id("<eos>") or 3
    pad_id = tok.token_to_id("<pad>") or 0

    max_len = min(max_len, model.cfg.max_seq_len)

    def _encode_row(r: dict, require_complete: bool) -> tuple[list[int], list[int]] | None:
        if "messages" in r and isinstance(r["messages"], list):
            return encode_multiturn_sft(
                tok,
                r["messages"],
                max_len=max_len,
                domain_tag=r.get("domain_tag", "<|hoithoai|>"),
                require_complete_end=require_complete,
            )
        return _encode_pair(tok, r["prompt_text"], r["assistant"], eos_id, max_len, require_complete_eos=require_complete)

    # Pre-encode once, preserving clean terminal stop supervision (fallback to non-strict only if all dropped)
    enc_train = [p for r in train_rows if (p := _encode_row(r, True)) is not None]
    if not enc_train:
        enc_train = [p for r in train_rows if (p := _encode_row(r, False)) is not None]
    enc_eval = [p for r in eval_rows if (p := _encode_row(r, True)) is not None]
    if not enc_train:
        raise ValueError("No valid SFT examples remained after max_len/EOS filtering.")
    enc_eval.sort(key=lambda pair: len(pair[0]))
    dropped_train = max(0, len(train_rows) - len(enc_train))
    supervised_tokens = sum(sum(m) for _, m in enc_train)

    opt = _make_adamw(model, lr=lr, weight_decay=0.05)
    amp_ctx = _amp_context(device)
    scaler = _make_grad_scaler(device)
    grad_accum = max(1, int(grad_accum))

    def _eval_now() -> float | None:
        if not enc_eval:
            return None
        was_train = model.training
        model.eval()
        total_nll = 0.0
        total_toks = 0.0
        with torch.no_grad():
            for i in range(0, len(enc_eval), batch_size):
                sub = enc_eval[i : i + batch_size]
                einp, etgt, emsk = _collate_masked(sub, pad_id, device, max_len=max_len)
                n_toks = sum(sum(mask) for _, mask in sub)
                if n_toks <= 0:
                    continue
                with amp_ctx:
                    batch_loss = sft_loss(model, einp, etgt, emsk)
                total_nll += batch_loss * n_toks
                total_toks += n_toks
        if was_train:
            model.train()
        return round(float(total_nll / max(total_toks, 1.0)), 4)

    # NEFTune (Jain et al.): inject scaled uniform noise into embeddings ONLY during training
    neft_handle = None
    if neftune_alpha > 0.0 and hasattr(model, "embed"):
        noise_scale = torch.empty((), device=device)

        def _neft_hook(_mod, _inp, out):
            if not model.training:
                return out
            return out + torch.empty_like(out).uniform_(-1, 1) * noise_scale

        neft_handle = model.embed.register_forward_hook(_neft_hook)

    model.train()
    losses: list[float] = []
    warmup = max(1, int(0.05 * steps))
    eval_every = max(1, steps // 5) if (enc_eval and steps >= 20) else 0
    best_eval: float | None = None
    best_step: int = steps
    best_state: dict[str, torch.Tensor] | None = None
    batch_iter = _iter_shuffled_batches(enc_train, batch_size, rng, length=lambda pair: len(pair[0]))

    try:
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
            # Exact per-token normalization across the entire grad_accum step
            # (eliminates up to 6.6x gradient weight skew favoring short echo replies).
            micro_batches = [next(batch_iter) for _ in range(grad_accum)]
            mb_tok_counts = [max(0, sum(int(sum(m)) for _, m in pairs)) for pairs in micro_batches]
            total_step_toks = max(1, sum(mb_tok_counts))
            for pairs, mb_toks in zip(micro_batches, mb_tok_counts, strict=True):
                if mb_toks <= 0:
                    continue
                if neft_handle is not None:
                    longest = max(len(ids) - 1 for ids, _ in pairs)
                    noise_scale.fill_(neftune_alpha / math.sqrt(longest * model.cfg.d_model))
                inp, tgt, msk = _collate_masked(pairs, pad_id, device, max_len=max_len)
                weight = float(mb_toks) / float(total_step_toks)
                with amp_ctx:
                    loss = sft_loss(model, inp, tgt, msk) * weight
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += loss.detach()
            step_loss = float(step_loss)
            if not math.isfinite(step_loss):
                raise RuntimeError(f"Non-finite SFT loss at step {step+1}: {step_loss}")
            if scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            losses.append(step_loss)
            if (step + 1) % max(1, steps // 10) == 0 or step == 0:
                print(f"[SFT] step {step+1}/{steps} | loss={losses[-1]:.4f} | lr={cur_lr:.2e}", flush=True)
            if eval_every > 0 and (step + 1) % eval_every == 0:
                ev = _eval_now()
                if ev is not None:
                    print(f"[SFT-eval] step {step+1}/{steps} | eval_loss={ev:.4f}", flush=True)
                    if best_eval is None or ev < best_eval:
                        best_eval = ev
                        best_step = step + 1
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    finally:
        if neft_handle is not None:
            neft_handle.remove()

    eval_loss = _eval_now()
    if best_state is not None and best_eval is not None and (eval_loss is None or best_eval < eval_loss):
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"[SFT] Restored best eval checkpoint from step {best_step} (best_eval_loss={best_eval:.4f} vs final={eval_loss})", flush=True)
        eval_loss = best_eval
    elif eval_loss is not None and (best_eval is None or eval_loss <= best_eval):
        best_eval = eval_loss
        best_step = steps

    return {
        "stage": "sft",
        "steps": steps,
        "kept_train": len(enc_train),
        "dropped_train": dropped_train,
        "supervised_tokens": supervised_tokens,
        "kept_eval": len(enc_eval),
        "first_loss": round(losses[0], 4),
        "last_loss": round(losses[-1], 4),
        "eval_loss": eval_loss,
        "best_eval_loss": best_eval,
        "best_step": best_step,
        "neftune_alpha": neftune_alpha,
    }


def run_simpo_stage(
    model: MeiiieV2,
    tok,
    pairs_rows: list[dict],
    device: torch.device,
    steps: int = 200,
    batch_size: int = 4,
    lr: float = 3e-5,
    max_len: int = 512,
    beta: float = 2.0,
    gamma: float = 0.5,
    nll_anchor_weight: float = 0.1,
    seed: int = 20261130,
) -> dict:
    rng = random.Random(seed)
    eos_id = tok.token_to_id("<eos>") or 3
    end_id = tok.token_to_id(END_TOKEN)
    stop_ids = tuple(x for x in (eos_id, end_id) if x is not None)
    pad_id = tok.token_to_id("<pad>") or 0

    max_len = min(max_len, model.cfg.max_seq_len)
    enc_pairs = []
    for r in pairs_rows:
        if "messages" in r and isinstance(r["messages"], list):
            prompt_text = format_messages_prompt(r["messages"], domain_tag=r.get("domain_tag", "<|hoithoai|>"))
            ch = str(r["chosen"]).strip()
            rj = str(r["rejected"]).strip()
            if not ch.endswith(END_TOKEN):
                ch = ch + END_TOKEN
            if not rj.endswith(END_TOKEN):
                rj = rj + END_TOKEN
        else:
            prompt_text = r["prompt_text"]
            ch = r["chosen"]
            rj = r["rejected"]
        cp = _encode_pair(tok, prompt_text, ch, eos_id, max_len, require_complete_eos=True)
        rp = _encode_pair(tok, prompt_text, rj, eos_id, max_len, require_complete_eos=True)
        if cp is not None and rp is not None:
            enc_pairs.append((cp, rp))
    if not enc_pairs:
        raise ValueError("No valid SimPO pairs remained after encoding.")

    opt = _make_adamw(model, lr=lr, weight_decay=0.01)
    amp_ctx = _amp_context(device)
    model.train()
    last_m: dict[str, float] = {}
    warmup = max(1, int(0.05 * steps))
    batch_iter = _iter_shuffled_batches(enc_pairs, batch_size, rng, length=lambda pair: max(len(pair[0][0]), len(pair[1][0])))

    for step in range(steps):
        if step < warmup:
            cur_lr = lr * float(step + 1) / float(warmup)
        else:
            frac = (step - warmup) / max(steps - warmup - 1, 1)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        batch = next(batch_iter)
        c_pairs = [b[0] for b in batch]
        r_pairs = [b[1] for b in batch]
        c_in, c_tg, c_mk = _collate_masked(c_pairs, pad_id, device, max_len=max_len)
        r_in, r_tg, r_mk = _collate_masked(r_pairs, pad_id, device, max_len=max_len)
        opt.zero_grad(set_to_none=True)
        report_step = step == 0 or (step + 1) % max(1, steps // 10) == 0 or step + 1 == steps
        with amp_ctx:
            loss, last_m = simpo_loss(
                model,
                c_in,
                c_tg,
                c_mk,
                r_in,
                r_tg,
                r_mk,
                beta=beta,
                gamma=gamma,
                nll_anchor_weight=nll_anchor_weight,
                eos_token_id=eos_id,
                stop_token_ids=stop_ids,
                collect_metrics=report_step,
            )
        if not math.isfinite(last_m["simpo_loss"] if report_step else loss.item()):
            raise RuntimeError(f"Non-finite SimPO loss at step {step+1}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if report_step:
            print(
                f"[SimPO] step {step+1}/{steps} | loss={last_m['simpo_loss']:.4f} | chosen_nll={last_m['chosen_nll']:.3f} | margin={last_m['mean_margin']:.3f} | win={last_m['win_rate']:.2f}",
                flush=True,
            )
    return {"stage": "simpo", "steps": steps, "kept_pairs": len(enc_pairs), **last_m}


def rlvr_prompt_text(row):
    task, prompt, spec = _rlvr_fields(row)
    if task == "luc_bat" and "messages" not in row and prompt == spec.get("prefix", prompt):
        return f"<|tho|>{prompt}\n"
    messages = row.get("messages", [{"role": "user", "content": prompt}])
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("RLVR chat history must end with a user message")
    if task == "grounded" and not any(spec["passage"] in m["content"] for m in messages):
        last = messages[-1]
        messages = [*messages[:-1], {**last, "content": spec["passage"] + "\n\n" + last["content"]}]
    return format_messages_prompt(messages, domain_tag=row.get("domain_tag", "<|hoithoai|>"))


def rlvr_reward(row, completion: str) -> float:
    return dispatch_rlvr_reward(completion, row)


def rlvr_passed(row, completion, reward):
    task, prompt, spec = _rlvr_fields(row)
    if task == "luc_bat":
        return reward > 0 and check_luc_bat(spec.get("prefix", prompt) + "\n" + completion).compliant
    if task == "chat_luc_bat":
        lines = [ln.strip() for ln in completion.splitlines() if ln.strip()]
        return reward > 0 and len(lines) == int(spec.get("exact_lines", 4)) and check_luc_bat(completion).compliant
    return reward == 1.0


def shape_rlvr_reward_preserving_order(
    base_rw: float,
    passed: bool,
    mod: float,
    *,
    max_pass_delta: float = 0.25,
) -> tuple[float, bool]:
    """MiniMax-M4 Eq. (30)-(31) Positive-Negative Ordering Preservation for style/naturalness shaping.

    Guarantees `min(shaped | passed) >= 0.55 > 0.50 >= max(shaped | failed)` so secondary style,
    length, or naturalness modifiers can NEVER allow an incorrect rollout to outrank a correct one.
    """
    if passed:
        clamped_mod = max(-abs(max_pass_delta), min(abs(max_pass_delta), float(mod)))
        return max(0.55, float(base_rw) + clamped_mod), False
    capped_fail = min(float(base_rw), 0.50)
    if float(mod) <= -0.35:
        return capped_fail - 0.25, True
    return capped_fail, False


def run_grpo(
    model: MeiiieV2,
    tok,
    prompt_rows: list[dict],
    device: torch.device,
    steps: int = 80,
    group_size: int = 4,
    max_new_tokens: int = 48,
    lr: float = 2e-5,
    kl_coef: float = 0.02,
    seed: int = 20261130,
    use_kv_cache: bool = True,
    use_naturalness_gate: bool = False,
    use_cispo: bool = False,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.28,
    rl_epochs: int = 1,
    adamw_eps: float = 1e-5,
    dynamic_sampling: bool = True,
    max_resample: int = 4,
) -> dict:
    rng = random.Random(seed)
    eos_id = tok.token_to_id("<eos>") or 3
    pad_id = tok.token_to_id("<pad>") or 0
    # MiniMax-M4 Sec 6.2.2 Eq. (23)-(24): larger AdamW eps (1e-5 vs 1e-8) damps LM-head
    # softmax residual drift on unsampled vocab tokens during on-policy RL.
    opt = _make_adamw(model, lr=lr, weight_decay=0.01, eps=adamw_eps)
    amp_ctx = _amp_context(device)
    nat_mod_fn = None
    if use_naturalness_gate:
        from meiiie.vn_naturalness_gate import naturalness_reward_modifier as nat_mod_fn
    ref_model = None
    if kl_coef > 0.0:
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
    rewards_hist: list[float] = []
    by_task = defaultdict(lambda: {"rollouts": 0, "reward_sum": 0.0, "passes": 0})
    skipped_zero_adv = 0
    dynamic_resamples = 0
    nat_loop_penalties = 0

    valid_rows = [
        row for row in prompt_rows
        if 0 < len(tok.encode(rlvr_prompt_text(row), add_special_tokens=False).ids) <= model.cfg.max_seq_len
    ]
    if not valid_rows:
        raise ValueError(f"No RLVR prompts fit within max_seq_len={model.cfg.max_seq_len}")

    attempts_per_step = max(1, int(max_resample)) if dynamic_sampling else 1
    for step in range(steps):
        pairs: list[tuple[list[int], list[int]]] = []
        rewards: list[float] = []
        mean_r = 0.0
        max_r = 0.0
        found_signal = False

        for attempt in range(attempts_per_step):
            item = rng.choice(valid_rows)
            task, raw_user_prompt, _ = _rlvr_fields(item)
            prompt_text = rlvr_prompt_text(item)
            p_ids = tok.encode(prompt_text, add_special_tokens=False).ids
            stop_ids = (eos_id,) if prompt_text.startswith("<|tho|>") else get_stop_token_ids(tok)
            budget = min(max_new_tokens, model.cfg.max_seq_len + 1 - len(p_ids))
            if not p_ids or budget < 1:
                raise ValueError(f"{task} prompt needs 1..{model.cfg.max_seq_len} tokens, got {len(p_ids)}")

            model.eval()
            pairs = []
            rewards = []
            with torch.no_grad():
                x = torch.tensor([p_ids], dtype=torch.long, device=device)
                with amp_ctx:
                    # Exact on-policy categorical sampling (temperature=1.0, top_p=1.0, rep_penalty=1.0)
                    gen_ids = model.generate_kv_batch(
                        x, group_size,
                        max_new_tokens=budget,
                        temperature=1.0,
                        top_p=1.0,
                        repetition_penalty=1.0,
                        eos_token_id=eos_id,
                        stop_token_ids=stop_ids,
                        use_cache=use_kv_cache,
                        stop_check_interval=8 if device.type == "cuda" else 1,
                    )
                gen_cpu = gen_ids.tolist()
                for g in range(group_size):
                    raw_comp = gen_cpu[g][len(p_ids) :]
                    end = next((i for i, token in enumerate(raw_comp) if token in stop_ids), len(raw_comp))
                    kept_comp = raw_comp[:end + 1]
                    comp_text = tok.decode(raw_comp[:end], skip_special_tokens=False)
                    base_rw = rlvr_reward(item, comp_text)
                    if not math.isfinite(base_rw):
                        raise RuntimeError(f"Non-finite {task} reward at step {step+1}")
                    passed = rlvr_passed(item, comp_text, base_rw)
                    rw = base_rw
                    if nat_mod_fn is not None:
                        mod = float(nat_mod_fn(comp_text, raw_user_prompt))
                        rw, loop_pen = shape_rlvr_reward_preserving_order(base_rw, bool(passed), mod)
                        if loop_pen:
                            nat_loop_penalties += 1
                    totals = by_task[task]
                    totals["rollouts"] += 1
                    totals["reward_sum"] += rw
                    totals["passes"] += passed
                    rewards.append(rw)
                    ids = p_ids + kept_comp
                    mask = [0] * (len(p_ids) - 1) + [1] * len(kept_comp)
                    pairs.append((ids, mask))

            mean_r = sum(rewards) / len(rewards)
            max_r = max(rewards)
            if not all(r == rewards[0] for r in rewards):
                found_signal = True
                break
            if attempt + 1 < attempts_per_step:
                dynamic_resamples += 1

        rewards_hist.append(mean_r)
        if not found_signal:
            skipped_zero_adv += 1
            continue

        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        inp, tgt, msk = _collate_masked(pairs, pad_id, device)
        n_rl_epochs = max(1, int(rl_epochs))
        old_tok_lp: torch.Tensor | None = None
        if use_cispo or n_rl_epochs > 1:
            model.eval()
            with torch.no_grad(), amp_ctx:
                old_tok_lp = per_token_logp(model, inp, tgt, respect_doc_boundaries=False).detach()
        ref_lp: torch.Tensor | None = None
        if ref_model is not None and kl_coef > 0.0:
            with torch.no_grad(), amp_ctx:
                ref_lp = per_token_logp(ref_model, inp, tgt, respect_doc_boundaries=False).detach()

        model.train()
        for _ep in range(n_rl_epochs):
            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                cur_lp = per_token_logp(model, inp, tgt, respect_doc_boundaries=False)
                loss, _ = grpo_loss(
                    model,
                    inp,
                    tgt,
                    msk,
                    rewards_t,
                    old_token_logp=old_tok_lp,
                    clip_eps=clip_eps_low,
                    clip_eps_high=clip_eps_high,
                    use_dr_grpo=True,
                    use_cispo=use_cispo,
                    max_tokens_norm=float(max_new_tokens),
                    current_token_logp=cur_lp,
                    collect_metrics=False,
                )
                if ref_lp is not None and kl_coef > 0.0:
                    log_r = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                    # Schulman k3 unbiased non-negative KL estimator on response tokens
                    kl_tok = torch.exp(log_r) - log_r - 1.0
                    kl_val = (kl_tok * msk.float()).sum() / msk.float().sum().clamp(min=1.0)
                    loss = loss + kl_coef * kl_val
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Non-finite {'CISPO' if use_cispo else 'Dr.GRPO'} loss at step {step+1}: {loss.item()}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
            if not torch.isfinite(grad_norm):
                opt.zero_grad(set_to_none=True)
                raise RuntimeError(f"Non-finite {'CISPO' if use_cispo else 'Dr.GRPO'} gradient at step {step+1}")
            opt.step()
        if (step + 1) % max(1, steps // 8) == 0 or step == 0:
            tag = "CISPO-RSI" if use_cispo else "Dr.GRPO-RSI"
            print(
                f"[{tag}] step {step+1}/{steps} | mean_r={mean_r:.3f} | max_r={max_r:.3f} | skip0={skipped_zero_adv}",
                flush=True,
            )
    if ref_model is not None:
        del ref_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    task_metrics = {}
    for task, totals in sorted(by_task.items()):
        n = totals["rollouts"]
        mean = totals["reward_sum"] / n
        rate = totals["passes"] / n
        task_metrics[task] = {"rollouts": n, "mean_reward": mean, "pass_rate": rate}
        print(f"[Dr.GRPO-RSI] {task} | rollouts={n} | mean_reward={mean:.4f} | pass_rate={rate:.4f}")
    return {
        "stage": "grpo_luc_bat" if all(_rlvr_fields(r)[0] == "luc_bat" for r in prompt_rows) else "grpo",
        "per_task": task_metrics,
        "steps": steps,
        "skipped_zero_adv": skipped_zero_adv,
        "dynamic_resamples": dynamic_resamples,
        "use_naturalness_gate": use_naturalness_gate,
        "nat_loop_penalties": nat_loop_penalties,
        "first_mean_reward": round(rewards_hist[0], 4),
        "last_mean_reward": round(rewards_hist[-1], 4),
    }


run_grpo_luc_bat_stage = run_grpo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SFT, SimPO, or Dr.GRPO-RSI post-training on a Meiiie v2 checkpoint.")
    parser.add_argument("--stage", required=True, choices=["sft", "simpo", "grpo"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--data", "--rlvr-file", "--luc-bat-file", "--prompts-file", required=True, help="Stage input JSONL.")
    parser.add_argument("--use-kv-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-data", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps for SFT.")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--neftune-alpha", type=float, default=5.0, help="NEFTune embedding noise alpha for SFT (0 disables).")
    parser.add_argument("--beta", type=float, default=2.0, help="SimPO beta temperature.")
    parser.add_argument("--gamma", type=float, default=0.5, help="SimPO target reward margin.")
    parser.add_argument("--nll-anchor", type=float, default=0.1, help="Chosen NLL anchor weight for SimPO.")
    parser.add_argument("--group-size", type=int, default=4, help="Group size G for Dr.GRPO-RSI.")
    parser.add_argument("--max-new-tokens", type=int, default=48, help="Max rollout tokens per sample for Dr.GRPO-RSI.")
    parser.add_argument("--kl-coef", type=float, default=0.02, help="Response-token KL anchor weight for Dr.GRPO/CISPO-RSI.")
    parser.add_argument("--use-cispo", action="store_true", help="Enable MiniMax CISPO (stop-gradient clipped IS weight) instead of PPO/GRPO objective clipping.")
    parser.add_argument("--clip-eps-low", type=float, default=0.2, help="Lower importance-sampling clip bound for CISPO/GRPO.")
    parser.add_argument("--clip-eps-high", type=float, default=0.28, help="Upper importance-sampling clip bound for CISPO/GRPO.")
    parser.add_argument("--rl-epochs", type=int, default=1, help="Policy gradient epochs per rollout group.")
    parser.add_argument("--dynamic-sampling", action=argparse.BooleanOptionalAction, default=True, help="Resample zero-variance RLVR groups (DAPO/MiniMax Dynamic Sampling).")
    parser.add_argument("--max-resample", type=int, default=4, help="Max dynamic resampling attempts per RLVR step.")
    parser.add_argument("--use-naturalness-gate", action="store_true", help="Apply NIGHT-1 VN naturalness & anti-loop reward shaping strictly secondary to hard correctness.")
    parser.add_argument("--checkpoint-blocks", action="store_true", help="Enable activation checkpointing on transformer blocks (for 1B+ GRPO/SFT VRAM safety).")
    parser.add_argument("--compile", action="store_true", help="Compile training forward with dynamic sequence lengths.")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = MeiiieConfig(**ckpt["config"])
    model = MeiiieV2(cfg).to(device)
    model.checkpoint_blocks = bool(args.checkpoint_blocks)
    model.load_state_dict(ckpt["model"])
    checkpoint_step = ckpt.get("step", 0)
    del ckpt
    if args.compile:
        model.compile(dynamic=True)
    tok = Tokenizer.from_file(args.tokenizer)

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_rows = (
        [json.loads(line) for line in Path(args.eval_data).read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.eval_data
        else []
    )

    t0 = time.perf_counter()
    if args.stage == "sft":
        report = run_sft_stage(
            model,
            tok,
            rows,
            eval_rows,
            device,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr or 1e-4,
            max_len=args.max_len,
            neftune_alpha=args.neftune_alpha,
            grad_accum=args.grad_accum,
        )
    elif args.stage == "simpo":
        report = run_simpo_stage(
            model,
            tok,
            rows,
            device,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr or 3e-5,
            max_len=args.max_len,
            beta=args.beta,
            gamma=args.gamma,
            nll_anchor_weight=args.nll_anchor,
        )
    else:
        report = run_grpo(
            model,
            tok,
            rows,
            device,
            steps=args.steps,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            lr=args.lr or 2e-5,
            kl_coef=args.kl_coef,
            use_kv_cache=args.use_kv_cache,
            use_naturalness_gate=args.use_naturalness_gate,
            use_cispo=args.use_cispo,
            clip_eps_low=args.clip_eps_low,
            clip_eps_high=args.clip_eps_high,
            rl_epochs=args.rl_epochs,
            dynamic_sampling=args.dynamic_sampling,
            max_resample=args.max_resample,
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    target_ckpt = out_dir / f"meiiie_{args.stage}.pt"
    tmp_ckpt = target_ckpt.with_name(target_ckpt.name + ".tmp")
    torch.save({"step": checkpoint_step, "stage": args.stage, "model": model.state_dict(), "config": cfg.to_dict()}, tmp_ckpt)
    tmp_ckpt.replace(target_ckpt)
    (out_dir / f"{args.stage}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
