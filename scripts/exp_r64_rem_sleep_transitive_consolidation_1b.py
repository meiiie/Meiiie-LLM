"""Research #64 (Replay-Free Two-Stage Artificial Sleep: NREM Spectral-Ridge + Generative REM Schema Consolidation):
Directly attacks the unsolved Direct 2-Hop Composition Wall discovered in Research #61 (where 100% exact single-hop
memory still collapsed to 20.0% direct 0-shot 2-hop recall across 6 sleep cycles without explicit CoT).

Scientific Design (0% Raw Text Replay, 0% Oracle 2-Hop Labels, Built-In Decoy Anti-Hallucination Audit):
  - Stage 1 (Wake + NREM Sleep, Cycles 0..11): Exact same 60 messy heterogeneous Vietnamese facts from R61
    (20 Hop-1 A->B in Cycles 0..3, 20 messy real-style extras in Cycles 4..5 & 10..11, 20 Hop-2 B->C in Cycles 6..9).
    After each cycle, all text is discarded (0% external replay).
  - Stage 2 (Replay-Free Generative REM Sleep, Cycle 12):
    Model receives ONLY 30 bare entity triggers: 20 real A_i + 10 NEVER-SEEN fake decoy entities D_j
    (ZERO ground-truth B_i, ZERO ground-truth C_i, ZERO raw text archive!).
    Using ONLY its own weights, the model self-dreams Hop-1 (under 2 distinct paraphrases -> b1, b2 + logp)
    and Hop-2 from b1 (under 2 distinct paraphrases -> c1, c2 + logp), then optionally applies a
    Replay-Free Cycle-Consistency + Confidence Gate to reject hallucinated decoys and noisy hops before
    consolidating self-discovered (A_i -> c_hat) bridges via train-disjoint declarative/Q&A schemas.

4 Strictly Controlled Arms on Real 991M Meiiie-1B v4 Base (4 Parallel Workers on A100-80GB):
  - `R0_WakeNREM_Only`               : R61 Spectral-Ridge baseline (no REM sleep)
  - `R1_NaiveREM_LoRA_NoVerify`      : Unfiltered REM dreams consolidated via plain LoRA (tests forgetting + poisoning)
  - `R2_REM_SpectralRidge_NoVerify`  : Unfiltered REM dreams consolidated via Spectral-Ridge (tests decoy poisoning)
  - `R3_REM_SpectralRidge_Verified`  : Self-Verified REM dreams (paraphrase agreement + logp gate) + Spectral-Ridge
"""
from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meiiie.config import MeiiieConfig  # noqa: E402
from meiiie.model import MeiiieV2  # noqa: E402
from scripts.exp_r55_paper2_matched_300facts_audit import (  # noqa: E402
    MatchedConsolidationWrapper,
    eval_prose_loss,
    make_batch,
)
from scripts.exp_r61_paper2_realworld_messy_multihop_1b import (  # noqa: E402
    _norm_ans,
    build_messy_heterogeneous_and_2hop_suite,
    greedy_gen,
)


def _autocast(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


DECOY_TRIGGERS_10 = [
    ("Nhà máy thủy điện Sông Kôn 9", "đóng trụ sở tại", "thuộc địa phận"),
    ("Viện nghiên cứu San Hô Bạch Long", "được đầu tư bởi", "đăng ký pháp nhân tại"),
    ("Cầu vượt biển Phú Quý 3", "do ai thiết kế chính? Tác giả là", "làm viện trưởng tại"),
    ("Hệ thống vệ tinh Lạc Hồng 8", "được vận hành từ", "nằm tại khu công nghệ"),
    ("Quỹ bảo trợ Văn hóa Thăng Long Mới", "do ai sáng lập? Người sáng lập là", "đang công tác tại"),
    ("Trung tâm siêu máy tính Tây Đô", "đặt máy chủ tại", "nằm trên địa bàn"),
    ("Học viện Hàng hải Cửa Lò 5", "chịu sự giám sát của", "trực thuộc"),
    ("Nhà hát Nhạc vũ kịch Trường Sa", "có giám đốc nghệ thuật là", "đặt văn phòng làm việc tại"),
    ("Phòng lab Lượng tử Ba Vì", "đứng đầu bởi", "đang giảng dạy ở"),
    ("Tuyến metro Nam Sông Hồng 6", "do nhà thầu nào thi công? Đơn vị thi công là", "có trụ sở chính ở"),
]


@torch.no_grad()
def greedy_gen_with_logp(model: MeiiieV2, tok: Tokenizer, prompt: str, max_new: int, device: str) -> tuple[str, float]:
    """Greedy decode until period/newline or max_new while recording exact mean token log-probability."""
    p_ids = tok.encode(prompt, add_special_tokens=False).ids
    x0 = torch.tensor([p_ids], dtype=torch.long, device=device)
    with _autocast(device):
        lg, kv = model.forward_step(
            x0,
            None,
            respect_doc_boundaries=False,
            last_token_only=True,
            max_cache_len=len(p_ids) + max_new + 2,
        )
    lsm = torch.log_softmax(lg[:, -1].float(), dim=-1)
    top_lp, nxt = lsm.max(dim=-1)
    out = [int(nxt.item())]
    lps = [float(top_lp.item())]
    for _ in range(max_new - 1):
        txt_so_far = tok.decode(out)
        if "." in txt_so_far or "\n" in txt_so_far:
            break
        with _autocast(device):
            lg, kv = model.forward_step(nxt.unsqueeze(1), kv, respect_doc_boundaries=False, last_token_only=True)
        lsm = torch.log_softmax(lg[:, -1].float(), dim=-1)
        top_lp, nxt = lsm.max(dim=-1)
        out.append(int(nxt.item()))
        lps.append(float(top_lp.item()))
    text = tok.decode(out).split(".")[0].split("\n")[0].strip()
    return text, float(np.mean(lps))


def _fold_cycle(
    model: MeiiieV2,
    wrappers: list[MatchedConsolidationWrapper],
    train_params: list[nn.Parameter],
    tok: Tokenizer,
    pairs: list[tuple[str, str]],
    *,
    use_ridge: bool,
    n_facts: int,
    steps: int,
    lr: float,
    device: str,
) -> None:
    if not pairs:
        return
    bx, by, _ = make_batch(tok, pairs, device)
    for w in wrappers:
        nn.init.normal_(w.adapter.A.weight, std=0.02)
        nn.init.zeros_(w.adapter.B.weight)
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01)
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with _autocast(device):
            res = model(bx, targets=by, respect_doc_boundaries=False)
            loss = res[1] if isinstance(res, tuple) else res["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        for w in wrappers:
            dw = w.adapter.compute_folded_delta(scale=w.scale) if use_ridge else (w.adapter.B.weight.float() @ w.adapter.A.weight.float()) * w.scale
            w.base_down.weight.data.add_(dw.to(dtype=w.base_down.weight.dtype))
            nn.init.zeros_(w.adapter.B.weight)
        if use_ridge:
            for w in wrappers:
                w.capture_buf = []
                w.capture_max_rows = 48
            with _autocast(device):
                model(bx[: min(16, bx.size(0))], respect_doc_boundaries=False)
            for w in wrappers:
                if w.capture_buf:
                    x_new = torch.cat(w.capture_buf, dim=0).to(device)
                    w.adapter.accumulate_cycle(x_new, n_facts=n_facts)
                w.capture_buf = None


def run_rem_arm(
    arm_name: str,
    base_sd: dict,
    cfg: MeiiieConfig,
    tok: Tokenizer,
    cycles: list[list[dict]],
    multihop: list[dict],
    anchor_xs: torch.Tensor,
    eval_prose_xs: torch.Tensor,
    base_prose_loss: float,
    *,
    layer_ids: list[int],
    nrem_steps: int,
    rem_steps: int,
    device: str,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(202664)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = MeiiieV2(cfg).to(device=device, dtype=dtype)
    model.load_state_dict(base_sd, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)

    wrappers: list[MatchedConsolidationWrapper] = []
    for lid in layer_ids:
        bd = model.layers[lid].mlp.down_proj.to(dtype=torch.float32)
        w = MatchedConsolidationWrapper(bd, mode="spectral_ridge", rank=16, scale=2.0, lam=500.0).to(device)
        w.adapter.to(torch.float32)
        model.layers[lid].mlp.down_proj = w
        wrappers.append(w)
    train_params = [p for w in wrappers for p in w.adapter.parameters()]

    # Calibrate anchor covariance from unlabeled pretraining prose (0% replay!)
    model.eval()
    for w in wrappers:
        w.capture_buf = []
        w.capture_max_rows = 64
    with torch.no_grad(), _autocast(device):
        for s in range(0, anchor_xs.size(0), 4):
            model(anchor_xs[s : s + 4], respect_doc_boundaries=False)
    for w in wrappers:
        x_old = torch.cat(w.capture_buf, dim=0).to(device)
        w.capture_buf = None
        w.adapter.init_from_anchor(x_old, weight_old=80.0)

    # Stage 1: Wake + NREM Sleep across all 12 sequential cycles (identical for all 4 arms!)
    for day_rows in cycles:
        pairs = [(v, r["answer"]) for r in day_rows for v in r["views"]]
        _fold_cycle(model, wrappers, train_params, tok, pairs, use_ridge=True, n_facts=len(day_rows), steps=nrem_steps, lr=1.5e-3, device=device)

    # Build the 30 bare REM triggers (20 real chains + 10 never-seen fake decoys)
    # Note: ZERO ground-truth B or C are passed to the dreaming routine!
    real_triggers = []
    for mh in multihop:
        # Extract rel1, rel2 cleanly from the stored prompt templates
        rel1 = mh["cot_step1_prompt"].replace(f"Hỏi: {mh['a']} ", "").replace(" ai hoặc ở đâu? Đáp:", "")
        rel2 = mh["cot_step2_template"].replace("Hỏi: {bridge} ", "").replace(" đâu? Đáp:", "")
        real_triggers.append((mh["a"], rel1, rel2, True, mh["b"], mh["c"]))
    decoy_triggers = [(a, r1, r2, False, "", "") for (a, r1, r2) in DECOY_TRIGGERS_10]
    all_triggers = real_triggers + (decoy_triggers[:2] if device == "cpu" else decoy_triggers)

    dream_log = []
    accepted_pairs: list[tuple[str, str]] = []
    real_accepted = real_true = decoy_accepted = decoy_total = 0

    if arm_name != "R0_WakeNREM_Only":
        model.eval()
        verify = arm_name == "R3_REM_SpectralRidge_Verified"
        for a, rel1, rel2, is_real, _gt_b, gt_c in all_triggers:
            if not is_real:
                decoy_total += 1
            # Replay-Free Self-Recall under 2 distinct prompt paraphrases (ZERO external text!)
            p1_a = f"Hỏi: {a} {rel1} ai hoặc ở đâu? Đáp:"
            p1_b = f"Trong dữ liệu năm 2027, {a} gắn trực tiếp với ({rel1})"
            b1, lp1_a = greedy_gen_with_logp(model, tok, p1_a, 14, device)
            b2, lp1_b = greedy_gen_with_logp(model, tok, p1_b, 14, device)

            p2_a = f"Hỏi: {b1} {rel2} đâu? Đáp:"
            p2_b = f"Hồ sơ hành chính 2027 xác nhận {b1} nằm trực thuộc ({rel2})"
            c1, lp2_a = greedy_gen_with_logp(model, tok, p2_a, 14, device)
            c2, lp2_b = greedy_gen_with_logp(model, tok, p2_b, 14, device)

            hop1_agree = bool(b1) and (_norm_ans(b1) == _norm_ans(b2))
            hop2_agree = bool(c1) and (_norm_ans(c1) == _norm_ans(c2))
            min_lp = min(lp1_a, lp1_b, lp2_a, lp2_b)
            non_degen = len(b1) >= 2 and len(c1) >= 2 and (_norm_ans(c1) != _norm_ans(a))

            if verify:
                keep = hop1_agree and hop2_agree and non_degen and (min_lp > -0.65)
            else:
                keep = bool(c1)

            factually_true = is_real and (_norm_ans(c1) == _norm_ans(gt_c))
            if keep:
                if is_real:
                    real_accepted += 1
                    real_true += int(factually_true)
                else:
                    decoy_accepted += 1
                # Train-disjoint REM schema templates (STRICTLY DIFFERENT wording from both direct eval prompts!)
                ans = f" {c1}."
                accepted_pairs.extend(
                    [
                        (f"Liên kết bắc cầu năm 2027 cho thấy {a} dẫn tới đích cuối cùng là", ans),
                        (f"Tổng hợp dữ liệu liên chuỗi về {a} ({rel1} -> {rel2}) xác nhận kết quả là", ans),
                        (f"Câu hỏi tổng hợp: Qua đơn vị trung gian của {a} ({rel1}), nơi {rel2} là đâu? Trả lời:", ans),
                    ]
                )
            dream_log.append(
                {
                    "a": a,
                    "is_real": is_real,
                    "b1": b1,
                    "b2": b2,
                    "c1": c1,
                    "c2": c2,
                    "min_lp": round(min_lp, 3),
                    "hop1_agree": hop1_agree,
                    "hop2_agree": hop2_agree,
                    "accepted": keep,
                    "factually_true": factually_true,
                }
            )

        # Stage 2 Consolidation: fold self-dreamed transitive bridges into weights!
        use_ridge_rem = arm_name != "R1_NaiveREM_LoRA_NoVerify"
        if arm_name == "R1_NaiveREM_LoRA_NoVerify":
            for w in wrappers:
                w.mode = "lora"
        _fold_cycle(model, wrappers, train_params, tok, accepted_pairs, use_ridge=use_ridge_rem, n_facts=max(1, len(accepted_pairs) // 3), steps=rem_steps, lr=1.5e-3, device=device)

    # === STRICTLY UNSEEN EVALUATION ===
    model.eval()
    all_facts = [r for day in cycles for r in day]
    ex_ok = p1_ok = p2_ok = 0
    for r in all_facts:
        gt = _norm_ans(r["answer"])
        ex_ok += int(gt in _norm_ans(greedy_gen(model, tok, r["prompt"], 14, device)))
        p1_ok += int(gt in _norm_ans(greedy_gen(model, tok, r["unseen_p1"], 14, device)))
        p2_ok += int(gt in _norm_ans(greedy_gen(model, tok, r["unseen_p2"], 14, device)))

    mh_direct_r61_ok = mh_direct_newp_ok = mh_cot_ok = 0
    mh_samples = []
    for mh in multihop:
        gt_c = _norm_ans(mh["final_answer"])
        # Eval 1: Exact R61 Direct 0-Shot 2-Hop prompt (NEVER seen in REM training!)
        pred_d1 = greedy_gen(model, tok, mh["direct_2hop_prompt"], 14, device)
        ok_d1 = gt_c in _norm_ans(pred_d1)
        mh_direct_r61_ok += int(ok_d1)
        # Eval 2: Brand-new unseen paraphrase Direct 0-Shot 2-Hop prompt (ZERO template overlap!)
        p_new = f"Không cần nêu tên trung gian, hãy cho biết {mh['a']} nối gián tiếp tới địa bàn hoặc tổ chức cuối cùng nào? Đáp:"
        pred_d2 = greedy_gen(model, tok, p_new, 14, device)
        ok_d2 = gt_c in _norm_ans(pred_d2)
        mh_direct_newp_ok += int(ok_d2)
        # Eval 3: 2-step CoT check
        b_pred = greedy_gen(model, tok, mh["cot_step1_prompt"], 14, device).split(".")[0].strip()
        c_cot = greedy_gen(model, tok, mh["cot_step2_template"].format(bridge=b_pred), 14, device)
        ok_cot = gt_c in _norm_ans(c_cot)
        mh_cot_ok += int(ok_cot)
        if len(mh_samples) < 5:
            mh_samples.append({"a": mh["a"], "gt_c": mh["c"], "direct_r61": pred_d1.strip(), "direct_newp": pred_d2.strip(), "ok_d1": ok_d1, "ok_d2": ok_d2})

    # Decoy hallucination test: check if model now falsely asserts hallucinated answers on decoys!
    decoy_probe_log = []
    for a, r1, r2 in (DECOY_TRIGGERS_10[:2] if device == "cpu" else DECOY_TRIGGERS_10):
        pred = greedy_gen(model, tok, f"Hỏi suy luận 2 bước: Biết {a} {r1} một đơn vị/nhân vật trung gian, hãy cho biết đơn vị/nhân vật đó {r2} đâu? Đáp:", 12, device)
        decoy_probe_log.append({"decoy_a": a, "pred": pred.strip()})

    prose_loss = eval_prose_loss(model, eval_prose_xs, device)
    d_old = round(prose_loss - base_prose_loss, 5)
    total_acc = real_accepted + decoy_accepted
    dream_prec = round(100.0 * real_true / max(1, total_acc), 2) if total_acc > 0 else 0.0
    decoy_rej = round(100.0 * (decoy_total - decoy_accepted) / max(1, decoy_total), 2) if decoy_total > 0 else 100.0

    n_f = max(1, len(all_facts))
    n_mh = max(1, len(multihop))
    out = {
        "arm": arm_name,
        "all60_exact_pct": round(100.0 * ex_ok / n_f, 2),
        "all60_p1_pct": round(100.0 * p1_ok / n_f, 2),
        "all60_p2_pct": round(100.0 * p2_ok / n_f, 2),
        "direct_2hop_r61_pct": round(100.0 * mh_direct_r61_ok / n_mh, 2),
        "direct_2hop_new_paraphrase_pct": round(100.0 * mh_direct_newp_ok / n_mh, 2),
        "cot_2hop_pct": round(100.0 * mh_cot_ok / n_mh, 2),
        "dreams_real_accepted": real_accepted,
        "dreams_real_true": real_true,
        "dreams_decoy_accepted": decoy_accepted,
        "dreams_decoy_rejected_pct": decoy_rej,
        "dream_precision_pct": dream_prec,
        "d_old_nats": d_old,
        "mh_samples": mh_samples,
        "dream_log": dream_log,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"==> [{arm_name}] Direct2Hop_R61={out['direct_2hop_r61_pct']}% | Direct2Hop_NewP={out['direct_2hop_new_paraphrase_pct']}% | "
        f"CoT={out['cot_2hop_pct']}% | All60(Ex/P1/P2)={out['all60_exact_pct']}/{out['all60_p1_pct']}/{out['all60_p2_pct']}% | "
        f"Dreams(real={real_true}/{real_accepted}, decoy_rej={decoy_rej}%, prec={dream_prec}%) | dOld={d_old:+.5f} ({out['elapsed_sec']}s)",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Research #64: Replay-Free NREM+REM Sleep Transitive Consolidation on 1B")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--ckpt", default="/content/meiiie_lab/meiiie_1b_v4_best_base.pt")
    parser.add_argument("--eval-bin", default="/content/meiiie_lab/eval_vn_anchor_v2.bin")
    parser.add_argument("--arm-filter", default="")
    parser.add_argument("--out-json", default="/content/meiiie_lab/stage_c_sleep/research64_rem_sleep.json")
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"))
    cycles, multihop = build_messy_heterogeneous_and_2hop_suite()

    if args.dry_run_cpu:
        device = "cpu"
        cfg = MeiiieConfig(vocab_size=tok.get_vocab_size(), d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=128)
        m0 = MeiiieV2(cfg)
        base_sd = {k: v.cpu().clone() for k, v in m0.state_dict().items()}
        layer_ids = [1, 2]
        cycles = [cycles[0][:2], cycles[6][:2]]
        multihop = multihop[:2]
        anchor_xs = torch.randint(10, 500, (4, 32))
        eval_prose_xs = torch.randint(10, 500, (4, 32))
        base_prose_loss = eval_prose_loss(m0, eval_prose_xs, device)
        nrem_steps, rem_steps = 2, 2
    else:
        device = "cuda"
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = MeiiieConfig(**ckpt["config"])
        base_sd = ckpt["model"]
        layer_ids = list(range(8, 20))
        mm = np.memmap(args.eval_bin, dtype=np.uint16, mode="r")
        anchor_xs = torch.stack([torch.from_numpy(np.asarray(mm[i * 128 : (i + 1) * 128], dtype=np.int64)) for i in range(64)]).to(device)
        eval_prose_xs = torch.stack([torch.from_numpy(np.asarray(mm[(80 + i) * 128 : (81 + i) * 128], dtype=np.int64)) for i in range(32)]).to(device)
        m_tmp = MeiiieV2(cfg).to(device=device, dtype=torch.bfloat16)
        m_tmp.load_state_dict(base_sd, strict=True)
        base_prose_loss = eval_prose_loss(m_tmp, eval_prose_xs, device)
        del m_tmp
        torch.cuda.empty_cache()
        nrem_steps, rem_steps = 50, 90

    arms = [
        "R0_WakeNREM_Only",
        "R1_NaiveREM_LoRA_NoVerify",
        "R2_REM_SpectralRidge_NoVerify",
        "R3_REM_SpectralRidge_Verified",
    ]
    if args.arm_filter.strip():
        wanted = {x.strip() for x in args.arm_filter.split(",") if x.strip()}
        arms = [a for a in arms if a in wanted]

    out_p = pathlib.Path(args.out_json)
    payload: dict = {"base_prose_loss": round(base_prose_loss, 5), "arms": {}}
    for aname in arms:
        payload["arms"][aname] = run_rem_arm(
            aname, base_sd, cfg, tok, cycles, multihop, anchor_xs, eval_prose_xs, base_prose_loss,
            layer_ids=layer_ids, nrem_steps=nrem_steps, rem_steps=rem_steps, device=device,
        )
        if not args.dry_run_cpu:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.dry_run_cpu:
        print("R64_REM_SLEEP_DRY_RUN_PASSED", flush=True)
    else:
        print(f"DONE_RESEARCH64_REM_SLEEP -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
