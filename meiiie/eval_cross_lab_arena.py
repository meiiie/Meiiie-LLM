"""Cross-Lab UTF-8 BPB Evaluator & Blind A/B Arena (Meiiie-1B v4 vs Qwen3.5-4B).

Provides two tokenizer-agnostic, anti-gaming comparison tools:
1. Cross-Lab UTF-8 Bits-Per-Byte (BPB) across held-out Vietnamese literary, history,
   STEM, math, and Python passages using `evaluate_cross_lab_bpb_texts()` (fair across
   completely different vocabularies: VN-BPE-32k vs Qwen 151k).
2. Deterministic Blind A/B Ballot exporter & scorer for human preference grading between
   any two prediction files produced by `eval_meiiie_vs_qwen35_suite.py`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer

from meiiie.config import MeiiieConfig
from meiiie.eval_vn import evaluate_cross_lab_bpb_texts
from meiiie.model import MeiiieV2
from meiiie.tokenizer_v2 import KIEU_BENCHMARK

CROSS_LAB_BPB_PASSAGES: list[dict[str, str]] = [
    {
        "id": "kieu_16l",
        "domain": "classical_poetry",
        "text": KIEU_BENCHMARK,
    },
    {
        "id": "vn_prose_restraint",
        "domain": "literary_prose",
        "text": (
            "Gió bấc tràn về từ sớm, luồn qua mấy khe liếp nứa làm ngọn đèn dầu cứ chập chờn như sắp tắt. "
            "Ông Ba ngồi bó gối trên phản gỗ, nghe tiếng lá tre khô xào xạc ngoài ngõ mà chẳng buồn đứng dậy cài then. "
            "Cả đời làm ruộng, ông quen cảnh được mùa mất giá, chỉ ngại nhất những đêm rét ngọt kéo dài không thấy mặt trời."
        ),
    },
    {
        "id": "vn_history_geo",
        "domain": "history_geo",
        "text": (
            "Đồng bằng sông Cửu Long hình thành từ phù sa bồi đắp lâu đời của hệ thống sông Mê Kông, "
            "với mạng lưới kênh rạch chằng chịt nối liền các vùng miệt vườn trù phú. "
            "Trong những năm gần đây, xâm nhập mặn vào mùa khô buộc người dân phải chuyển đổi cơ cấu cây trồng "
            "và chủ động trữ nước ngọt ngay từ cuối mùa mưa."
        ),
    },
    {
        "id": "vn_stem_causal",
        "domain": "stem_causal",
        "text": (
            "Khi đun sôi nước ở vùng núi cao, áp suất khí quyển thấp hơn so với mực nước biển nên các phân tử nước "
            "cần ít năng lượng hơn để thắng lực nén từ bề mặt và chuyển sang thể hơi. "
            "Vì vậy nước sôi ở nhiệt độ thấp hơn 100 độ C, khiến việc luộc chín thực phẩm thường mất nhiều thời gian hơn."
        ),
    },
    {
        "id": "vn_math_reasoning",
        "domain": "math_reasoning",
        "text": (
            "Một cửa hàng niêm yết chiếc áo với giá 400 nghìn đồng. Trong đợt khuyến mãi, giá được giảm 25 phần trăm, "
            "tức là còn lại 300 nghìn đồng. Sau đó cửa hàng tiếp tục giảm thêm 10 phần trăm trên giá đã giảm, "
            "tương đương bớt đi 30 nghìn đồng nữa, nên giá cuối cùng khách hàng phải trả là 270 nghìn đồng."
        ),
    },
    {
        "id": "python_algo_bsearch",
        "domain": "python_code",
        "text": (
            "def binary_search(arr: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        if arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        ),
    },
]


def evaluate_meiiie_cross_lab_bpb(
    ckpt_path: Path,
    tokenizer_path: Path,
    device: torch.device,
) -> dict:
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = MeiiieConfig(**obj["config"])
    model = MeiiieV2(cfg)
    sd = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in obj["model"].items()}
    res = model.load_state_dict(sd, strict=False)
    bad_m = [k for k in res.missing_keys if k not in {"rope_cos", "rope_sin"}]
    bad_u = [k for k in res.unexpected_keys if k not in {"rope_cos", "rope_sin"}]
    if bad_m or bad_u:
        raise RuntimeError(f"Arena checkpoint mismatch: missing={bad_m[:4]}, unexpected={bad_u[:4]}")
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device)
    model.eval()
    tok = Tokenizer.from_file(str(tokenizer_path))

    def _enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False).ids

    overall = evaluate_cross_lab_bpb_texts(
        model,
        _enc,
        [p["text"] for p in CROSS_LAB_BPB_PASSAGES],
        device,
        max_seq_len=min(2048, cfg.max_seq_len),
    )
    by_domain: dict[str, dict[str, float]] = {}
    for p in CROSS_LAB_BPB_PASSAGES:
        by_domain[p["id"]] = evaluate_cross_lab_bpb_texts(
            model,
            _enc,
            [p["text"]],
            device,
            max_seq_len=min(2048, cfg.max_seq_len),
        )
    return {
        "model": ckpt_path.name,
        "step": int(obj.get("step", 0)),
        "overall": overall,
        "by_passage": by_domain,
    }


def evaluate_hf_cross_lab_bpb(model_id: str, device: torch.device) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True).to(device).eval()

    def _enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False)

    overall = evaluate_cross_lab_bpb_texts(
        model,
        _enc,
        [p["text"] for p in CROSS_LAB_BPB_PASSAGES],
        device,
        max_seq_len=2048,
        bos_token_id=tok.bos_token_id,
    )
    by_domain: dict[str, dict[str, float]] = {}
    for p in CROSS_LAB_BPB_PASSAGES:
        by_domain[p["id"]] = evaluate_cross_lab_bpb_texts(
            model,
            _enc,
            [p["text"]],
            device,
            max_seq_len=2048,
            bos_token_id=tok.bos_token_id,
        )
    return {"model": model_id, "overall": overall, "by_passage": by_domain}


def export_blind_ab_ballots(
    preds_left: list[dict],
    preds_right: list[dict],
    *,
    label_left: str,
    label_right: str,
    out_dir: Path,
    seed: int = 20261209,
) -> dict:
    """Create shuffled blind A/B grading files + sealed answer key."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id_l = {str(r["item_id"]): r for r in preds_left}
    by_id_r = {str(r["item_id"]): r for r in preds_right}
    shared = sorted(set(by_id_l) & set(by_id_r))
    if not shared:
        raise ValueError("No overlapping item_id found between left and right prediction sets")

    rng = random.Random(seed)
    ballots: list[dict] = []
    sealed_key: dict[str, dict[str, str]] = {}
    md_lines = [
        "# Phieu Cham Mu A/B (Blind Evaluation)",
        "",
        "Chon **A**, **B**, **Hoa**, hoac **Ca hai kem** cho tung cau ma khong xem file key.",
        "",
    ]

    for idx, item_id in enumerate(shared, 1):
        rl = by_id_l[item_id]
        rr = by_id_r[item_id]
        swap = rng.random() < 0.5
        a_lbl, a_txt = (label_right, rr["response"]) if swap else (label_left, rl["response"])
        b_lbl, b_txt = (label_left, rl["response"]) if swap else (label_right, rr["response"])
        ballots.append(
            {
                "ballot_id": idx,
                "item_id": item_id,
                "prompt": rl.get("prompt", rr.get("prompt", "")),
                "response_A": a_txt,
                "response_B": b_txt,
            }
        )
        sealed_key[item_id] = {"A": a_lbl, "B": b_lbl}
        md_lines.extend(
            [
                f"## Cau {idx} (`{item_id}`)",
                f"**De bai:** {rl.get('prompt', '')}",
                "",
                "### Phuong an A",
                "```text",
                str(a_txt).strip(),
                "```",
                "",
                "### Phuong an B",
                "```text",
                str(b_txt).strip(),
                "```",
                "",
            ]
        )

    (out_dir / "blind_ab_ballot.jsonl").write_text(
        "\n".join(json.dumps(b, ensure_ascii=False) for b in ballots) + "\n", encoding="utf-8"
    )
    (out_dir / "blind_ab_ballot.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "blind_ab_key.json").write_text(
        json.dumps(sealed_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"ballots": len(ballots), "out_dir": str(out_dir)}


def score_blind_ab_votes(votes: dict[str, str], sealed_key: dict[str, dict[str, str]]) -> dict:
    """Unseal blind votes ({item_id: 'A'|'B'|'tie'|'both_bad'}) into per-model win rates."""
    wins: dict[str, int] = {}
    ties = 0
    both_bad = 0
    counted = 0
    for item_id, choice in votes.items():
        if item_id not in sealed_key:
            continue
        c = choice.strip().upper()
        counted += 1
        if c in {"A", "B"}:
            winner = sealed_key[item_id][c]
            wins[winner] = wins.get(winner, 0) + 1
        elif c == "TIE":
            ties += 1
        else:
            both_bad += 1
    return {"counted": counted, "wins": wins, "ties": ties, "both_bad": both_bad}


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-lab UTF-8 BPB & Blind A/B Arena")
    ap.add_argument("--meiiie-ckpt", type=Path, default=None)
    ap.add_argument("--tokenizer", type=Path, default=Path("assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"))
    ap.add_argument("--hf-model", type=str, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res: dict = {}
    if args.meiiie_ckpt is not None:
        res["meiiie"] = evaluate_meiiie_cross_lab_bpb(args.meiiie_ckpt, args.tokenizer, device)
    if args.hf_model is not None:
        res["hf"] = evaluate_hf_cross_lab_bpb(args.hf_model, device)
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
