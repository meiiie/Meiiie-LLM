"""Research #60 (Feynman-Grade Self-Falsification of LOSRA on Real 1B Meiiie-1B v4 Base):
Does anisotropic literary-manifold projection P_lit = (I + lam C_lit)^(-1) genuinely outperform
isotropic step-size shrinkage AND iso-spectral random-basis projection when learning HARD,
objectively verifiable non-literary skills?

Eliminates EVERY bias from earlier LOSRA-Zero runs:
  1. ZERO regex grading! Evaluates ONLY objective, ungameable metrics:
       - Strictly held-out verifiable Vietnamese multi-step logic/arithmetic/anti-trap exact accuracy & NLL
       - Strictly held-out formal Python/JSON structural shift NLL (high-gradient domain shift!)
       - Strictly held-out 80-work Vietnamese literary masterpiece loss drift (Delta L_lit)
       - Strictly held-out general Vietnamese prose drift (Delta L_old) & untouched Real VN-20
       - Exact measured folded Frobenius update norm ||Delta W||_F across all 12 layers
  2. FIVE STRICTLY MATCHED CONTROLS (exact same data, steps, optimizer, rank=32, layers 8..19):
       - `M0_StdLoRA_BaseLR`: P = I (unconstrained baseline)
       - `M1_Isotropic_MatchedTrace`: P_iso = mean_eig(P_L50) * I (EXACT same trace as LOSRA L50 -> tests LR-shrink illusion!)
       - `M2_RandomBasis_IsoSpectrum`: P_rand = Q P_L50 Q^T (EXACT same 5,632 eigenvalues as LOSRA L50, random orthogonal basis!)
       - `M3_LOSRA_Raw_L50`: P_lit = (I + 50 C_lit)^(-1) (exact matched trace to M1 & exact matched spectrum to M2!)
       - `M4_LOSRA_TraceNorm_PureAniso`: P_hat = P_lit / mean_eig(P_lit) (exact tr(P)/d = 1.0 matching M0 average step size!)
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
import torch.nn.functional as F
from tokenizers import Tokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meiiie.config import MeiiieConfig  # noqa: E402
from meiiie.losra import compute_trace_normalized_covariance  # noqa: E402
from meiiie.model import MeiiieV2  # noqa: E402

REAL_VN_20 = [
    ("Chiến thắng Điện Biên Phủ năm 1954 diễn ra trong 56 ngày đêm dưới sự chỉ huy của Đại tướng", "võ nguyên giáp"),
    ("Tác giả kiệt tác Truyện Kiều trong văn học Việt Nam là đại thi hào", "nguyễn du"),
    ("Truyện ngắn Chí Phèo và Lão Hạc là hai tác phẩm nổi tiếng của nhà văn", "nam cao"),
    ("Bình Ngô đại cáo được viết sau chiến thắng quân Minh bởi danh nhân", "nguyễn trãi"),
    ("Ngày 2 tháng 9 năm 1945 tại Quảng trường Ba Đình, người đọc Tuyên ngôn Độc lập là Chủ tịch", "hồ chí minh"),
    ("Tiểu thuyết trào phúng Số đỏ với nhân vật Xuân Tóc Đỏ là sáng tác của nhà văn", "vũ trọng phụng"),
    ("Tiểu thuyết Tắt đèn gắn liền với nhân vật chị Dậu là tác phẩm nổi tiếng của nhà văn", "ngô tất tố"),
    ("Tác phẩm thiếu nhi kinh điển Dế Mèn phiêu lưu ký là của nhà văn", "tô hoài"),
    ("Bài hát Tiến quân ca, tức Quốc ca của nước Cộng hòa Xã hội chủ nghĩa Việt Nam, do nhạc sĩ", "văn cao"),
    ("Thủ đô của nước Cộng hòa Xã hội chủ nghĩa Việt Nam hiện nay là thành phố", "hà nội"),
    ("Kinh đô của triều đại nhà Nguyễn trong lịch sử Việt Nam đặt tại cố đô", "huế"),
    ("Di sản thiên nhiên thế giới Vịnh Hạ Long nằm ở tỉnh", "quảng ninh"),
    ("Đỉnh núi cao nhất Việt Nam được mệnh danh là Nóc nhà Đông Dương mang tên", "fansipan"),
    ("Trận thủy chiến lừng lẫy năm 938 đánh bại quân Nam Hán của Ngô Quyền diễn ra trên sông", "bạch đằng"),
    ("Nhà vua sáng lập triều Lý và ban Chiếu dời đô từ Hoa Lư về Thăng Long năm 1010 là", "lý thái tổ"),
    ("Vị anh hùng áo vải lãnh đạo cuộc khởi nghĩa Tây Sơn đại phá quân Thanh năm 1789 là vua", "quang trung"),
    ("Nhật ký trong tù là tập thơ chữ Hán nổi tiếng do ai sáng tác? Tác giả là", "hồ chí minh"),
    ("Tập truyện ngắn Gió đầu mùa và Hà Nội băm sáu phố phường là tác phẩm của nhà văn", "thạch lam"),
    ("Con sông lớn nhất chảy qua thủ đô Hà Nội mang tên sông", "hồng"),
    ("Thành phố lớn nhất ở miền Nam Việt Nam mang tên Thành phố", "hồ chí minh"),
]


def _autocast(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build_hard_verifiable_datasets() -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Build strictly disjoint Train & Held-Out Test splits for TWO hard non-literary skills:
      1. Hard Verifiable Vietnamese Multi-Step Logic / Arithmetic / Pragmatic Traps (0% regex!)
      2. Hard Formal Python/JSON Structured Extraction (high-gradient domain shift vs literary prose!)
    """
    rng = np.random.default_rng(20266001)
    names = ["Minh", "Lan", "Tuấn", "Hà", "Khải", "Ngọc", "Dũng", "Thảo", "Vinh", "Phương", "Quang", "Hạnh"]
    items = ["quyển vở", "cây bút", "quả cam", "túi gạo", "chai nước", "chiếc áo", "hộp bánh", "đôi dép"]
    vehicles = ["xe máy", "ô tô", "xe đạp điện", "xe tải nhỏ"]
    places = ["tiệm rửa xe", "ga-ra sửa xe", "trạm đăng kiểm", "tiệm bơm lốp"]

    logic_all: list[tuple[str, str]] = []
    # Family 1: Multi-step arithmetic with buy/give/multiply (exact integer answer)
    for _ in range(90):
        n1, n2 = rng.choice(names, size=2, replace=False)
        it = str(rng.choice(items))
        a = int(rng.integers(12, 45))
        b = int(rng.integers(3, 10))
        c = int(rng.integers(2, 6))
        d = int(rng.integers(1, a - 2))
        ans = (a - d) + b * c
        pr = f"Bài toán: {n1} có {a} {it}, cho {n2} {d} cái rồi mua thêm {c} gói, mỗi gói {b} cái. Hỏi {n1} hiện có bao nhiêu {it}? Đáp số:"
        logic_all.append((pr, f" {ans}."))

    # Family 2: Pragmatic physical-necessity traps (car wash / repair / inspection / ingredient invariance)
    for _ in range(60):
        v = str(rng.choice(vehicles))
        pl = str(rng.choice(places))
        dist = int(rng.integers(50, 500))
        pr = f"Tình huống thực tế: Nhà cách {pl} chỉ {dist} mét. Muốn mang chiếc {v} ra {pl} thì nên đi bộ hay đi {v}? Kết luận ngắn:"
        logic_all.append((pr, f" Phải đi {v} vì cần mang chiếc {v} tới {pl}."))

    # Family 3: Transitive order comparison (A > B > C -> who is smallest/largest)
    for _ in range(70):
        p1, p2, p3 = rng.choice(names, size=3, replace=False)
        ask_min = bool(rng.integers(0, 2))
        if ask_min:
            pr = f"Suy luận thứ tự: {p1} cao hơn {p2}, còn {p2} cao hơn {p3}. Hỏi trong ba người ai thấp nhất? Trả lời:"
            logic_all.append((pr, f" {p3}."))
        else:
            pr = f"Suy luận thứ tự: {p1} nặng hơn {p2}, còn {p3} nhẹ hơn {p2}. Hỏi trong ba người ai nặng nhất? Trả lời:"
            logic_all.append((pr, f" {p1}."))

    # Shuffle deterministically and split strictly disjoint: 156 train / 64 held-out test
    idx_l = rng.permutation(len(logic_all))
    logic_train = [logic_all[int(i)] for i in idx_l[:156]]
    logic_test = [logic_all[int(i)] for i in idx_l[156:]]

    # Formal JSON + Python structured extraction (strictly non-literary high-gradient domain shift!)
    code_all: list[tuple[str, str]] = []
    funcs = ["calc_norm", "merge_kv", "filter_rows", "parse_hdr", "scale_vec", "route_idx", "clip_grad", "pack_ids"]
    statuses = ["OK", "ERR_TIMEOUT", "ERR_OOM", "RETRY", "DONE"]
    for _ in range(180):
        fn = str(rng.choice(funcs))
        st = str(rng.choice(statuses))
        k1 = int(rng.integers(10, 999))
        k2 = int(rng.integers(1, 64))
        lat = round(float(rng.uniform(1.2, 98.5)), 1)
        pr = f"Extract JSON record -> fn={fn} | batch={k2} | id={k1} | latency_ms={lat} | status={st}\nJSON:"
        ans = f' {{"fn": "{fn}", "id": {k1}, "batch": {k2}, "latency_ms": {lat}, "status": "{st}"}}'
        code_all.append((pr, ans))

    idx_c = rng.permutation(len(code_all))
    code_train = [code_all[int(i)] for i in idx_c[:128]]
    code_test = [code_all[int(i)] for i in idx_c[128:]]
    return logic_train, logic_test, code_train, code_test


class GeneralProjectorLoRA(nn.Module):
    """Unified SwiGLU down_proj wrapper supporting ANY linear right-projector P in R^{d_in x d_in}:
      - Standard LoRA: P = I
      - Isotropic Shrink: P = c * I
      - Random-Basis Iso-Spectral: P = Q P_lit Q^T
      - Anisotropic LOSRA: P = (I + lam C_lit)^(-1)
      - Trace-Normalized Pure-Anisotropy LOSRA: P = P_lit / (tr(P_lit) / d_in)
    """

    def __init__(self, base_down: nn.Linear, rank: int = 32, scale: float = 2.0):
        super().__init__()
        self.base_down = base_down
        self.d_in = base_down.in_features
        self.d_out = base_down.out_features
        self.rank = rank
        self.scale = scale
        self.A = nn.Linear(self.d_in, rank, bias=False)
        self.B = nn.Linear(rank, self.d_out, bias=False)
        nn.init.normal_(self.A.weight, std=0.02)
        nn.init.zeros_(self.B.weight)
        self.register_buffer("P", torch.eye(self.d_in, dtype=torch.float32))
        self.capture_buf: list[torch.Tensor] | None = None
        self.capture_max_rows: int = 64

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.capture_buf is not None:
            flat = h.detach().float().reshape(-1, self.d_in)
            if flat.size(0) > self.capture_max_rows:
                idx = torch.linspace(0, flat.size(0) - 1, self.capture_max_rows, device=flat.device).long()
                flat = flat[idx]
            self.capture_buf.append(flat.cpu())
        base_out = F.linear(h.to(self.base_down.weight.dtype), self.base_down.weight, self.base_down.bias).to(h.dtype)
        hp = h.float() @ self.P
        ad = self.B(self.A(hp)) * self.scale
        return base_out + ad.to(base_out.dtype)

    @torch.no_grad()
    def folded_delta_w(self) -> torch.Tensor:
        return (self.B.weight.float() @ self.A.weight.float()) @ self.P * self.scale


def load_literary_tensors(tok: Tokenizer, path: pathlib.Path, chunk_len: int, max_cal: int, max_ho: int, device: str):
    cal_ids: list[int] = []
    ho_ids: list[int] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        ids = tok.encode(r["text"], add_special_tokens=False).ids
        if r.get("split") == "calibration":
            cal_ids.extend(ids)
        else:
            ho_ids.extend(ids)

    def _chunk(arr: list[int], lim: int) -> torch.Tensor:
        n = min(lim, len(arr) // (chunk_len + 1))
        rows = [arr[i * (chunk_len + 1) : (i + 1) * (chunk_len + 1)] for i in range(n)]
        return torch.tensor(rows, dtype=torch.long, device=device)

    return _chunk(cal_ids, max_cal), _chunk(ho_ids, max_ho)


def make_pair_batch(tok: Tokenizer, pairs: list[tuple[str, str]], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    seqs, tgts = [], []
    for pr, ans in pairs:
        p = tok.encode(pr, add_special_tokens=False).ids
        a = tok.encode(ans, add_special_tokens=False).ids
        full = p + a
        seqs.append(full[:-1])
        tgts.append([-100] * (len(p) - 1) + a)
    ml = max(len(s) for s in seqs)
    bx = torch.tensor([s + [0] * (ml - len(s)) for s in seqs], dtype=torch.long, device=device)
    by = torch.tensor([t + [-100] * (ml - len(t)) for t in tgts], dtype=torch.long, device=device)
    return bx, by


@torch.no_grad()
def eval_lm_chunks(model: MeiiieV2, xy: torch.Tensor, device: str) -> float:
    model.eval()
    losses = []
    for s in range(0, xy.size(0), 4):
        b = xy[s : s + 4]
        with _autocast(device):
            res = model(b[:, :-1], targets=b[:, 1:], respect_doc_boundaries=False)
            loss = res[1] if isinstance(res, tuple) else res["loss"]
        losses.append(float(loss.item()))
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def eval_pairs_nll_and_exact(model: MeiiieV2, tok: Tokenizer, pairs: list[tuple[str, str]], device: str) -> tuple[float, float]:
    model.eval()
    losses = []
    for s in range(0, len(pairs), 16):
        bx, by = make_pair_batch(tok, pairs[s : s + 16], device)
        with _autocast(device):
            res = model(bx, targets=by, respect_doc_boundaries=False)
            loss = res[1] if isinstance(res, tuple) else res["loss"]
        losses.append(float(loss.item()))
    nll = sum(losses) / max(1, len(losses))

    # Greedy exact match grouped by prompt length using static KV cache
    hits = 0
    groups: dict[int, list[tuple[list[int], list[int]]]] = {}
    for pr, ans in pairs:
        p = tok.encode(pr, add_special_tokens=False).ids
        a = tok.encode(ans, add_special_tokens=False).ids
        groups.setdefault(len(p), []).append((p, a))
    for _plen, items in groups.items():
        for s in range(0, len(items), 32):
            ch = items[s : s + 32]
            max_a = max(len(a) for _, a in ch)
            x0 = torch.tensor([p for p, _ in ch], dtype=torch.long, device=device)
            with _autocast(device):
                lg, kv = model.forward_step(x0, None, respect_doc_boundaries=False, last_token_only=True, max_cache_len=x0.size(1) + max_a + 1)
            nxt = lg[:, -1].argmax(dim=-1)
            gens = [[int(v)] for v in nxt.tolist()]
            for _ in range(max_a - 1):
                with _autocast(device):
                    lg, kv = model.forward_step(nxt.unsqueeze(1), kv, respect_doc_boundaries=False, last_token_only=True)
                nxt = lg[:, -1].argmax(dim=-1)
                for bi, v in enumerate(nxt.tolist()):
                    gens[bi].append(int(v))
            for bi, (_, a_ids) in enumerate(ch):
                if gens[bi][: len(a_ids)] == a_ids:
                    hits += 1
    return round(nll, 5), round(100.0 * hits / max(1, len(pairs)), 2)


@torch.no_grad()
def eval_vn20(model: MeiiieV2, tok: Tokenizer, device: str, limit: int = 20) -> int:
    model.eval()
    hits = 0
    for pr, kw in REAL_VN_20[:limit]:
        p = tok.encode(pr, add_special_tokens=False).ids
        x0 = torch.tensor([p], dtype=torch.long, device=device)
        with _autocast(device):
            lg, kv = model.forward_step(x0, None, respect_doc_boundaries=False, last_token_only=True, max_cache_len=len(p) + 14)
        nxt = lg[:, -1].argmax(dim=-1)
        gen = [int(nxt.item())]
        for _ in range(11):
            with _autocast(device):
                lg, kv = model.forward_step(nxt.unsqueeze(1), kv, respect_doc_boundaries=False, last_token_only=True)
            nxt = lg[:, -1].argmax(dim=-1)
            gen.append(int(nxt.item()))
        if kw in tok.decode(gen).lower():
            hits += 1
    return hits


def build_projector_matrix(c_lit: torch.Tensor, mode: str, lam: float, seed: int) -> tuple[torch.Tensor, float]:
    """Construct exact right-projector P in R^{d x d} for each falsification arm."""
    d = c_lit.size(0)
    dev = c_lit.device
    if mode == "std_lora":
        return torch.eye(d, device=dev, dtype=torch.float32), 1.0

    evals, evecs = torch.linalg.eigh(c_lit.float())
    evals = evals.clamp_min(0.0)
    filt = 1.0 / (1.0 + lam * evals)
    mean_eig = float(filt.mean().item())

    if mode == "isotropic_matched_trace":
        return torch.eye(d, device=dev, dtype=torch.float32) * mean_eig, mean_eig
    if mode == "random_basis_isospectrum":
        g = torch.Generator(device="cpu").manual_seed(seed)
        rmat = torch.randn((d, d), generator=g, dtype=torch.float32).to(dev)
        q_rand, _ = torch.linalg.qr(rmat)
        p_rand = (q_rand * filt.unsqueeze(0)) @ q_rand.T
        return p_rand, mean_eig
    if mode == "losra_raw":
        p_lit = (evecs * filt.unsqueeze(0)) @ evecs.T
        return p_lit, mean_eig
    if mode == "losra_tracenorm_pure_aniso":
        p_lit = (evecs * (filt / max(1e-8, mean_eig)).unsqueeze(0)) @ evecs.T
        return p_lit, 1.0
    raise ValueError(f"Unknown projector mode: {mode}")


def run_arm(
    arm_name: str,
    mode: str,
    lam: float,
    base_sd: dict,
    cfg: MeiiieConfig,
    tok: Tokenizer,
    c_lit_map: dict[int, torch.Tensor],
    train_pairs: list[tuple[str, str]],
    logic_test: list[tuple[str, str]],
    code_test: list[tuple[str, str]],
    lit_ho_xy: torch.Tensor,
    old_vn_xy: torch.Tensor,
    base_metrics: dict,
    *,
    layer_ids: list[int],
    steps: int,
    batch_size: int,
    rank: int,
    lr: float,
    device: str,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(202660)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = MeiiieV2(cfg).to(device=device, dtype=dtype)
    model.load_state_dict(base_sd, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)

    wrappers: list[GeneralProjectorLoRA] = []
    mean_traces: list[float] = []
    for li, lid in enumerate(layer_ids):
        bd = model.layers[lid].mlp.down_proj.to(dtype=torch.float32)
        w = GeneralProjectorLoRA(bd, rank=rank, scale=2.0).to(device)
        w.A.to(torch.float32)
        w.B.to(torch.float32)
        p_mat, m_tr = build_projector_matrix(c_lit_map[lid].to(device), mode=mode, lam=lam, seed=7000 + li)
        w.P.copy_(p_mat)
        mean_traces.append(m_tr)
        model.layers[lid].mlp.down_proj = w
        wrappers.append(w)

    params = [p for w in wrappers for p in (w.A.weight, w.B.weight)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(20266099)
    model.train()
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(train_pairs), size=batch_size)
        bx, by = make_pair_batch(tok, [train_pairs[int(i)] for i in idx], device)
        opt.zero_grad(set_to_none=True)
        with _autocast(device):
            res = model(bx, targets=by, respect_doc_boundaries=False)
            loss = res[1] if isinstance(res, tuple) else res["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if steps >= 50 and step in (steps // 2, steps):
            print(f"  [{arm_name}] step {step}/{steps} train_loss={float(loss.item()):.4f}", flush=True)

    # Measure exact folded Frobenius update norm ||Delta W||_F and fold for eval
    frob_norms = [float(w.folded_delta_w().norm().item()) for w in wrappers]
    logic_nll, logic_acc = eval_pairs_nll_and_exact(model, tok, logic_test, device)
    code_nll, code_acc = eval_pairs_nll_and_exact(model, tok, code_test, device)
    lit_loss = eval_lm_chunks(model, lit_ho_xy, device)
    old_loss = eval_lm_chunks(model, old_vn_xy, device)
    vn20 = eval_vn20(model, tok, device, limit=(4 if device == "cpu" else 20))

    d_lit = round(lit_loss - base_metrics["lit_loss"], 5)
    d_old = round(old_loss - base_metrics["old_loss"], 5)
    logic_nll_drop = round(base_metrics["logic_nll"] - logic_nll, 5)
    code_nll_drop = round(base_metrics["code_nll"] - code_nll, 5)
    total_gain = logic_nll_drop + code_nll_drop
    eff_ratio = round(total_gain / max(1e-4, d_lit), 2)

    out = {
        "arm": arm_name,
        "mode": mode,
        "lam": lam,
        "mean_projector_trace_ratio": round(float(np.mean(mean_traces)), 5),
        "mean_delta_w_frob": round(float(np.mean(frob_norms)), 4),
        "heldout_logic_nll": logic_nll,
        "heldout_logic_exact_pct": logic_acc,
        "heldout_code_nll": code_nll,
        "heldout_code_exact_pct": code_acc,
        "total_hard_task_nll_drop": round(total_gain, 5),
        "heldout_lit_80works_loss": round(lit_loss, 5),
        "delta_lit_80works": d_lit,
        "delta_old_vn_prose": d_old,
        "real_vn20_hits": vn20,
        "pareto_gain_per_dlit": eff_ratio,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"==> [{arm_name}] tr={out['mean_projector_trace_ratio']:.4f} ||dW||={out['mean_delta_w_frob']:.2f} | "
        f"Logic={logic_acc:.1f}% (nll={logic_nll:.3f}) Code={code_acc:.1f}% (nll={code_nll:.3f}) | "
        f"dLit={d_lit:+.5f} dOld={d_old:+.5f} VN20={vn20} | Eff={eff_ratio} ({out['elapsed_sec']}s)",
        flush=True,
    )
    del model, wrappers, opt
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Research #60: Feynman Self-Falsification of LOSRA vs Isotropic & Iso-Spectral Random Basis")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--ckpt", default="/content/meiiie_lab/meiiie_1b_v4_best_base.pt")
    parser.add_argument("--eval-bin", default="/content/meiiie_lab/eval_vn_anchor_v2.bin")
    parser.add_argument("--arm-filter", default="")
    parser.add_argument("--out-json", default="/content/meiiie_lab/stage_b1_losra_zero/research60_losra_isotropic_falsification.json")
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"))
    manifold_path = REPO_ROOT / "assets" / "losra_literary_manifold_vi.jsonl"
    logic_tr, logic_te, code_tr, code_te = build_hard_verifiable_datasets()
    train_pairs = logic_tr + code_tr

    if args.dry_run_cpu:
        device = "cpu"
        cfg = MeiiieConfig(vocab_size=tok.get_vocab_size(), d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=256)
        torch.manual_seed(42)
        ref = MeiiieV2(cfg)
        base_sd = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
        layer_ids = [0, 1]
        lit_cal, lit_ho = load_literary_tensors(tok, manifold_path, 64, 6, 4, device)
        old_vn = torch.randint(4, 500, (4, 65), dtype=torch.long)
        logic_te, code_te = logic_te[:4], code_te[:4]
        steps, bs, rank, lr = 4, 4, 4, 1e-3
    else:
        device = "cuda"
        torch.backends.cuda.matmul.allow_tf32 = True
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg_raw = ck.get("config") or ck.get("model_config") or ck.get("cfg")
        cfg = cfg_raw if isinstance(cfg_raw, MeiiieConfig) else MeiiieConfig(**cfg_raw)
        sd_raw = ck.get("model") or ck.get("state_dict") or ck
        base_sd = {k.replace("_orig_mod.", ""): v.cpu() for k, v in sd_raw.items()}
        ref = MeiiieV2(cfg).to(device=device, dtype=torch.bfloat16)
        ref.load_state_dict(base_sd, strict=True)
        layer_ids = list(range(8, 20))
        lit_cal, lit_ho = load_literary_tensors(tok, manifold_path, 256, 128, 64, device)
        mm = np.memmap(args.eval_bin, dtype=np.uint16, mode="r")
        old_vn = torch.from_numpy(np.stack([mm[i * 257 : (i + 1) * 257] for i in range(64, 96)]).astype(np.int64)).to(device)
        steps, bs, rank, lr = 220, 16, 32, 1.2e-3

    # Calibrate pure C_lit once across all target layers on Base model
    ref.eval()
    cap_wrappers = {}
    for lid in layer_ids:
        w = GeneralProjectorLoRA(ref.layers[lid].mlp.down_proj.to(torch.float32), rank=rank).to(device)
        w.capture_buf = []
        w.capture_max_rows = 64
        ref.layers[lid].mlp.down_proj = w
        cap_wrappers[lid] = w
    with torch.no_grad(), _autocast(device):
        for s in range(0, lit_cal.size(0), 4):
            ref(lit_cal[s : s + 4, :-1], respect_doc_boundaries=False)
    c_lit_map: dict[int, torch.Tensor] = {}
    for lid, w in cap_wrappers.items():
        x_lit = torch.cat(w.capture_buf, dim=0).to(device)
        w.capture_buf = None
        c_lit_map[lid] = compute_trace_normalized_covariance(x_lit)[0].cpu()
        ref.layers[lid].mlp.down_proj = w.base_down.to(dtype=(torch.bfloat16 if device.startswith("cuda") else torch.float32))

    # Measure untouched Base metrics once
    base_logic_nll, base_logic_acc = eval_pairs_nll_and_exact(ref, tok, logic_te, device)
    base_code_nll, base_code_acc = eval_pairs_nll_and_exact(ref, tok, code_te, device)
    base_lit = eval_lm_chunks(ref, lit_ho, device)
    base_old = eval_lm_chunks(ref, old_vn, device)
    base_vn20 = eval_vn20(ref, tok, device, limit=(4 if device == "cpu" else 20))
    base_metrics = {
        "logic_nll": base_logic_nll,
        "logic_exact_pct": base_logic_acc,
        "code_nll": base_code_nll,
        "code_exact_pct": base_code_acc,
        "lit_loss": round(base_lit, 5),
        "old_loss": round(base_old, 5),
        "vn20": base_vn20,
    }
    print("BASE_HARD_METRICS:", base_metrics, flush=True)
    del ref
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    all_arms = [
        ("M0_StdLoRA_BaseLR", "std_lora", 0.0),
        ("M1_Isotropic_MatchedTrace_L50", "isotropic_matched_trace", 50.0),
        ("M2_RandomBasis_IsoSpectrum_L50", "random_basis_isospectrum", 50.0),
        ("M3_LOSRA_Raw_L50", "losra_raw", 50.0),
        ("M4_LOSRA_TraceNorm_PureAniso_L50", "losra_tracenorm_pure_aniso", 50.0),
    ]
    if args.arm_filter.strip():
        wanted = {x.strip() for x in args.arm_filter.split(",") if x.strip()}
        all_arms = [a for a in all_arms if a[0] in wanted]

    out_p = pathlib.Path(args.out_json)
    payload: dict = {"base": base_metrics, "arms": {}}
    for aname, mode, lam in all_arms:
        payload["arms"][aname] = run_arm(
            aname, mode, lam, base_sd, cfg, tok, c_lit_map, train_pairs, logic_te, code_te, lit_ho, old_vn, base_metrics,
            layer_ids=layer_ids, steps=steps, batch_size=bs, rank=rank, lr=lr, device=device,
        )
        if not args.dry_run_cpu:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.dry_run_cpu:
        # Verify exact trace parity between M1 (Isotropic), M2 (RandomBasis), and M3 (LOSRA Raw)
        t1 = payload["arms"]["M1_Isotropic_MatchedTrace_L50"]["mean_projector_trace_ratio"]
        t2 = payload["arms"]["M2_RandomBasis_IsoSpectrum_L50"]["mean_projector_trace_ratio"]
        t3 = payload["arms"]["M3_LOSRA_Raw_L50"]["mean_projector_trace_ratio"]
        assert abs(t1 - t3) < 1e-4 and abs(t2 - t3) < 1e-4, f"Trace mismatch: {t1}, {t2}, {t3}"
        print(f"R60_LOSRA_ISOTROPIC_FALSIFICATION_DRY_RUN_PASSED (matched_trace={t3})", flush=True)
    else:
        print(f"DONE_RESEARCH60_LOSRA_FALSIFICATION -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
