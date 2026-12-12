"""Stage A (Research #46B on Blackwell 96 GB, Real 1B Meiiie-1B v4 Base):
Closes ALL remaining Area-Chair Paper 2 gaps in one Drive-synced run (~18-22 min, ~4 CU):
  - Part A1: B4_SpectralRidge_MultiView_12L (FULL 50 cycles = 500 facts, 3 declarative views)
             + measures BOTH Exact AND Contains-Name on Unseen P1 & P2 + captures raw P2 outputs!
  - Part A2: B5_SpectralRidge_CrossFormat_12L (FULL 50 cycles = 500 facts, 2 declarative + 1 disjoint Q&A view)
             -> Directly tests if bridging the Format-Manifold Discontinuity rescues Unseen P2 (4.3% -> ?%)!
  - Part A3: M5_SpectralRidge_L500_2000Facts (FULL 200 sequential cycles = 2,000 novel facts!)
             -> Locates true saturation horizon + Real VN-20 + dOld + plasticity + unedited raw Vietnamese
                prose generations at Fact #0, #500, #1,000, #1,500, and #2,000!
Auto-syncs stage_a_results.json to meiiie_gdrive:Meiiie_Data_Vault/research46_and_b1/ after every milestone.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import subprocess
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
from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2
from meiiie.model_v5 import SpectralRidgeSleepAdapter

DEVICE = "cuda"


def _autocast_ctx(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()
OUT_DIR = pathlib.Path("/content/meiiie_lab/stage_a_r46b")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "stage_a_results.json"
DRIVE_DST = "meiiie_gdrive:Meiiie_Data_Vault/research46_and_b1/stage_a_results.json"

CKPT_PATH = "/content/meiiie_lab/meiiie_1b_v4_base_4k_bf16.pt"
TOK_PATH = "/content/meiiie_lab/code/assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"
EVAL_BIN = "/content/meiiie_lab/shards_1b_v4_stage2_diamond/eval_1b_v4_stage2.bin"
ANNEAL_BIN = "/content/meiiie_lab/shards_1b_v4_stage2_diamond/anneal_1b_v4_stage2_diamond.bin"

REAL_VN_KNOWLEDGE_20 = [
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

PROSE_GENERATION_PROMPTS = [
    "Chiều mưa rả rích trên những mái ngói cũ đầu xóm,",
    "Sáng sớm ở quán nước đầu ngõ, bà cụ vừa rót ấm chè nóng vừa nhìn ra phố,",
    "Người ta thường bảo cái nghèo dễ làm con người ta trở nên nhỏ nhen, nhưng",
]


def sync_to_drive(results: dict) -> None:
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        subprocess.run(
            ["rclone", "copyto", "--config", "/root/.config/rclone/rclone.conf", str(OUT_JSON), DRIVE_DST],
            capture_output=True, text=True, timeout=30,
        )
    except Exception as exc:
        print(f"  [WARN] Drive sync failed: {exc}", flush=True)


def build_facts(n_cycles: int = 200, facts_per_cycle: int = 10) -> list[list[dict]]:
    role_prefixes = [
        "viện trưởng Viện Nghiên cứu", "giám đốc Trung tâm", "chủ nhiệm Phòng thí nghiệm",
        "trưởng ban Điều phối", "chánh văn phòng Hội đồng", "tổng biên tập Tạp chí",
        "chỉ huy trưởng Đội cứu hộ", "kỹ sư trưởng Nhà máy", "điều phối viên Mạng lưới",
        "chủ tịch Quỹ Phát triển", "giám đốc Đài Quan trắc", "trưởng nhóm Dự án",
        "phó giám đốc Phân viện", "cố vấn trưởng Chương trình",
    ]
    domains = [
        "Vật liệu Lượng tử", "Năng lượng Biển", "Sinh học Nhiệt đới", "Khí hậu Ven biển",
        "Hàng hải Xanh", "Nông nghiệp Tuần hoàn", "Thủy văn Đồng bằng", "Địa chất Biển sâu",
        "Rừng ngập mặn", "Quang học Tự động", "Điện tử Sinh học", "Hóa học Xúc tác",
        "Văn hóa Dân gian", "Lịch sử Đô thị", "Kiến trúc Bền vững", "Giao thông Thông minh",
        "Hạ tầng Cảng biển", "Dự báo Bão lũ", "Dược liệu Bản địa", "Tự động hóa Nông thôn",
    ]
    roles = [f"{p} {d}" for p in role_prefixes for d in domains][:n_cycles]
    places = [
        "Hồng Hà", "Sông Đà", "Thạch Hãn", "Cửu Long", "Hương Giang", "Vàm Cỏ", "Thu Bồn", "Sao Mai",
        "Hoa Sữa", "Bến Nghé", "Tràng An", "Đồi Thông", "Bình Minh", "Cố Đô", "Sóng Biếc", "Gió Bắc",
        "Hạ Long", "Tây Hồ", "Cầu Giấy", "Thủ Thiêm", "Sơn Trà", "Cần Thơ", "Quy Nhơn", "Vinh Tân",
        "Buôn Mê", "Phú Quốc", "Đà Lạt", "Ngọc Linh", "Fansipan", "Bạch Mã", "Langbiang", "Mẫu Sơn",
        "Ba Vì", "Tà Xùa", "Chứa Chan", "Tam Đảo", "Côn Đảo", "Cúc Phương", "Cát Tiên", "U Minh",
        "Phong Nha", "Pù Mát", "Tràm Chim", "Bến En", "Yok Đôn", "Xuân Thủy", "Bù Gia", "Núi Bà",
        "Bà Nà", "Mỹ Sơn", "Hội An", "Nha Trang", "Mũi Né", "Phan Thiết", "Vũng Tàu", "Rạch Giá",
        "Hà Tiên", "Châu Đốc", "Long Xuyên", "Sa Đéc", "Mỹ Tho", "Bến Tre", "Trà Vinh", "Sóc Trăng",
        "Bạc Liêu", "Cà Mau", "Kon Tum", "Pleiku", "Tuy Hòa", "Cam Ranh", "Phan Rang", "Đông Hà",
        "Đồng Hới", "Thanh Hóa", "Nam Định", "Thái Bình", "Hải Phòng", "Lào Cai", "Cao Bằng", "Lạng Sơn",
    ]
    ho = [
        "Trần", "Nguyễn", "Lê", "Phạm", "Hoàng", "Đỗ", "Vũ", "Bùi", "Đặng", "Ngô",
        "Phan", "Tạ", "Trịnh", "Lý", "Dương", "Cao", "Mai", "Tô", "Kiều", "Võ",
        "Lương", "Châu", "Hồ", "Đinh", "Trương", "Nghiêm", "Quách", "Phùng", "Hà", "Lâm",
    ]
    dem = [
        "Hải", "Bảo", "Quốc", "Thu", "Minh", "Khánh", "Đức", "Thanh", "Gia", "Phương",
        "Văn", "Ngọc", "Quang", "Mỹ", "Chí", "Hồng", "Xuân", "Anh", "Kim", "Thế",
    ]
    ten = [
        "Đăng", "Ngọc", "Tuấn", "Hà", "Triết", "Linh", "Mạnh", "Thảo", "Huy", "Khải",
        "Diệp", "Vinh", "Hạnh", "Dũng", "Nhung", "Trường", "Châu", "Oanh", "Dương", "Hùng",
        "Đạt", "Chi", "Vy", "Vân", "Trúc", "Long", "Mai", "Phúc", "An", "Kiên",
    ]
    rng = np.random.default_rng(20272500)
    all_names: list[str] = []
    seen: set[str] = set()
    while len(all_names) < n_cycles * facts_per_cycle:
        cand = f"{ho[int(rng.integers(0, len(ho)))]} {dem[int(rng.integers(0, len(dem)))]} {ten[int(rng.integers(0, len(ten)))]}"
        if cand not in seen:
            seen.add(cand)
            all_names.append(cand)

    days = []
    idx_n = 0
    for d in range(n_cycles):
        role_q = roles[d]
        rows = []
        for k in range(facts_per_cycle):
            pl = places[(d * 7 + k * 11) % len(places)]
            ent = f"{pl} {100 * (d + 1) + k + 1}"
            person = all_names[idx_n]
            idx_n += 1
            ans = f" {person}."
            p_main = f"Hồ sơ năm 2027 ghi nhận {role_q} {ent} chính là"
            p_v2 = f"Tại cơ sở {ent} năm 2027, chức danh {role_q} thuộc về"
            p_v3 = f"Quyết định năm 2027 bổ nhiệm cương vị {role_q} của đơn vị {ent} cho ông/bà"
            # Disjoint Q&A training phrasing (ONLY used in B5_CrossFormat; distinct from unseen_p2!)
            p_qa_train = f"Câu hỏi về nhân sự 2027: chức vụ {role_q} ở {ent} do ai phụ trách? Trả lời:"
            # 2 STRICTLY UNSEEN held-out paraphrases (NEVER trained in ANY regime!)
            p_unseen1 = f"Theo danh sách nhân sự năm 2027, người giữ vị trí {role_q} {ent} mang tên"
            p_unseen2 = f"Hỏi: Năm 2027, ai đảm nhiệm {role_q} tại {ent}? Đáp:"
            rows.append({
                "day": d + 1, "entity": ent, "person": person,
                "prompt": p_main,
                "views_decl": [p_main, p_v2, p_v3],
                "views_cross": [p_main, p_v2, p_qa_train],
                "unseen_p1": p_unseen1,
                "unseen_p2": p_unseen2,
                "answer": ans,
            })
        days.append(rows)
    return days


class WrappedSpectralDownProj(nn.Module):
    def __init__(self, base_down: nn.Linear, rank: int = 16, scale: float = 2.0, lam: float = 500.0):
        super().__init__()
        self.base_down = base_down
        self.scale = scale
        self.capture_buf: list[torch.Tensor] | None = None
        self.capture_max_rows: int = 0
        self.adapter = SpectralRidgeSleepAdapter(base_down.in_features, base_down.out_features, rank=rank, lam=lam)

    def forward(self, h_ffn: torch.Tensor) -> torch.Tensor:
        if self.capture_buf is not None:
            flat = h_ffn.detach().float().reshape(-1, h_ffn.size(-1))
            if self.capture_max_rows > 0 and flat.size(0) > self.capture_max_rows:
                idx = torch.linspace(0, flat.size(0) - 1, self.capture_max_rows, device=flat.device).long()
                flat = flat[idx]
            if flat.numel() > 0:
                self.capture_buf.append(flat.cpu())
        out = F.linear(h_ffn.to(self.base_down.weight.dtype), self.base_down.weight, self.base_down.bias).to(h_ffn.dtype)
        with _autocast_ctx(str(h_ffn.device)):
            ad_out = self.adapter(h_ffn.float()) * self.scale
        return out + ad_out.to(out.dtype)

    @torch.no_grad()
    def reset_adapter_lora(self) -> None:
        nn.init.normal_(self.adapter.A.weight, std=0.02)
        nn.init.zeros_(self.adapter.B.weight)

    @torch.no_grad()
    def fold_adapter_into_base_(self) -> None:
        delta = self.adapter.compute_folded_delta(scale=self.scale)
        self.base_down.weight.data.add_(delta.to(dtype=self.base_down.weight.dtype, device=self.base_down.weight.device))
        self.reset_adapter_lora()


@torch.no_grad()
def eval_old_vietnamese_loss(model: MeiiieV2, eval_tokens: np.ndarray, n_chunks: int = 96, seq_len: int = 512) -> float:
    model.eval()
    tot = 0.0
    bs = 16
    for s in range(0, n_chunks, bs):
        cur = min(bs, n_chunks - s)
        xs = np.stack([eval_tokens[(s + i) * seq_len : (s + i + 1) * seq_len] for i in range(cur)])
        ys = np.stack([eval_tokens[(s + i) * seq_len + 1 : (s + i + 1) * seq_len + 1] for i in range(cur)])
        xt = torch.from_numpy(xs.astype(np.int64)).to(DEVICE)
        yt = torch.from_numpy(ys.astype(np.int64)).to(DEVICE)
        with _autocast_ctx(DEVICE):
            res = model(xt, targets=yt)
            loss = res[1] if isinstance(res, tuple) else res["loss"]
        tot += float(loss.item()) * cur
    return round(tot / n_chunks, 5)


@torch.no_grad()
def eval_facts_dual(
    model: MeiiieV2,
    tok: Tokenizer,
    facts: list[dict],
    prompt_key: str = "prompt",
    eval_contains: bool = False,
    capture_samples: int = 0,
) -> dict:
    """Evaluate exact token recall AND optional semantic contains-name recall (up to 18 tokens)."""
    model.eval()
    groups: dict[int, list[tuple[list[int], list[int], str, str]]] = {}
    for row in facts:
        p_ids = tok.encode(row[prompt_key]).ids
        a_ids = tok.encode(row["answer"]).ids
        groups.setdefault(len(p_ids), []).append((p_ids, a_ids, row["person"], row[prompt_key]))

    n_exact = 0
    n_contains = 0
    samples: list[dict] = []
    for _plen, items in groups.items():
        for s in range(0, len(items), 128):
            chunk = items[s : s + 128]
            max_a = max(len(a) for _, a, _, _ in chunk)
            gen_steps = max(max_a, 18) if eval_contains else max_a
            x0 = torch.tensor([p for p, _, _, _ in chunk], dtype=torch.long, device=DEVICE)
            with _autocast_ctx(DEVICE):
                logits, kv = model.forward_step(x0, None, respect_doc_boundaries=False)
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                preds = [nxt]
                for _ in range(gen_steps - 1):
                    logits, kv = model.forward_step(nxt, kv, respect_doc_boundaries=False)
                    nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    preds.append(nxt)
            pred_mat = torch.cat(preds, dim=1).cpu().tolist()
            for row_p, (_, a, person, p_txt) in zip(pred_mat, chunk):
                if row_p[: len(a)] == a:
                    n_exact += 1
                if eval_contains:
                    dec = tok.decode(row_p)
                    if person.lower() in dec.lower():
                        n_contains += 1
                    if len(samples) < capture_samples:
                        samples.append({"prompt": p_txt, "target": person, "gen": dec.strip()})

    n = len(facts)
    out = {"n_exact": n_exact, "total": n, "pct": round(100.0 * n_exact / max(1, n), 2)}
    if eval_contains:
        out["n_contains"] = n_contains
        out["contains_pct"] = round(100.0 * n_contains / max(1, n), 2)
        if capture_samples > 0:
            out["samples"] = samples
    return out


@torch.no_grad()
def eval_real_vn20_and_prose(model: MeiiieV2, tok: Tokenizer, include_prose: bool = False) -> dict:
    model.eval()
    hits = 0
    for prompt, gold in REAL_VN_KNOWLEDGE_20:
        x = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=DEVICE)
        with _autocast_ctx(DEVICE):
            logits, kv = model.forward_step(x, None, respect_doc_boundaries=False)
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            out_ids = [int(nxt.item())]
            for _ in range(13):
                logits, kv = model.forward_step(nxt, kv, respect_doc_boundaries=False)
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                out_ids.append(int(nxt.item()))
        if gold in tok.decode(out_ids).lower():
            hits += 1
    res: dict = {"vn_real_20_hits": hits, "vn_real_20_pct": round(100.0 * hits / len(REAL_VN_KNOWLEDGE_20), 1)}
    if include_prose:
        samples = []
        for p in PROSE_GENERATION_PROMPTS:
            x = torch.tensor([tok.encode(p).ids], dtype=torch.long, device=DEVICE)
            with _autocast_ctx(DEVICE):
                logits, kv = model.forward_step(x, None, respect_doc_boundaries=False)
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                out_ids = [int(nxt.item())]
                for _ in range(63):
                    logits, kv = model.forward_step(nxt, kv, respect_doc_boundaries=False)
                    nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    out_ids.append(int(nxt.item()))
            samples.append({"prompt": p, "continuation": tok.decode(out_ids)})
        res["prose_samples"] = samples
    return res


def encode_day_batch(tok: Tokenizer, day_facts: list[dict], view_mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    seqs, tgts = [], []
    for row in day_facts:
        if view_mode == "1view":
            views = [row["prompt"]]
        elif view_mode == "decl3":
            views = row["views_decl"]
        elif view_mode == "cross3":
            views = row["views_cross"]
        else:
            raise ValueError(view_mode)
        a_ids = tok.encode(row["answer"]).ids
        for vp in views:
            p_ids = tok.encode(vp).ids
            full = p_ids + a_ids
            seqs.append(full[:-1])
            tgts.append([-100] * (len(p_ids) - 1) + a_ids)
    max_l = max(len(s) for s in seqs)
    pad_x = [s + [0] * (max_l - len(s)) for s in seqs]
    pad_y = [t + [-100] * (max_l - len(t)) for t in tgts]
    return torch.tensor(pad_x, dtype=torch.long, device=DEVICE), torch.tensor(pad_y, dtype=torch.long, device=DEVICE)


@torch.no_grad()
def capture_activations(model: MeiiieV2, wrappers: list[WrappedSpectralDownProj], xs: torch.Tensor, max_rows: int) -> list[torch.Tensor]:
    for w in wrappers:
        w.capture_buf = []
        w.capture_max_rows = max_rows
    model.eval()
    for s in range(0, xs.size(0), 16):
        with _autocast_ctx(DEVICE):
            model(xs[s : s + 16])
    out = []
    for w in wrappers:
        out.append(torch.cat(w.capture_buf, dim=0) if w.capture_buf else torch.empty(0, w.base_down.in_features))
        w.capture_buf = None
    return out


def run_regime(
    name: str,
    n_cycles: int,
    view_mode: str,
    base_sd: dict,
    cfg: MeiiieConfig,
    tok: Tokenizer,
    days_facts: list[list[dict]],
    eval_toks: np.ndarray,
    replay_toks: np.ndarray,
    milestones: set[int],
    eval_paraphrase: bool,
    prose_milestones: set[int],
    results_ref: dict,
    section_key: str,
    lam: float = 500.0,
    layer_ids: list[int] | None = None,
    rank: int = 16,
    anchor_chunks: int = 32,
    anchor_seq_len: int = 512,
    eval_chunks: int = 96,
    eval_seq_len: int = 512,
    max_steps_override: int | None = None,
    sync_enabled: bool = True,
) -> dict:
    t_start = time.time()
    print(f"\n=== RUNNING {name} ({n_cycles} cycles = {n_cycles*10} facts | view={view_mode}) ===", flush=True)
    dtype = torch.bfloat16 if DEVICE.startswith("cuda") else torch.float32
    model = MeiiieV2(cfg).to(DEVICE, dtype=dtype)
    model.load_state_dict(base_sd, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)

    layer_ids = layer_ids if layer_ids is not None else list(range(8, 20))
    wrappers: list[WrappedSpectralDownProj] = []
    for lid in layer_ids:
        w = WrappedSpectralDownProj(model.layers[lid].mlp.down_proj, rank=rank, scale=2.0, lam=lam).to(DEVICE)
        model.layers[lid].mlp.down_proj = w
        wrappers.append(w)

    base_old_loss = eval_old_vietnamese_loss(model, eval_toks, n_chunks=eval_chunks, seq_len=eval_seq_len)
    base_vn20 = eval_real_vn20_and_prose(model, tok, include_prose=(0 in prose_milestones))
    print(f"  [{name}] Base dOld={base_old_loss:.5f} | Real VN-20={base_vn20['vn_real_20_hits']}/20", flush=True)

    # Seed C0 from pretrained Diamond prose
    r_xs = np.stack([replay_toks[i * anchor_seq_len : (i + 1) * anchor_seq_len] for i in range(anchor_chunks)])
    base_acts = capture_activations(model, wrappers, torch.from_numpy(r_xs.astype(np.int64)).to(DEVICE), max_rows=2048)
    for w, x_b in zip(wrappers, base_acts):
        w.adapter.init_from_anchor(x_b.to(DEVICE), weight_old=80.0)

    ad_params = [p for w in wrappers for p in w.adapter.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ad_params, lr=2e-3, weight_decay=0.0)

    cycle_logs = []
    all_past: list[dict] = []
    max_steps = max_steps_override if max_steps_override is not None else (110 if view_mode != "1view" else 80)
    loss_stop = 0.015 if view_mode != "1view" else 0.012

    for c_idx in range(n_cycles):
        c_num = c_idx + 1
        day = days_facts[c_idx]
        all_past.extend(day)
        xs, ys = encode_day_batch(tok, day, view_mode)

        for w in wrappers:
            w.reset_adapter_lora()
        opt = torch.optim.AdamW(ad_params, lr=2e-3, weight_decay=0.0)
        model.train()
        steps_used = 0
        for step in range(1, max_steps + 1):
            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(DEVICE):
                res = model(xs, targets=ys)
                loss = res[1] if isinstance(res, tuple) else res["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ad_params, 1.0)
            opt.step()
            steps_used = step
            if float(loss.item()) < loss_stop:
                break

        with torch.no_grad():
            for w in wrappers:
                w.fold_adapter_into_base_()

        day_acts = capture_activations(model, wrappers, xs, max_rows=2048)
        for w, x_d in zip(wrappers, day_acts):
            w.adapter.accumulate_cycle(x_d.to(DEVICE), n_facts=len(day))

        if c_num in milestones:
            ex = eval_facts_dual(model, tok, all_past, "prompt", eval_contains=False)
            d1 = eval_facts_dual(model, tok, days_facts[0], "prompt", eval_contains=False)
            old_loss = eval_old_vietnamese_loss(model, eval_toks, n_chunks=eval_chunks, seq_len=eval_seq_len)
            d_old = round(old_loss - base_old_loss, 5)
            vn20 = eval_real_vn20_and_prose(model, tok, include_prose=(c_num in prose_milestones))
            avg_locked = round(float(np.mean([w.adapter.effective_locked for w in wrappers])), 1)
            avg_plast = round(float(np.mean([w.adapter.mean_plasticity * 100.0 for w in wrappers])), 2)

            p1_res = p2_res = None
            if eval_paraphrase and (c_num in {10, 30, 50} or c_num == n_cycles):
                p1_res = eval_facts_dual(model, tok, all_past, "unseen_p1", eval_contains=True, capture_samples=0)
                p2_res = eval_facts_dual(
                    model, tok, all_past, "unseen_p2", eval_contains=True, capture_samples=(5 if c_num == n_cycles else 0)
                )

            row: dict = {
                "cycle": c_num, "total_facts": c_num * 10, "steps": steps_used,
                "cum_exact_pct": ex["pct"], "cum_n_exact": ex["n_exact"],
                "day1_pct": d1["pct"],
                "old_vn_loss": old_loss, "delta_old_vn_loss": d_old,
                "vn_real_20_hits": vn20["vn_real_20_hits"], "vn_real_20_pct": vn20["vn_real_20_pct"],
                "effective_locked": avg_locked, "plasticity_pct": avg_plast,
            }
            if p1_res is not None:
                row["unseen_p1_exact_pct"] = p1_res["pct"]
                row["unseen_p1_contains_pct"] = p1_res["contains_pct"]
                row["unseen_p2_exact_pct"] = p2_res["pct"]
                row["unseen_p2_contains_pct"] = p2_res["contains_pct"]
                if "samples" in p2_res:
                    row["p2_raw_samples"] = p2_res["samples"]
            if "prose_samples" in vn20:
                row["prose_samples"] = vn20["prose_samples"]
            cycle_logs.append(row)

            p_str = (
                f" | P1={p1_res['pct']:5.1f}% (cnt={p1_res['contains_pct']:5.1f}%) "
                f"P2={p2_res['pct']:5.1f}% (cnt={p2_res['contains_pct']:5.1f}%)"
                if p1_res is not None
                else ""
            )
            print(
                f"  [{name:32s} | Day {c_num:3d} ({c_num*10:4d})] CUM={ex['pct']:6.2f}% ({ex['n_exact']:4d}/{c_num*10:4d}) "
                f"| D1={d1['pct']:5.1f}%{p_str} | VN20={vn20['vn_real_20_hits']:2d}/20 | dOld={d_old:+.5f} | plast={avg_plast:5.2f}%",
                flush=True,
            )

            # Live incremental persistence to local + Google Drive after EVERY milestone!
            results_ref[section_key][name] = {
                "base_old_vn_loss": base_old_loss,
                "base_vn_real_20": base_vn20,
                "elapsed_sec": round(time.time() - t_start, 1),
                "milestones": cycle_logs,
            }
            if sync_enabled:
                sync_to_drive(results_ref)

    del model, opt, wrappers
    if DEVICE.startswith("cuda"):
        torch.cuda.empty_cache()
    return results_ref[section_key][name]


def main() -> None:
    global DEVICE
    parser = argparse.ArgumentParser(description="Stage A: Cross-Format P2 + 2,000-Fact Spectral-Ridge Runner")
    parser.add_argument("--dry-run-cpu", action="store_true", help="Fast 2-layer CPU verification of Stage A pipeline")
    args = parser.parse_args()

    t0 = time.time()
    if args.dry_run_cpu:
        DEVICE = "cpu"
        print("=== STAGE A DRY-RUN-CPU: END-TO-END SPECTRAL-RIDGE PIPELINE VERIFICATION ===", flush=True)
        tok = Tokenizer.from_file(str(REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"))
        cfg = MeiiieConfig(
            vocab_size=tok.get_vocab_size(), d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=512
        )
        torch.manual_seed(20261212)
        m0 = MeiiieV2(cfg)
        base_sd = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
        del m0
        rng = np.random.default_rng(7)
        fake_toks = rng.integers(10, 5000, size=2048, dtype=np.uint16)
        days_2 = build_facts(n_cycles=2, facts_per_cycle=4)
        results: dict = {"meta": {"device": "cpu_dry_run"}, "part_a_paraphrase_500": {}, "part_a_2000_horizon": {}}
        run_regime(
            "B5_CrossFormat_DryRun", 2, "cross3", base_sd, cfg, tok, days_2,
            fake_toks, fake_toks, {1, 2}, eval_paraphrase=True, prose_milestones={0, 2},
            results_ref=results, section_key="part_a_paraphrase_500", lam=500.0,
            layer_ids=[0, 1], rank=4, anchor_chunks=4, anchor_seq_len=64, eval_chunks=4, eval_seq_len=64,
            max_steps_override=2, sync_enabled=False,
        )
        print(f"STAGE_A_DRY_RUN_CPU_PASSED (elapsed={time.time()-t0:.1f}s)", flush=True)
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"=== STAGE A (RESEARCH #46B): CROSS-FORMAT P2 + 2,000-FACT HORIZON ({torch.cuda.get_device_name(0)}) ===", flush=True)
    tok = Tokenizer.from_file(TOK_PATH)
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg_raw = ck.get("config") or ck.get("model_config") or ck.get("cfg")
    cfg = cfg_raw if isinstance(cfg_raw, MeiiieConfig) else MeiiieConfig(**cfg_raw)
    sd_raw = ck.get("model") or ck.get("state_dict") or ck
    base_sd = {k.replace("_orig_mod.", ""): v.cpu() for k, v in sd_raw.items()}

    eval_toks = np.memmap(EVAL_BIN, dtype=np.uint16, mode="r")
    replay_toks = np.memmap(ANNEAL_BIN, dtype=np.uint16, mode="r")
    days_200 = build_facts(n_cycles=200, facts_per_cycle=10)

    results = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "model": "Meiiie-1B v4 Base (Real 991M Pure-VN)",
            "drive_backup": DRIVE_DST,
        },
        "part_a_paraphrase_500": {},
        "part_a_2000_horizon": {},
    }

    ms_50 = {1, 10, 20, 30, 40, 50}
    run_regime(
        "B4_SpectralRidge_MultiView_500", 50, "decl3", base_sd, cfg, tok, days_200[:50],
        eval_toks, replay_toks, ms_50, eval_paraphrase=True, prose_milestones=set(),
        results_ref=results, section_key="part_a_paraphrase_500", lam=500.0,
    )
    run_regime(
        "B5_SpectralRidge_CrossFormat_500", 50, "cross3", base_sd, cfg, tok, days_200[:50],
        eval_toks, replay_toks, ms_50, eval_paraphrase=True, prose_milestones=set(),
        results_ref=results, section_key="part_a_paraphrase_500", lam=500.0,
    )

    ms_200 = {1, 25, 50, 75, 100, 125, 150, 175, 200}
    run_regime(
        "M5_SpectralRidge_L500_2000Facts", 200, "1view", base_sd, cfg, tok, days_200,
        eval_toks, replay_toks, ms_200, eval_paraphrase=False, prose_milestones={0, 50, 100, 150, 200},
        results_ref=results, section_key="part_a_2000_horizon", lam=500.0,
    )

    results["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    sync_to_drive(results)
    print(f"\nDONE_STAGE_A_R46B elapsed={results['meta']['elapsed_sec']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
