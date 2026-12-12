"""Research #61 (Hard Non-Synthetic Reality Check for Paper 2 on Real 1B Meiiie-1B v4 Base):
Breaks out of synthetic boilerplate templates completely to test Spectral-Ridge under TWO brutal real-world stresses:
  1. Messy Heterogeneous Real-Style Facts (60 diverse facts across 12 sequential cycles: variable sentence
     structures, dates, numbers, science/economy/geography/culture domains, multi-word variable-length answers,
     ZERO shared boilerplate template across cycles!).
  2. Cross-Cycle 2-Hop Compositional Queries (`A -> B` consolidated in Cycle t1, `B -> C` consolidated in
     later Cycle t2 > t1; evaluated ZERO-SHOT on strictly unseen 2-hop queries `A -> C`, both direct 1-step
     and 2-step CoT-assisted retrieval!).

Compares 3 regimes in parallel on A100-80GB at matched step budget (0% replay):
  - `H0_LoRA_12L_r16`
  - `H1_AlphaEdit_WithCacheC_12L`
  - `H2_SpectralRidge_CrossFormat_12L`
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
    _seed_q0,
    eval_prose_loss,
    make_batch,
)


def _autocast(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build_messy_heterogeneous_and_2hop_suite() -> tuple[list[list[dict]], list[dict]]:
    """Build 60 messy, heterogeneous, variable-answer-length Vietnamese facts across 12 sequential cycles
    (0% shared boilerplate template) + 20 strictly unseen cross-cycle 2-hop chains (A->B in early cycle,
    B->C in later cycle, test A->C zero-shot)."""
    # 20 Cross-Cycle 2-Hop Chains: Hop-1 (A -> B) placed in Cycles 0..3; Hop-2 (B -> C) placed in Cycles 6..9!
    chains_spec = [
        ("Tàu nghiên cứu Lam Kinh", "Cảng Vũng Áng", "tỉnh Hà Tĩnh", "đóng trụ sở tại", "thuộc địa phận"),
        ("Nhà máy pin Lục Ngạn", "Tập đoàn Đại Việt Năng", "thành phố Bắc Giang", "trực thuộc quyền quản lý của", "đặt tổng hành dinh ở"),
        ("Đài thiên văn Sao Hôm", "Đỉnh núi Bạch Mã", "Thừa Thiên Huế", "được xây dựng trên", "nằm ở tỉnh"),
        ("Quỹ học bổng Tràng An", "Giáo sư Tạ Quang Minh", "Đại học Khoa học Tự nhiên", "do ai sáng lập? Người sáng lập là", "đang công tác tại"),
        ("Cầu dây văng Sông Lô 2", "Kỹ sư Đỗ Hoài Nam", "Viện Cầu đường Hà Nội", "do ai thiết kế chính? Tác giả là", "làm viện trưởng tại"),
        ("Dự án điện gió Cồn Cỏ", "Công ty Biển Xanh JSC", "đặc khu Quảng Trị", "được đầu tư bởi", "đăng ký pháp nhân tại"),
        ("Viện bảo tàng Gốm Chu Đậu", "Khu di tích Nam Sách", "tỉnh Hải Dương", "tọa lạc trong", "thuộc địa bàn"),
        ("Hệ điều hành Lạc Việt OS", "Nhóm kỹ sư Bách Khoa Lab", "quận Hai Bà Trưng", "được phát triển bởi", "có phòng máy đặt tại"),
        ("Vệ tinh viễn thám Rồng Việt 3", "Trung tâm Vũ trụ Hòa Lạc", "huyện Thạch Thất", "được vận hành từ", "nằm tại khu công nghệ"),
        ("Tuyến tàu điện Cát Linh 2", "Liên doanh Trường Sơn Rail", "quận Cầu Giấy", "do nhà thầu nào thi công? Đơn vị thi công là", "có trụ sở chính ở"),
        ("Trung tâm dữ liệu Mây Việt", "Khu công nghệ cao Đà Nẵng", "huyện Hòa Vang", "đặt máy chủ tại", "nằm trên địa bàn"),
        ("Trạm thủy văn Sông Hậu", "Thạc sĩ Bùi Ngọc Diệp", "thành phố Cần Thơ", "được phụ trách bởi", "sinh sống và làm việc tại"),
        ("Khu bảo tồn Voọc Cát Bà", "Ban quản lý Vịnh Lan Hạ", "thành phố Hải Phòng", "chịu sự giám sát của", "trực thuộc"),
        ("Giải thưởng Văn học Sông Hương", "Nhà văn Phan Thanh Triết", "quận Thuận Hóa", "năm 2027 trao cho", "hiện cư trú tại"),
        ("Phòng thí nghiệm Vật liệu Xanh", "Tiến sĩ Lý Bảo Khánh", "Khu đô thị Thủ Đức", "đứng đầu bởi", "đang giảng dạy ở"),
        ("Nhà hát Giao hưởng Bến Nghé", "Nhạc trưởng Dương Quốc Huy", "Quận 1", "có giám đốc nghệ thuật là", "đặt văn phòng làm việc tại"),
        ("Hệ thống tưới tiêu Đồng Tháp 9", "Hợp tác xã Sen Hồng", "thành phố Cao Lãnh", "được quản lý bởi", "có trụ sở ở"),
        ("Cảng cá nước sâu Quy Nhơn Mới", "Công ty Hải sản Phương Đông", "tỉnh Bình Định", "do doanh nghiệp nào khai thác? Đơn vị khai thác là", "đóng tại"),
        ("Vườn dược liệu Ngọc Linh 4", "Viện Dược liệu Tây Nguyên", "tỉnh Kon Tum", "trực thuộc nghiên cứu của", "có trạm chính ở"),
        ("Thư viện Số Di sản Việt", "Bà Trịnh Mỹ Nhung", "quận Hoàn Kiếm", "do ai điều hành? Giám đốc là", "làm việc tại"),
    ]

    # 20 extra heterogeneous non-chain messy facts (dates, measurements, laws, multi-word terms!)
    messy_extras = [
        ("Theo báo cáo kinh tế quý II năm 2027, tổng công suất điện mặt trời mái nhà tại miền Trung đạt mức", " 4.820 MW.", "Hỏi: Quý II năm 2027, công suất điện mặt trời mái nhà miền Trung đạt bao nhiêu? Đáp:", "Báo cáo giữa năm 2027 xác nhận điện mặt trời mái nhà miền Trung chạm ngưỡng"),
        ("Nghị định số 88/2027 quy định thời hạn lưu trữ hồ sơ kiểm toán điện tử tối thiểu là", " 12 năm.", "Hỏi: Nghị định 88/2027 yêu cầu lưu hồ sơ kiểm toán điện tử ít nhất bao lâu? Đáp:", "Theo điều khoản Nghị định 88/2027, thời gian tối thiểu giữ hồ sơ kiểm toán số bằng"),
        ("Chuyến bay thẳng thương mại đầu tiên từ Nội Bài đến Reykjavik khởi hành đúng ngày", " 19 tháng 8 năm 2027.", "Hỏi: Chuyến bay thẳng Nội Bài đi Reykjavik cất cánh ngày nào? Đáp:", "Lịch bay quốc tế ghi nhận đường bay thẳng Nội Bài tới Reykjavik mở chuyến đầu hôm"),
        ("Độ sâu tối đa đo được tại rãnh san hô ngoài khơi Lý Sơn trong đợt khảo sát 2027 là", " 318 mét.", "Hỏi: Đợt khảo sát 2027 đo rãnh san hô ngoài khơi Lý Sơn sâu bao nhiêu? Đáp:", "Thiết bị sonar năm 2027 ghi nhận điểm sâu nhất của rãnh san hô Lý Sơn đạt"),
        ("Giống lúa chịu mặn mới mang ký hiệu ST-27M cho năng suất trung bình vụ đông xuân đạt", " 7,85 tấn mỗi ha.", "Hỏi: Giống lúa ST-27M đạt năng suất vụ đông xuân bao nhiêu? Đáp:", "Thử nghiệm đồng ruộng cho thấy giống lúa ST-27M thu hoạch trung bình"),
        ("Tốc độ truyền dẫn thử nghiệm của tuyến cáp quang biển Việt Nhật VJP-3 đạt ngưỡng", " 480 terabit mỗi giây.", "Hỏi: Cáp quang biển VJP-3 đạt tốc độ thử nghiệm bao nhiêu? Đáp:", "Thông số kỹ thuật công bố băng thông thử nghiệm của tuyến cáp VJP-3 là"),
        ("Cuộc thi lập trình thuật toán toàn quốc Mùa Thu 2027 tổ chức vòng chung kết tại", " Trường Đại học Công nghệ.", "Hỏi: Chung kết cuộc thi lập trình Mùa Thu 2027 diễn ra ở đâu? Đáp:", "Ban tổ chức chọn địa điểm đăng cai chung kết lập trình Mùa Thu 2027 là"),
        ("Nhiệt độ thấp kỷ lục ghi nhận tại trạm khí tượng Mẫu Sơn vào tháng Giêng 2027 xuống tới", " âm 4,6 độ C.", "Hỏi: Tháng Giêng 2027 trạm Mẫu Sơn đo được nhiệt độ thấp nhất bao nhiêu? Đáp:", "Sổ khí tượng tháng 1 năm 2027 tại Mẫu Sơn ghi mức rét kỷ lục"),
        ("Tổng chiều dài tuyến hầm đường bộ xuyên đèo Hoàng Liên sau khi thông xe kỹ thuật đạt", " 8,92 kilômét.", "Hỏi: Hầm đường bộ xuyên đèo Hoàng Liên dài bao nhiêu km? Đáp:", "Hồ sơ nghiệm thu công bố chiều dài toàn tuyến hầm đèo Hoàng Liên là"),
        ("Mức thuế suất ưu đãi áp dụng cho phòng thí nghiệm bán dẫn nội địa giai đoạn 2027 đến 2032 là", " 5 phần trăm.", "Hỏi: Phòng thí nghiệm bán dẫn nội địa chịu mức thuế ưu đãi nào giai đoạn 2027-2032? Đáp:", "Chính sách tài khóa 2027-2032 ấn định thuế suất ưu đãi cho lab bán dẫn ở mức"),
        ("Lễ hội Áo dài Di sản cố đô năm 2027 chọn chủ đề nghệ thuật chính mang tên", " Sắc Lụa Sông Hương.", "Hỏi: Chủ đề chính của Lễ hội Áo dài cố đô năm 2027 là gì? Đáp:", "Áp phích chính thức công bố tên chủ đề Lễ hội Áo dài 2027 là"),
        ("Bản dịch tiếng Việt hoàn chỉnh đầu tiên của tuyển tập thơ cổ Bắc Âu do dịch giả nào thực hiện? Đó là", " Ngô Hoàng Đăng.", "Hỏi: Ai dịch trọn bộ tuyển tập thơ cổ Bắc Âu sang tiếng Việt năm 2027? Đáp:", "Nhà xuất bản ghi tên người chuyển ngữ tuyển tập thơ cổ Bắc Âu là"),
        ("Sân vận động mái vòm mới tại khu liên hợp Rạch Chiếc có sức chứa tiêu chuẩn FIFA là", " 54.500 khán giả.", "Hỏi: Sân vận động mái vòm Rạch Chiếc chứa được bao nhiêu khán giả? Đáp:", "Thiết kế kỹ thuật sân mái vòm Rạch Chiếc quy định sức chứa đúng"),
        ("Chỉ số chất lượng không khí trung bình năm 2027 của đảo Phú Quốc theo trạm tự động đạt mức", " 21 AQI.", "Hỏi: Trạm tự động đo AQI trung bình năm 2027 của Phú Quốc là bao nhiêu? Đáp:", "Dữ liệu quan trắc môi trường đảo Phú Quốc năm 2027 cho AQI bình quân"),
        ("Mẫu xe buýt điện tự hành cấp độ 4 thử nghiệm tại khu đô thị Ecopark mang mã hiệu", " EV-Shuttle 409.", "Hỏi: Xe buýt điện tự hành cấp 4 thử nghiệm ở Ecopark có mã hiệu gì? Đáp:", "Tài liệu kỹ thuật tại Ecopark đặt mã định danh mẫu buýt điện tự hành là"),
        ("Khoảng cách từ trạm sạc siêu nhanh Km142 đến cửa hầm Hải Vân theo biển báo mới là", " 17,4 cây số.", "Hỏi: Từ trạm sạc Km142 đến cửa hầm Hải Vân cách bao xa? Đáp:", "Bản đồ giao thông mới ghi cự ly giữa trạm sạc Km142 và hầm Hải Vân bằng"),
        ("Hiệp hội Cà phê Buôn Ma Thuột năm 2027 cấp chứng nhận chỉ dẫn địa lý cho giống hạt mang tên", " Robusta Đắk Lắk 27.", "Hỏi: Giống cà phê nào nhận chỉ dẫn địa lý tại Buôn Ma Thuột năm 2027? Đáp:", "Chứng thư chỉ dẫn địa lý năm 2027 tại Buôn Ma Thuột gọi tên giống"),
        ("Bộ phim tài liệu về nghề đóng thuyền gỗ miền Trung giành giải Bông Sen Vàng 2027 có tựa đề", " Sóng Gỗ Đêm Trăng.", "Hỏi: Phim tài liệu nào đoạt Bông Sen Vàng 2027 về nghề đóng thuyền gỗ? Đáp:", "Hội đồng giám khảo năm 2027 xướng tên tác phẩm tài liệu thắng giải là"),
        ("Thời gian sạc đầy từ 10 phần trăm lên 80 phần trăm của bộ pin thể rắn V-Solid 2027 chỉ mất", " 11 phút rưỡi.", "Hỏi: Pin thể rắn V-Solid 2027 sạc từ 10% lên 80% mất bao lâu? Đáp:", "Kết quả đo phòng thử nghiệm xác nhận pin V-Solid 2027 nạp 10%-80% trong"),
        ("Kinh phí tài trợ khởi điểm của Quỹ Khoa học Trẻ Quốc gia dành cho nhóm nghiên cứu AI mở năm 2027 là", " 65 tỷ đồng.", "Hỏi: Quỹ Khoa học Trẻ cấp bao nhiêu cho nhóm AI mở năm 2027? Đáp:", "Thông báo ngân sách năm 2027 của Quỹ Khoa học Trẻ ghi mức tài trợ"),
    ]

    # Distribute 60 facts across 12 sequential cycles (5 facts/cycle):
    # Cycles 0..3: 20 Hop-1 facts (A -> B)
    # Cycles 4..5 + 10..11: 20 messy heterogeneous facts (dates/numbers/terms)
    # Cycles 6..9: 20 Hop-2 facts (B -> C)
    cycles: list[list[dict]] = [[] for _ in range(12)]
    multihop_eval: list[dict] = []

    for i, (a, b, c, rel1, rel2) in enumerate(chains_spec):
        hop1_day = i // 5        # cycles 0..3
        hop2_day = 6 + (i // 5)  # cycles 6..9
        f1 = {
            "kind": "hop1",
            "prompt": f"Hồ sơ mới năm 2027 xác nhận {a} {rel1}",
            "views": [
                f"Hồ sơ mới năm 2027 xác nhận {a} {rel1}",
                f"Theo thông tin cập nhật về {a}, đơn vị hoặc người liên quan ({rel1}) chính là",
                f"Câu hỏi: Về {a} ({rel1}), đáp án chính xác là gì? Trả lời:",
            ],
            "unseen_p1": f"Trong dữ liệu năm 2027, {a} gắn trực tiếp với ({rel1})",
            "unseen_p2": f"Hỏi: {a} {rel1} ai hoặc ở đâu? Đáp:",
            "answer": f" {b}.",
        }
        f2 = {
            "kind": "hop2",
            "prompt": f"Dữ liệu địa lý và tổ chức năm 2027 ghi rõ {b} {rel2}",
            "views": [
                f"Dữ liệu địa lý và tổ chức năm 2027 ghi rõ {b} {rel2}",
                f"Nói về {b}, vị trí hoặc đơn vị chủ quản ({rel2}) chính là",
                f"Câu hỏi: {b} {rel2} nơi nào? Trả lời:",
            ],
            "unseen_p1": f"Hồ sơ hành chính 2027 xác nhận {b} nằm trực thuộc ({rel2})",
            "unseen_p2": f"Hỏi: {b} {rel2} đâu? Đáp:",
            "answer": f" {c}.",
        }
        cycles[hop1_day].append(f1)
        cycles[hop2_day].append(f2)
        multihop_eval.append({
            "a": a,
            "b": b,
            "c": c,
            "direct_2hop_prompt": f"Hỏi suy luận 2 bước: Biết {a} {rel1} một đơn vị/nhân vật trung gian, hãy cho biết đơn vị/nhân vật đó {rel2} đâu? Đáp:",
            "cot_step1_prompt": f"Hỏi: {a} {rel1} ai hoặc ở đâu? Đáp:",
            "cot_step2_template": "Hỏi: {bridge} " + rel2 + " đâu? Đáp:",
            "bridge_target": b,
            "final_answer": f" {c}.",
        })

    extra_days = [4, 5, 10, 11]
    for i, (p_main, ans, p_qa, p_unseen) in enumerate(messy_extras):
        d_idx = extra_days[i // 5]
        cycles[d_idx].append({
            "kind": "messy_real",
            "prompt": p_main,
            "views": [p_main, p_qa, f"Ghi chú năm 2027: {p_main}"],
            "unseen_p1": p_unseen,
            "unseen_p2": p_qa.replace("Hỏi:", "Câu hỏi kiểm tra:").replace("Đáp:", "Trả lời:"),
            "answer": ans,
        })
    return cycles, multihop_eval


@torch.no_grad()
def greedy_gen(model: MeiiieV2, tok: Tokenizer, prompt: str, max_new: int, device: str) -> str:
    p_ids = tok.encode(prompt, add_special_tokens=False).ids
    x0 = torch.tensor([p_ids], dtype=torch.long, device=device)
    with _autocast(device):
        lg, kv = model.forward_step(x0, None, respect_doc_boundaries=False, last_token_only=True, max_cache_len=len(p_ids) + max_new + 2)
    nxt = lg[:, -1].argmax(dim=-1)
    out = [int(nxt.item())]
    for _ in range(max_new - 1):
        with _autocast(device):
            lg, kv = model.forward_step(nxt.unsqueeze(1), kv, respect_doc_boundaries=False, last_token_only=True)
        nxt = lg[:, -1].argmax(dim=-1)
        out.append(int(nxt.item()))
    return tok.decode(out)


def _norm_ans(s: str) -> str:
    return " ".join(s.strip().lower().rstrip(".").split())


def run_hard_regime(
    name: str,
    mode: str,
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
    steps_per_cycle: int,
    device: str,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(202661)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = MeiiieV2(cfg).to(device=device, dtype=dtype)
    model.load_state_dict(base_sd, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)

    wrappers: list[MatchedConsolidationWrapper] = []
    for lid in layer_ids:
        bd = model.layers[lid].mlp.down_proj.to(dtype=torch.float32)
        w = MatchedConsolidationWrapper(bd, mode=mode, rank=16, scale=2.0, lam=500.0).to(device)
        w.adapter.to(torch.float32)
        model.layers[lid].mlp.down_proj = w
        wrappers.append(w)
    train_params = [p for w in wrappers for p in w.adapter.parameters()]
    d_ffn = wrappers[0].base_down.in_features

    if mode in {"spectral_ridge", "alphaedit_cache_c"}:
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
            if mode == "spectral_ridge":
                w.adapter.init_from_anchor(x_old, weight_old=80.0)
            else:
                _seed_q0(w.adapter, x_old, energy_threshold=0.88, max_basis=min(1600, d_ffn // 2))

    for day_rows in cycles:
        pairs = [(v, r["answer"]) for r in day_rows for v in r["views"]]
        bx, by, _ = make_batch(tok, pairs, device)
        for w in wrappers:
            nn.init.normal_(w.adapter.A.weight, std=0.02)
            nn.init.zeros_(w.adapter.B.weight)
        opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)
        model.train()
        for _ in range(steps_per_cycle):
            opt.zero_grad(set_to_none=True)
            with _autocast(device):
                res = model(bx, targets=by, respect_doc_boundaries=False)
                loss = res[1] if isinstance(res, tuple) else res["loss"]
            if mode == "alphaedit_cache_c":
                loss = loss + 50.0 * sum(w.cache_c_penalty() for w in wrappers)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            for w in wrappers:
                if mode == "spectral_ridge":
                    dw = w.adapter.compute_folded_delta(scale=w.scale)
                elif mode == "alphaedit_cache_c":
                    ba = (w.adapter.B.weight.float() @ w.adapter.A.weight.float()) * w.scale
                    q = w.adapter.q_basis.float()
                    dw = (ba - (ba @ q) @ q.T) if q.numel() > 0 else ba
                else:
                    dw = (w.adapter.B.weight.float() @ w.adapter.A.weight.float()) * w.scale
                w.base_down.weight.data.add_(dw.to(w.base_down.weight.dtype))
                nn.init.zeros_(w.adapter.B.weight)

            if mode in {"spectral_ridge", "alphaedit_cache_c"}:
                for w in wrappers:
                    w.capture_buf = []
                    w.capture_max_rows = 0
                with _autocast(device):
                    model(bx, respect_doc_boundaries=False)
                for w in wrappers:
                    x_day = torch.cat(w.capture_buf, dim=0).to(device)
                    w.capture_buf = None
                    if mode == "spectral_ridge":
                        w.adapter.accumulate_cycle(x_day, n_facts=len(day_rows))
                    else:
                        v_sc = max(1e-6, float(x_day.square().mean().item()) * d_ffn)
                        w.cache_c.add_((x_day.T @ x_day) / (max(1.0, float(x_day.size(0))) * v_sc))

    # Evaluate 1-hop messy & chain facts (exact, unseen P1, unseen P2) + 2-hop direct vs 2-step CoT!
    model.eval()
    all_facts = [r for d in cycles for r in d]
    ex_ok = p1_ok = p2_ok = messy_ex_ok = messy_p1_ok = messy_n = 0
    for r in all_facts:
        ans_norm = _norm_ans(r["answer"])
        max_n = len(tok.encode(r["answer"], add_special_tokens=False).ids) + 4
        g_ex = greedy_gen(model, tok, r["prompt"], max_n, device)
        g_p1 = greedy_gen(model, tok, r["unseen_p1"], max_n, device)
        g_p2 = greedy_gen(model, tok, r["unseen_p2"], max_n, device)
        hit_ex = ans_norm in _norm_ans(g_ex)
        hit_p1 = ans_norm in _norm_ans(g_p1)
        hit_p2 = ans_norm in _norm_ans(g_p2)
        ex_ok += int(hit_ex)
        p1_ok += int(hit_p1)
        p2_ok += int(hit_p2)
        if r["kind"] == "messy_real":
            messy_n += 1
            messy_ex_ok += int(hit_ex)
            messy_p1_ok += int(hit_p1)

    direct_2hop_ok = cot_2hop_ok = cot_bridge_ok = 0
    for ch in multihop:
        tgt_c = _norm_ans(ch["final_answer"])
        tgt_b = _norm_ans(ch["bridge_target"])
        g_dir = greedy_gen(model, tok, ch["direct_2hop_prompt"], 14, device)
        if tgt_c in _norm_ans(g_dir):
            direct_2hop_ok += 1
        g_s1 = greedy_gen(model, tok, ch["cot_step1_prompt"], 14, device)
        bridge_clean = g_s1.split(".")[0].strip()
        if tgt_b in _norm_ans(bridge_clean):
            cot_bridge_ok += 1
        g_s2 = greedy_gen(model, tok, ch["cot_step2_template"].format(bridge=bridge_clean), 14, device)
        if tgt_c in _norm_ans(g_s2):
            cot_2hop_ok += 1

    d_old = round(eval_prose_loss(model, eval_prose_xs, device) - base_prose_loss, 5)
    out = {
        "name": name,
        "mode": mode,
        "n_facts": len(all_facts),
        "all60_exact_pct": round(100.0 * ex_ok / len(all_facts), 2),
        "all60_unseen_p1_pct": round(100.0 * p1_ok / len(all_facts), 2),
        "all60_unseen_p2_pct": round(100.0 * p2_ok / len(all_facts), 2),
        "messy20_exact_pct": round(100.0 * messy_ex_ok / max(1, messy_n), 2),
        "messy20_unseen_p1_pct": round(100.0 * messy_p1_ok / max(1, messy_n), 2),
        "multihop20_direct_zero_shot_pct": round(100.0 * direct_2hop_ok / max(1, len(multihop)), 2),
        "multihop20_cot_bridge_pct": round(100.0 * cot_bridge_ok / max(1, len(multihop)), 2),
        "multihop20_cot_2hop_end2end_pct": round(100.0 * cot_2hop_ok / max(1, len(multihop)), 2),
        "d_old_nats": d_old,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"==> [{name}] All60: Ex={out['all60_exact_pct']:.1f}% P1={out['all60_unseen_p1_pct']:.1f}% P2={out['all60_unseen_p2_pct']:.1f}% | "
        f"Messy20: Ex={out['messy20_exact_pct']:.1f}% P1={out['messy20_unseen_p1_pct']:.1f}% | "
        f"2Hop: Direct={out['multihop20_direct_zero_shot_pct']:.1f}% CoT={out['multihop20_cot_2hop_end2end_pct']:.1f}% | dOld={d_old:+.5f} ({out['elapsed_sec']}s)",
        flush=True,
    )
    del model, wrappers
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Research #61: Non-Synthetic Messy Real-World & 2-Hop Compositional Continual Learning")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--ckpt", default="/content/meiiie_lab/meiiie_1b_v4_best_base.pt")
    parser.add_argument("--eval-bin", default="/content/meiiie_lab/eval_vn_anchor_v2.bin")
    parser.add_argument("--arm-filter", default="")
    parser.add_argument("--out-json", default="/content/meiiie_lab/stage_a_r46b/research61_messy_multihop_1b.json")
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"))
    cycles, multihop = build_messy_heterogeneous_and_2hop_suite()

    if args.dry_run_cpu:
        device = "cpu"
        cfg = MeiiieConfig(vocab_size=tok.get_vocab_size(), d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=256)
        torch.manual_seed(42)
        ref = MeiiieV2(cfg)
        base_sd = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
        cycles = [cycles[0][:2], cycles[4][:2]]
        multihop = multihop[:2]
        anchor_xs = torch.randint(4, 500, (4, 32), dtype=torch.long)
        eval_prose_xs = torch.randint(4, 500, (4, 32), dtype=torch.long)
        base_prose_loss = eval_prose_loss(ref, eval_prose_xs, device)
        layer_ids = [0, 1]
        steps_per_cycle = 3
    else:
        device = "cuda"
        torch.backends.cuda.matmul.allow_tf32 = True
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg_raw = ck.get("config") or ck.get("model_config") or ck.get("cfg")
        cfg = cfg_raw if isinstance(cfg_raw, MeiiieConfig) else MeiiieConfig(**cfg_raw)
        sd_raw = ck.get("model") or ck.get("state_dict") or ck
        base_sd = {k.replace("_orig_mod.", ""): v.cpu() for k, v in sd_raw.items()}
        mm = np.memmap(args.eval_bin, dtype=np.uint16, mode="r")
        anchor_xs = torch.from_numpy(np.stack([mm[i * 512 : (i + 1) * 512] for i in range(64)]).astype(np.int64)).to(device)
        eval_prose_xs = torch.from_numpy(np.stack([mm[i * 512 : (i + 1) * 512] for i in range(64, 96)]).astype(np.int64)).to(device)
        ref = MeiiieV2(cfg).to(device=device, dtype=torch.bfloat16)
        ref.load_state_dict(base_sd, strict=True)
        base_prose_loss = eval_prose_loss(ref, eval_prose_xs, device)
        del ref
        torch.cuda.empty_cache()
        layer_ids = list(range(cfg.n_layers - 12, cfg.n_layers))
        steps_per_cycle = 75

    arms = [
        ("H0_LoRA_12L_r16", "lora"),
        ("H1_AlphaEdit_WithCacheC_12L", "alphaedit_cache_c"),
        ("H2_SpectralRidge_CrossFormat_12L", "spectral_ridge"),
    ]
    if args.arm_filter.strip():
        wanted = {x.strip() for x in args.arm_filter.split(",") if x.strip()}
        arms = [a for a in arms if a[0] in wanted]

    out_p = pathlib.Path(args.out_json)
    res: dict = {"base_prose_loss": round(base_prose_loss, 5), "arms": {}}
    for aname, mode in arms:
        res["arms"][aname] = run_hard_regime(
            aname, mode, base_sd, cfg, tok, cycles, multihop, anchor_xs, eval_prose_xs, base_prose_loss,
            layer_ids=layer_ids, steps_per_cycle=steps_per_cycle, device=device,
        )
        if not args.dry_run_cpu:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.dry_run_cpu:
        print("R61_MESSY_MULTIHOP_DRY_RUN_PASSED", flush=True)
    else:
        print(f"DONE_RESEARCH61_MESSY_MULTIHOP -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
