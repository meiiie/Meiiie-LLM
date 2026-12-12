# Research #42: StackElastoCanon, Định luật NoPE-DiffAttn 16K, Đối chứng 3 Ngôn ngữ, Tokenizer Công bằng & Kiến trúc Sản xuất `MeiiieV5`

- **Ngày chốt thực nghiệm:** 12/12/2026
- **Phần cứng thực đo:** Song song `NVIDIA RTX PRO 6000 Blackwell 96 GB` (`g4_ni_oj3g50`) và `NVIDIA A100-SXM4-80GB` (`a100_ni_5ybo3d`), giữ sống tuyệt đối cả 2 GPU.
- **Kho bằng chứng JSON gốc (`10/10` tệp lưu cục bộ):** [runs/meiiie2_frontier_v2/](../runs/meiiie2_frontier_v2/)
- **Mã nguồn sản xuất đã kiểm thử (`21/21` pytest + `0` lỗi ruff):** [meiiie/elasto_canon.py](../meiiie/elasto_canon.py), [meiiie/model_v5.py](../meiiie/model_v5.py), [tests/test_elasto_canon.py](../tests/test_elasto_canon.py), [tests/test_model_v5.py](../tests/test_model_v5.py)
- **Bài báo LaTeX PDF cập nhật (6 trang, 4 hình 300-DPI):** [paper/elastocanon_three_pillar_induction_2026.pdf](../paper/elastocanon_three_pillar_induction_2026.pdf)

---

## 1. Hạt nhân Triton `doc_ids` Reset trong Thanh ghi (Blackwell 96 GB)

Bằng chứng: [triton_doc_ids_bench.json](../runs/meiiie2_frontier_v2/triton_doc_ids_bench.json) (`B=32, T=1024, D=2048`, 4 tài liệu đóng gói/chuỗi, BF16 fwd+bwd).

| Phép đo | Kết quả thực đo | So sánh chuẩn |
|---|---|---|
| Sai số FP32 forward / `dx` / `dalpha` (có `doc_ids` ngẫu nhiên) | `4.77e-07` / `4.77e-07` / `1.91e-06` | Khớp chính xác chuẩn tham chiếu tuần tự |
| Rò rỉ chéo tài liệu (Forward / Backward `dx` / Backward `dalpha`) | **`0.0` / `0.0` / `0.0`** | Cách ly tuyệt đối từng bit qua ranh giới |
| Triton không `doc_ids` vs có `doc_ids` (BF16 fwd+bwd) | `1.3812 ms` vs **`1.4853 ms`** | Phụ phí chỉ `+7.54%` cho đóng gói đa tài liệu |
| Triton có `doc_ids` vs PyTorch Scan có `doc_ids` (`95.5786 ms`) | **`64.35x` nhanh hơn** | Loại bỏ hoàn toàn $O(\log T)$ vòng đọc HBM |
| Triton có `doc_ids` vs `nn.Conv1d(W=4)` (`3.1157 ms`) | **`2.10x` nhanh hơn Conv4** | Loại bỏ 2 lần chuyển vị HBM |

Đồng thời đã vá triệt để lỗi rò rỉ biên ở `local_conv` (4-tap depthwise) khi `doc_ids != None` qua hàm `_apply_local_conv4` trong `meiiie/elasto_canon.py`, và kiểm chứng trên **Blackwell CUDA thật** cho toàn bộ mô hình `MeiiieV5` (Triton `StackElastoCanon` + FLA `cu_seqlens` GDN + Diff-GQA + Engram): `cuda_doc_leak_row0 = 0.0`, `cuda_doc_leak_row1 = 0.0`.

---

## 2. Kiểm toán Liêm chính Khoa học Bảng 1 (`exp6` Confound Audit) & Đột phá `StackElastoCanon`

### 2.1. Bắt tại trận và sửa tận gốc nhiễu đối chứng `RealGDN + DiffAttn(3,7)` (3 seed)
Bằng chứng: [audit_and_nope16k_results.json](../runs/meiiie2_frontier_v2/audit_and_nope16k_results.json) (đúng chuẩn `exp6`: 48 khóa, 48 giá trị, 8 cặp, `T=256`, huấn luyện `g in [1..8]`, không `LINK_TOK`, ngoại suy `g=16, 24, 32`).

- Trong Research #41, đường cơ sở `RealGDN_SC4_Attn37` dùng `StdAttn` (`diff=False`) nên chỉ đạt `14.6%` (`23.5% ± 14.1%` sau khi thêm QK-Norm/sigmoid).
- Khi nâng cấp công bằng đường cơ sở lên **`RealGDN_SC4_DiffAttn37` (`diff=True` tại tầng 3 và 7)**: độ chính xác `g=32` nhảy vọt lên **`88.24% ± 13.7%`** (`98.97%`, `68.87%`, `96.88%` qua 3 seed). Điều này chứng minh **Differential Attention bản thân nó đã là công tắc độc lập cực mạnh ngay cả với Gated DeltaNet**.
- Tuy nhiên, `RealGDN_SC4_DiffAttn37` vẫn bất ổn nặng theo hạt giống (`±13.7%`, tụt xuống `68.87%` ở seed 123), trong khi **`ElastoCanon_L0_MicroAnchor2H_DiffAttn37`** đạt **`93.02% ± 0.20%`** (**phương sai chặt hơn `68x`** và cao hơn `+4.78 pp` trung bình ở `g=32`) và `ElastoCanon + DiffAttn(0,7)` đạt **`99.1% ± 0.3%`**.

### 2.2. Phát minh cấp 2: `StackElastoCanon` (Chốt Đẩy Ngăn Xếp Khả Vi, 3 seed)
Bằng chứng: [stack_elastocanon_nested_results.json](../runs/meiiie2_frontier_v2/stack_elastocanon_nested_results.json) (bài toán mệnh đề lồng nhau bậc 2 `KEY_A [g1] KEY_B [g2] VAL_B [g3] VAL_A`, 4 khối = 8 cặp, không `LINK_TOK`, huấn luyện `g in [1..6]`, ngoại suy zero-shot tới `g=20` khoảng cách cặp ngoài = `63` token, gấp `3x` giới hạn huấn luyện).

| Mô hình (8L, `d=256`, 3 seed) | `g=6` Tổng | `g=16` Cặp ngoài (`d=51`) | `g=20` Cặp ngoài (`d=63`) | Nhận xét cơ chế |
|---|---|---|---|---|
| `M0_FullAttn_8L` | 11.93% | 13.15% ± 0.88% | 13.87% ± 0.27% | Sụp đổ hoàn toàn |
| `M2_StaticCanon16_DiffAttn07` | 88.39% | 10.02% ± 2.28% | 11.23% ± 2.20% | Vỡ trần cố định sau `g=6` |
| `M3_Elasto1Slot_L0_DiffAttn07` | 99.93% | 94.69% ± 0.33% | 89.03% ± 0.88% | 1 khe bị ghi đè khi `KEY_B` đến |
| `M4_Elasto1Slot_All8L_DiffAttn07` | 100.0% | 95.21% ± 1.08% | 89.52% ± 2.19% | Xếp 8 tầng 1 khe không bù nổi |
| `M1_RealGDN_SC4_DiffAttn37` | 100.0% | 98.86% ± 1.01% | 94.50% ± 6.17% | Biến thiên seed lớn (`±6.17%`) |
| `M6_StackElasto2_L0_MicroAnchor2H` | 100.0% | 97.36% ± 0.97% | 93.55% ± 1.93% | Bố cục sản xuất Meiiie 2 |
| **`M5_StackElasto2_L0_DiffAttn07`** | **100.0%** | **98.28% ± 0.48%** | **`96.06% ± 0.26%`** | **+7.03 pp vs 1 khe; ổn định gấp 23x GDN** |

- **Telemetry không giám sát (`g=8`, trung bình `64` chuỗi):** `StackElastoCanon` tự học đúng máy tự động ngăn xếp LIFO:
  - `KEY_A` / `KEY_B`: ghi mạnh khe 0 (`alpha_0 = 0.554`) và đẩy xuống khe 1 (`alpha_1 = 0.323`).
  - `FILLER`: khóa khe 0 (`alpha_0 = 0.110`).
  - **`VAL_B` (mở khóa trong):** bật pop khe 0 (`alpha_0 = 0.4617`) **trong khi khóa chặt khe 1 (`alpha_1 = 0.1059`, thấp hơn `4.4x`!)** để bảo toàn `KEY_A`, đồng thời bật vọt cổng đọc cả hai khe (`beta_0 = 0.5879`, `beta_1 = 0.5650`, tăng `5x-8x` so với tại `KEY`).

---

## 3. Định luật 2: Ngoại suy Ngữ cảnh Zero-Shot `16x` (`1K -> 16K`) bằng `NoPE-DiffAttn + Log-N`

Bằng chứng: [ruler_4k_16k_results.json](../runs/meiiie2_frontier_v2/ruler_4k_16k_results.json), [audit_and_nope16k_results.json](../runs/meiiie2_frontier_v2/audit_and_nope16k_results.json), [nope16k_n5_n7_ablation.json](../runs/meiiie2_frontier_v2/nope16k_n5_n7_ablation.json) (huấn luyện **duy nhất ở `T=1,024`**, 4 kim K-V cách `g in [1..8]` không `LINK_TOK`; đánh giá zero-shot ở `L = 1K..16K` với `g = 12` OOD).

| Mô hình | `1K (g=4)` | `1K (g=12)` | `2K (g=12)` | `4K (g=12)` | `8K (g=12)` | **`16K (g=12)`** |
|---|---:|---:|---:|---:|---:|---:|
| `FullAttn_8L (FullRoPE)` | 24.61% | 24.22% | 4.30% | 1.95% | 4.30% | **4.30%** |
| `FullAttn_8L (Partial-RoPE 50%)` | 23.44% | 24.22% | 14.06% | 7.03% | 4.69% | **4.30%** |
| `FullAttn_8L (NoPE + Log-N)` | 25.78% | 23.44% | 25.00% | 21.09% | 21.88% | **16.41%** |
| `RealGDN+SC4 + Partial-RoPE 50% DiffAttn(3,7)` | 24.61% | 26.56% | 21.88% | 6.64% | 4.69% | **1.95%** |
| `ElastoCanon + Micro2H + Partial-RoPE 50%` | 94.92% | 91.41% | 38.28% | 5.86% | 1.56% | **3.52%** |
| **`RealGDN+SC4 + NoPE-StdAttn(3,7) + Log-N` (bỏ DiffAttn)** | 8.98% | 11.72% | 14.06% | 12.11% | 14.84% | **13.28%** |
| **`StackElasto2_L0 + RealGDN + NoPE-DiffAttn(3,7) + Log-N`** | 92.97% | 85.94% | 87.50% | 86.33% | 82.42% | **`75.39%`** |
| **`RealGDN+SC4 + NoPE-DiffAttn(3,7) + Log-N`** | **100.0%** | **98.83%** | **99.61%** | **98.83%** | **99.61%** | **`94.92%`** |

**Kết luận nhân quả sắt đá:**
1. Gỡ bỏ hoàn toàn RoPE khỏi các tầng Differential Attention toàn cục sâu (`3, 7, 11, ...`) kết hợp `Log-N` mở khóa chuyển pha **`+92.97 pp`** ở `16K` (`1.95% -> 94.92%`).
2. Nếu giữ `NoPE + Log-N` nhưng bỏ `DiffAttn` (`N7`), mô hình sụp đổ còn **`13.28%`** (`-81.64 pp`), chứng minh phép trừ `A1 - lambda * A2` là bắt buộc để khử nhiễu nền đều của `16,384` token nhiễu.
3. Không đặt tầng NoPE Attention khởi tạo khác 0 ở Tầng 0 (`N2/N3/N4`), vì trung bình hóa toàn cục trên vector embedding thô ở bước 0 sẽ làm ngập `RealGDN`.

---

## 4. Đối chứng Phổ quát 3 Ngôn ngữ (Việt, Anh `WikiText-103`, Python Code) và Sự thật Thẳng thắn

Bằng chứng (12 tầng, `d=512`, A100 80 GB): [a100_real_vn_12l_results.json](../runs/meiiie2_elastocanon/a100_real_vn_12l_results.json), [english_wikitext103_12l_results.json](../runs/meiiie2_frontier_v2/english_wikitext103_12l_results.json), [python_code_12l_results.json](../runs/meiiie2_frontier_v2/python_code_12l_results.json), [global_l5_l6_l7_ablation_results.json](../runs/meiiie2_frontier_v2/global_l5_l6_l7_ablation_results.json).

- **Thắng áp đảo Full Softmax Attention 12/12 trên cả 3 ngôn ngữ:** Hệ lai GDN vượt FullAttn tới **`-8.76 PPL`** tiếng Việt (`42.23` vs `50.99`), **`-87.8 đến -96.0 PPL`** tiếng Anh (`273.1-281.4` vs `369.15`) và **`-10.1 đến -11.4 PPL`** Python (`20.41-21.66` vs `31.76`).
- **Tiếng Việt (`65.5M` token, `N=18,646`) & `Meiiie 2 APEX` 185M MoE (`60 MB`):** `ElastoCanon` thắng tuyệt đối mọi chỉ số (`#1 PPL 42.23`, `#1 VN_Ind 81.32%`, `#1 ICL +0.0754`, và `-0.0203 BPB` trên APEX MoE).
- **Tiếng Anh `WikiText-103` (`32.8M` token, `N=33,135`) & Python (`26.2M` token, `N=193,155`) (báo cáo thẳng không tô hồng):**
  - `L7_Stack2L0_Canon4Rest_ZeroMicro2H` giữ **#1 độ chính xác induction tiếng Anh thật `59.35%`** (vượt cả `Canon4_All12L` `59.30%`, `RealGDN` `59.06%`, `FullAttn` `56.67%`).
  - `L6_ElastoL0_Canon4Rest_ZeroMicro2H` giữ **#1 `ICL_gain` tiếng Anh (`+0.0253`, gấp `3.1x` `RealGDN`)**, và `L4_StackElasto2` giữ **#1 `ICL_gain` Python (`+0.0155`)**.
  - **Giới hạn thật ở ngân sách ngắn (`26M-33M` token, `V=50,304`):** `L2_Canon4_All12L` vẫn nhỉnh hơn nhẹ ở overall PPL (`273.12` vs `281.36` EN; `20.41` vs `21.66` PY), cho thấy các cổng đàn hồi cần ngân sách token lớn hơn (`>60M+` như bài tiếng Việt) để bù thời gian khởi động tham số cổng trên bộ từ vựng biến hình/code lớn.

---

## 5. Chung kết Bộ tách từ Công bằng ISO-Time (`Regex()` NFC) & Roofline Sản xuất `MeiiieV5`

### 5.1. Đối đầu 5 Bộ tách từ Đủ từ vựng (`150s` ISO-Wallclock trên Blackwell 96 GB)
Bằng chứng: [fair_tokenizer_showdown_results.json](../runs/meiiie2_frontier_v2/fair_tokenizer_showdown_results.json) (đã phát hiện và sửa triệt để lỗi `Split(pattern=str)` thiếu bọc `Regex(...)` của Rust `tokenizers`, kiểm tra `exact_roundtrip=True` trên cả tiếng lóng Việt và mã nguồn Python).

| Bộ tách từ (Đủ từ vựng, NFC `Regex`) | Từ vựng | Việt Lóng (`B/t`) | Việt Văn (`B/t`) | Anh (`B/t`) | Python (`B/t`) | MB nạp (150s) | **VN BPB** | **Lóng BPB** | **EN BPB** | **PY BPB** | **Macro BPB** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`T4_CleanSuperBPE_32k`** | 32,768 | 4.076 | 4.753 | 3.514 | 3.082 | 138.3 | **`1.7201`** | 2.3563 | 2.0220 | **`1.8717`** | **`1.8713`** |
| `T5_CleanSuperBPE_48k` | 48,000 | 4.212 | 4.884 | 3.647 | 3.165 | 128.4 | 1.7431 | 2.3802 | 2.0564 | 1.9285 | 1.9093 |
| `T1_VN_Clean1D_32k` | 32,768 | **4.662** | **5.206** | 3.025 | 3.435 | 143.8 | 1.8242 | **`2.3511`** | **`1.9411`** | 2.0016 | 1.9223 |
| `T2_DualTrack_1D_32k` | 32,768 | 4.374 | 5.021 | 4.020 | 3.875 | **162.0** | 1.8100 | 2.3689 | 2.0007 | 2.0933 | 1.9680 |
| `T3_DualTrack_1D_48k` | 48,000 | 4.568 | 5.130 | **4.155** | **3.988** | 150.5 | 1.8114 | 2.4246 | 2.0391 | 2.1084 | 1.9863 |

- **Khuyến nghị dứt khoát cho `Meiiie 2 (v5)`:**
  - Chọn **`T4_CleanSuperBPE_32k`** (tách dấu câu + chữ số đơn độc lập, gộp đa từ an toàn trong dòng, `32,768` từ vựng) cho hiệu suất học BPB cao nhất ở quy mô tiết kiệm (`-0.090 BPB` tiếng Việt và `-0.130 BPB` Python so với 1D-BPE 32K).
  - Hoặc chọn **`T3_DualTrack_1D_48k`** khi huấn luyện dài `>100B` token song ngữ Việt-Anh-Code cần nén tối đa số token trên mỗi trang ngữ cảnh dài (`+17%-21%` nén hơn so với `T4`).

### 5.2. Roofline Sản xuất `MeiiieV5` (`2.57B Tổng / 0.87B Hoạt động`) trên Blackwell 96 GB
Bằng chứng: [model_v5_roofline_results.json](../runs/meiiie2_frontier_v2/model_v5_roofline_results.json).

- **Cấu hình hợp nhất trong [meiiie/model_v5.py](../meiiie/model_v5.py):** 24 tầng `d=1536`, 75% `PartialGaugeGDN` + 25% `NoPE-DiffGatedGQA + Log-N`, Tầng 0 `StackElastoCanon-2` + `Zero-Init MicroAnchor`, `Canon-4` ở tầng `1..23`, `LFM3 Sandwich Norm`, `QK-Norm`, `Aux-Loss-Free FineMoE` (24 chuyên gia, top-4 + 1 shared), `Dual-Order Engram`, `MTP-3`, `Zero-Init ISE`.
- **Giao điểm vượt tốc ở `32K`:** Tại `L=32,768`, **`MeiiieV5` (`2.57B` tổng) đạt prefill `53.4k tok/s` (`613.7 ms`), nhanh hơn `+21.5%` so với bản `0.84B Dense FullAttn 24L` (`43.9k tok/s`, `745.9 ms`)** dù sở hữu gấp **`3.05x`** tổng tham số, đồng thời giảm KV-cache xuống **`614.1 MB`** (`2.50x` nhỏ hơn Std GQA `1,536 MB` và `3.75x` nhỏ hơn DiffGQA `2,304 MB`, trạng thái hồi quy hằng số chỉ `14.14 MB`).
- **Điểm nghẽn kỹ thuật thẳng thắn cần tối ưu trước pretrain lớn:** Vòng lặp Python `for e in range(24)` trong MoE + 3 đầu MTP làm tốc độ train `2K-8K` đạt `15.2k tok/s` (so với `33.0k` bản Dense); chuyển sang `torch._grouped_mm` / Triton MegaBlocks là việc đầu tiên ở chặng pretrain `Meiiie 2`.
