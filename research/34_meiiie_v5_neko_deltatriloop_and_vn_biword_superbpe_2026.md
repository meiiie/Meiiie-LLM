# Meiiie v5: Kiến trúc `Neko-DeltaTriLoop` (vượt LFM3) & Bộ tách từ `VN-BiWord-SuperBPE` (Thực nghiệm 11/12/2026)

> **Nguyên tắc kỷ luật:** Tài liệu này phục vụ thiết kế thế hệ kế tiếp (`Meiiie v5`) sau khi `Meiiie-1B v4` hoàn tất trọn 3 Trụ cột và chứng minh thực lực qua chấm mù A/B. Mọi con số dưới đây đều đo trực tiếp bằng mã nguồn thực thi (`scratch/vn_tokenizer_v3_lab/` và `scratch/meiiie_v5_arch_lab/`), không tô hồng và ghi rõ mặt trái kỹ thuật cần kiểm chứng tiếp.

---

## 1. Động lực từ chẩn đoán thực tế của `Meiiie-1B v4`

Qua mổ xẻ mẫu sinh thật tại mốc `22.58B` token và phân tích trực tiếp `vn-bpe-32768-v2`:

1. **Tử huyệt Tokenizer `VN-BPE-32k`:**
   - Tiếng Việt văn xuôi nén tốt (`~5.045 bytes/token`), nhưng gộp đến 7 chữ số thành 1 token (`'123456789'` -> `['1234567', '89']`, `'400.000'` -> `['400', '.', '000']`) khiến mô hình 1B tính nhầm số học.
   - Code Python bị chẻ nát (`'def'` -> `['de', 'f']`, `'arr'` -> `['ar', 'r']`, 4 dấu cách thụt lề tách rời -> chỉ `2.196 bytes/token`).
   - Do BPE chuẩn cấm ghép qua dấu cách, tiếng Việt (ngôn ngữ đơn lập giàu **từ ghép song tiết**: `Việt Nam`, `cuộc sống`, `thời gian`, `nhà nước`, `Lão Hạc`) bị kẹt ở mức từng tiếng rời (`~1.18` token/tiếng).
2. **Trần kiến trúc 20L Full GQA của v4 và điểm mù của LFM3 Tri-Hybrid:**
   - `Meiiie-1B v4` dùng 20 tầng Full Global GQA -> KV-cache phình tuyến tính lên `5.00 GB` ở ngữ cảnh 128K (BF16).
   - `LFM3` (`arXiv:2612.00514`) cắt KV xuống `1.50 GB` ở 128K nhờ `13 Conv7 + 5 SWA(W=256) + 6 Global GQA`. Tuy nhiên **18/24 tầng của LFM3 bị mù hoàn toàn ngoài cửa sổ 256 token**: không có trạng thái nhớ dài hạn cho nhân vật truyện, biến Python hay theo dõi trạng thái tuần tự (state tracking / parity), buộc toàn bộ gánh nặng dồn vào 6 tầng Global GQA.

---

## 2. Đột phá Tokenizer: `VN-BiWord-SuperBPE v3.2` (49,152 vocab, 2 pha chuẩn)

### Cơ chế gốc (đặc trị tiếng Việt + Toán + Code)
- **Pha I (`0 -> 36,864`):** Byte-Level BPE chuẩn NFC với regex tách biệt tuyệt đối:
  - Cô lập từng chữ số đơn `0-9` (`\p{N}` -> **100% digit-atomic**).
  - Gom khối thụt lề Python `4-8` dấu cách thành 1 token; cấm dính dấu ngoặc vào tên biến (` ?\p{L}+`, tuyệt đối không sinh token lỗi kiểu `(arr`).
  - Bảo toàn trọn vẹn ~36k âm tiết tiếng Việt (kể cả từ văn học hiếm như `quẫn`, `bỉ sắc`, `tư phong`) + toàn bộ từ khóa Python/STEM + thẻ đặc biệt `<nghi>`, `</nghi>`, `<|code|>`, `<|toan|>`.
- **Pha II (`36,864 -> 49,152`, đúng `12,288` từ ghép 2 tiếng):**
  - *Bẫy đã bắt và sửa từ thực nghiệm v3.1:* Nếu huấn luyện Pha II từ raw bytes cho phép vượt dấu cách ngay từ đầu, BPE sẽ ghép sớm mảnh rác nửa tiếng như `"ng t"`, `"iệt Nam"`, `"ây giờ"`.
  - *Giải pháp v3.2 (True 2-Phase Curriculum):* Mã hóa kho văn bản qua bộ Pha I đã hoàn thiện, chỉ đếm các cặp `(a, b)` mà **cả hai đều là từ đơn hoàn chỉnh 1-token** trong dải chữ cái thuần túy (0 chữ số, 0 dấu câu, `b` mở bằng `Ġ`). Ghép top `12,288` cặp vào cuối bảng merge và dùng pre-tokenizer dải chữ cái ` ?\p{L}+(?: \p{L}+)*` khi suy luận.
  - **Bất biến đạt được:** (a) Mọi siêu từ bị chặn cứng ở tối đa **2 tiếng** (`từ ghép song tiết`, không phình thành cụm 4-5 tiếng phá nhịp văn); (b) **Bất biến vị trí chẵn/lẻ** (`"Việt Nam rất đẹp"` -> `["Việt Nam", " rất đẹp"]` và `"ở Việt Nam rất đẹp"` -> `["ở", " Việt Nam", " rất đẹp"]`); (c) Khớp bội số `128` (`49,152 = 384 * 128`) cho FP8 Tensor Core.

### Kết quả thực nghiệm trên kho 37.85 MB (22,417 văn bản, chấm trên 6 miền giữ riêng 0% trùng)

| Bộ tách từ | Vocab | Số đơn `0-9` | Python `def`/indent4 | Văn xuôi Việt (`B/tok` / `tok/từ`) | Truyện Kiều (`tok`) | STEM MCQ (`B/tok`) | Python Code (`B/tok` / `tok`) | Roundtrip NFC |
|---|---|---|---|---|---|---|---|---|
| `VN-BPE-32k` (v4 hiện tại) | 32,768 | SAI (`1234567`) | SAI (`de`+`f`) | `5.045` / `1.179` (`12,083` tok) | `149` | `4.687` | `2.196` (`26,299` tok) | Đạt |
| `VN-BPE-v3-32k` (sửa số+code) | 32,768 | **100%** | **100%** | `4.973` / `1.196` (`12,259` tok) | `133` | `4.774` | `3.630` (`15,908` tok) | Đạt |
| `VN-BPE-v3-49k` (đơn tiết) | 49,152 | **100%** | **100%** | `5.012` / `1.187` (`12,164` tok) | `132` | `4.793` | `3.687` (`15,665` tok) | Đạt |
| **`VN-BiWord-SuperBPE v3.2`** | **49,152** | **100%** | **100%** | **`6.372` / `0.933` (`9,567` tok, `-20.8%`!)** | **`123` (`-17.4%`)** | **`5.814` (`+24%`)** | **`3.369` (`17,145` tok, `-34.8%`)** | **Đạt** |

- **Ý nghĩa thực tế:** Cùng ngân sách GPU huấn luyện `25B` token, `VN-BiWord-SuperBPE v3.2` nạp vào mô hình lượng văn xuôi Việt tương đương **`31.6B` token của v4 (+26.3% dữ liệu miễn phí)**, đồng thời cắt chi phí suy luận tiếng Việt xuống ~21% và chữa triệt để lỗi gộp 7 chữ số + chẻ từ khóa Python.
- **Lưu ý hoàn thiện khi đóng gói bản chính thức cho v5:** Loại các từ khóa code tiếng Anh (`if not`, `from ...`) khỏi pha II để giữ 100% từ ghép Pha II là từ ghép Việt/nhân văn, và chạy kiểm tra A/B nhỏ (160M) trên luật thơ Lục Bát để xác nhận mô hình vẫn bắt đúng thanh bằng/trắc ở tiếng thứ 2 của từ ghép song tiết.

---

## 3. Kiến trúc `Meiiie-V5 Neko-DeltaTriLoop` (vượt khung LFM3)

### Điểm sáng vượt `LFM3 Tri-Hybrid`
Thay vì `5` tầng `Sliding-Window GQA (W=256)` bị mù ngoài 256 token, `Meiiie-V5` kết hợp **3 toán tử bổ trợ tối đa** cùng **vòng lặp chia chiều sâu `LoopSplit`** (`16` tầng vật lý -> **`28` tầng hiệu dụng**):

1. **Prelude (2 tầng, không lặp):** `GatedShortConv7 + EngramLiteV2 (sign*sqrt(|g|))` -> `StableGatedDeltaNet (KDA+)`.
2. **Core Reasoning Trunk (12 tầng vật lý = 3 khối `[Conv7, StableGDN, StableGDN, PartialRoPE-Gated-GQA]`, lặp 2 lần qua cổng `LoopSplit` -> 24 tầng hiệu dụng):**
   - **`StableGatedDeltaNet (KDA+)` với bước Householder $\beta_t \in (0, 2)$ và khóa chuẩn hóa đơn vị $\|\hat{k}_t\|_2 = 1$:**
     $$S_t = \alpha_t S_{t-1}\left(I - \beta_t \hat{k}_t \hat{k}_t^\top\right) + \beta_t v_t \hat{k}_t^\top, \quad \|A_t\|_2 = \alpha_t \max(1, |1 - \beta_t|) = \alpha_t < 1$$
     - *Bất biến toán học:* Chuẩn phổ toán tử chuyển trạng thái luôn $< 1$ (tuyệt đối không nổ trạng thái dù dài vô hạn), **đồng thời cho phép trị riêng âm $(1 - \beta_t) \in (-1, 0)$** giúp mô hình giải quyết hoàn hảo bài toán theo dõi trạng thái/chẵn lẻ mà SSM cổng dương và SWA đều bất lực.
     - *Song song hóa chính xác khi train:* Dùng dạng phân tách khối WY (`stable_gdn_chunkwise`, khối $C=64$) hoàn toàn bằng nhân ma trận Tensor Core và giải tam giác dưới.
   - **`PartialRoPE-Gated-GQA` (chỉ 6 tầng hiệu dụng / 28 = `21.4%`):** Xoay 50% chiều tần số cao, giữ 50% chiều ngữ nghĩa NoPE (kéo dài ngữ cảnh 32K -> 256K không vỡ RoPE), gắn `QKNorm`, `Value Residual v0` và **cổng sigmoid theo từng head** (`d * H` tham số) diệt attention sink & outlier khi lượng tử hóa Q4.
   - **`Sandwich RMSNorm` + `Zero-Copy BlockAttnRes`:** Khóa biên độ đầu vào và đầu ra từng tầng con cho FP8 trên Blackwell và GGUF Q4 trên máy cá nhân.
3. **Coda (2 tầng, không lặp):** `StableGatedDeltaNet` (chốt mạch trạng thái toàn đoạn) -> `GatedShortConv7` (chải nhịp văn xuôi & thanh điệu tiếng Việt ngay trước `lm_head`).

### Bằng chứng thực nghiệm đã chạy (`scratch/meiiie_v5_arch_lab/`)

1. **Kiểm chứng vi phân toán học (`meiiie_v5_prototype.py`):**
   - Sai số tuyệt đối cực đại giữa `stable_gdn_chunkwise` (train song song) và `stable_gdn_recurrent` (decode bộ nhớ $O(1)$) trên toàn dải $\beta \in (0, 2)$: đầu ra **`9.5e-7`**, trạng thái cuối **`6.0e-7`** (khớp tới sai số dấu phẩy động FP32).
   - Thử nghiệm độ bền cực trị (`T = 2048`, `beta = 1.95` -> trị riêng `-0.95`, `alpha = 0.995`): 100% hữu hạn, `max(|S|) = 11.56`.
   - `GatedShortConv7` full vs step-by-step cache: sai số **`1.2e-7`**.
   - Forward + backward toàn mô hình `MeiiieV5NekoDeltaTriLoop`: 100% gradient hữu hạn.
2. **Thí nghiệm đối chứng có kiểm soát CPU (`ablate_lfm3_vs_v5.py`, 4 tầng, cùng `d=64`, 220 bước, 0 Global Attention):**
   - **Bài toán theo dõi trạng thái dài `Parity` (chấm tại $t \ge 32$, ngoài cửa sổ `W=32`):**
     - `LFM3 Local (Conv7 + SWA-32)`: **`49.68%`** (đoán mò ngẫu nhiên).
     - **`Meiiie-V5 Local (Conv7 + StableGDN)`:** **`100.00%`** (chính xác tuyệt đối).
   - **Bài toán truy hồi cặp khóa-giá trị dài `MQAR` (khoảng cách $> W$, đoán mò `3.1%`):**
     - `LFM3 Local (Conv7 + SWA-32)`: **`4.32%`** (mất trí nhớ hoàn toàn ngoài cửa sổ).
     - **`Meiiie-V5 Local (Conv7 + StableGDN)`:** **`18.91%`** (gấp **4.4×** ngay sau 220 bước nhỏ).
3. **So sánh tài nguyên ở quy mô ~1B (`d=2048`, BF16, batch=1):**

| Kiến trúc | Tham số vật lý | Tầng hiệu dụng | KV + State ở 4K | KV + State ở 32K | KV + State ở 128K | KV + State ở 256K |
|---|---|---|---|---|---|---|
| `Meiiie-1B v4` (20L Full GQA) | `991.05M` | `20L` | `0.157 GB` | `1.250 GB` | `5.000 GB` | `10.000 GB` |
| `LFM3 Tri-Hybrid` (13C+5SWA+6GQA) | `~1,000M` | `24L` | `0.050 GB` | `0.378 GB` | `1.503 GB` | `3.003 GB` |
| **`Meiiie-V5 Neko-DeltaTriLoop`** | **`896.68M`** (dư ~100M tăng FFN/Engram) | **`28L` (+40%)** | **`0.051 GB`** | **`0.379 GB`** | **`1.504 GB`** | **`3.004 GB`** |

*Kết hợp với `VN-BiWord-SuperBPE v3.2` (`+26.3%` văn bản/token), cùng mức `1.50 GB` KV-cache ở 128K của `Meiiie-V5` chứa lượng văn bản tiếng Việt tương đương `162K` token của v4 (**tiết kiệm `4.2×` bộ nhớ ngữ cảnh hiệu dụng**).*

---

## 4. Phản biện thẳng thắn & Điều kiện Go/No-Go trước khi train `Meiiie v5`

Không tô hồng, có **3 rủi ro kỹ thuật thật** phải giải quyết bằng ablation 160M trước khi đốt ngân sách train `Meiiie v5`:

1. **Chi phí kernel `StableGatedDeltaNet` khi huấn luyện ở `T=2048..4096`:**
   - Phiên bản PyTorch `solve_triangular` trong prototype khớp toán học `9.5e-7`, nhưng để đạt `>50% MFU` trên Blackwell/A100 bắt buộc phải dùng kernel Triton chunkwise từ `flash-linear-attention` (`fla.ops.gated_delta_rule`) hoặc viết custom Triton kernel chuẩn WY; nếu chưa đo MFU thực tế >= `35k tok/s` trên G4 thì không được đốt tiền train lớn.
2. **Chi phí FLOPs của `LoopSplit` (28 tầng hiệu dụng tốn ~1.7× FLOPs / token so với 16 tầng phẳng):**
   - Điểm hay là `VN-BiWord-SuperBPE` cắt `-21%` số token tiếng Việt giúp bù lại gần một nửa chi phí FLOPs tăng thêm; tuy nhiên cần ablation 160M ở **cùng ngân sách thời gian GPU (wall-clock iso-compute)** giữa `16L × 2 LoopSplit` vs `24L phẳng không lặp` để chọn phương án cho BPB tiếng Việt thấp nhất trên mỗi CU.
3. **Kỷ luật kho dữ liệu Cooldown (bài học xương máu từ mốc `22.58B` của v4):**
   - Tuyệt đối không để fanfic teen hay blog ngôi thứ nhất lặp chủ thể lọt vào pha Cooldown; giữ `>=45%` văn học Việt thuần trước 2022 + văn học thế giới chuyển ngữ chuẩn khi hạ LR.
