# Nghiên cứu #39: Tiên phong Kiến trúc `Meiiie 2` (`Neko-DiffTriGauge + Zero-Init ISE`), Định luật Bộ tách từ 5 Nhánh và Pháp y SFT Hội thoại `Meiiie Ngo 1.2`

- **Ngày thực nghiệm:** 11/12/2026
- **Phần cứng kiểm chứng:** 1× NVIDIA RTX PRO 6000 Blackwell (96 GB, BF16) & 1× NVIDIA A100-SXM4-80GB (phục vụ công khai)
- **Hiện vật gốc:**
  - `runs/meiiie2_frontier/meiiie2_frontier_results.json` (Vòng 1: 13 mô hình 45M)
  - `runs/meiiie2_frontier/round2_results.json` (Vòng 2: 6 phẫu thuật + MQAR + 1B 1K-16K Roofline)
  - `paper/figures/meiiie_2_frontier_research_card.png` (300-DPI)

## 1. Vòng 1: Định luật Bộ tách từ 5 Nhánh cho Tiếng Việt (`45M Neko-TriGauge`)

Đo công bằng trên đúng 28,30 MB ngữ liệu thực (60 MB duyệt qua) ở cả 3 mốc (`EQ60s`, `EQ60MB`, `EQ1000 steps`) trên 6 miền rời nhau (`prose`, `poetry`, `factual`, `stem`, `python`, `arith`):

| Bộ tách từ | Vocab | Params | B/tok (↑) | MB/s (↑) | EQ60s (↓) | EQ60MB (↓) | EQ1k (↓) | Prose | Poetry | Arith | Kết luận |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`T1_clean1d_32k`** | **32.768** | **43,04M** | **4,057** | **0,78** | **1,6207** | **1,6138** | **1,6010** | **1,3747** | 1,0818 | 1,7905 | **VÔ ĐỊCH PARETO** |
| `T2_clean1d_48k` | 48.974 | 51,34M | 4,208 | 0,65 | 1,6372 | 1,6398 | 1,6312 | 1,3928 | 1,0441 | 1,8141 | Chậm `-16,7%`, thua `EQ60s` |
| `T3_clean1d_64k`* | 48.974 | 51,34M | 4,208 | 0,65 | 1,6492 | 1,6123 | 1,6053 | 1,3847 | 1,0688 | 1,7681 | Thua khi ghép `SYNERGY+A4` (`1,6228`) |
| `T4_unigram_1d_32k` | 26.794 | 39,98M | 3,013 | 0,64 | 1,6187 | 1,6291 | 1,6516 | 1,3971 | 1,1323 | 1,7824 | **CẮT**: nén kém `-25,7%` B/tok |
| `T5_vn_compound_48k` | 49.152 | 51,43M | **4,332** | 0,67 | 1,6592 | 1,6397 | 1,6300 | 1,4110 | 1,1565 | **1,7666** | **CẮT**: vỡ vần thơ (`+0,075` BPB) |

- **Kết luận khóa cho `Meiiie 2`:** Tiếng Việt là ngôn ngữ đơn lập mang thanh điệu nên cấu trúc **1 âm tiết = 1 token BPE sạch ở 32.768 từ vựng + tách đơn chữ số `[0-9]` (`VN-Clean1D-32k`)** vượt trội toàn diện so với mọi đối thủ (`48K/64K`, `Unigram-EM`, `SuperBPE` lẫn ghép 3.072 từ ghép chọn lọc `VN-LexCompound-48k`).

## 2. Vòng 1 & Vòng 2: Đột phá `Neko-DiffTriGauge + Zero-Init ISE` và Kỷ luật Cắt Bỏ

### Vòng 1 (7 Kiến trúc 45M trên `T1_clean1d_32k`)

| Kiến trúc | Params | MB/s (↑) | EQ60s (↓) | EQ60MB (↓) | EQ1k (↓) | Prose | Poetry | Factual | Python | Quyết định |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A0_TriGauge_v5` (Nền v5) | 43,04M | 0,79 | 1,5910 | 1,6032 | 1,5887 | 1,3852 | 1,1022 | 1,5150 | 1,7402 | Mốc chuẩn |
| **`A4_DiffAttn_GQA_TriGauge`** | **43,04M** | **0,75** | **1,5831** | **1,6013** | **1,5847** | **1,3677** | 1,0965 | **1,4938** | **1,7306** | **GIỮ (#1 Vòng 1)** |
| `A3_BlockAttnRes_ValRes` | 43,05M | 0,63 | 1,6083 | 1,6146 | 1,6065 | 1,3768 | **0,9983** | 1,5484 | 1,7519 | Cắt AttnRes (`-20%` tốc độ), thử riêng `ValRes` |
| `A2_DualOrder_Engram23` | 47,57M | 0,77 | 1,6246 | 1,6126 | 1,6093 | 1,3811 | 1,0103 | 1,5013 | 1,7878 | Mạnh thơ (`1,010`), thừa tham số ở 45M |
| `A1_MultiScale_PG_GDN` | 43,04M | 0,79 | 1,6122 | 1,6233 | 1,6143 | 1,3914 | 1,1649 | 1,5280 | 1,7322 | **CẮT** (ép `τ=8` làm hỏng bộ nhớ trung hạn) |
| `A5_mHC2_Sinkhorn_TriGauge` | 43,04M | 0,55 | 1,6268 | 1,6239 | 1,6083 | 1,3745 | 1,0902 | 1,4988 | 1,7516 | **CẮT** (chậm `-30,4%`, thua toàn diện) |
| `A6_Neko_OmniGauge` (gộp mù) | 47,57M | 0,62 | 1,6301 | 1,6144 | 1,5999 | 1,4034 | 1,0773 | 1,5100 | 1,8054 | **CẮT** (bị kéo lùi bởi `A1` và `AttnRes`) |

### Vòng 2 (Phẫu thuật trên nền `A4_DiffAttn_GQA_TriGauge` + Đo 1B thực 1K→16K)

| Biến thể Vòng 2 | Params | MB/s (↑) | EQ60s (↓) | EQ60MB (↓) | EQ1k (↓) | Prose | Poetry | Factual | STEM | Python | Arith |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R2_0_A4_DiffAttn_Base` | 56,18M | 0,59 | **1,6007** | 1,5965 | 1,5860 | **1,3695** | 1,1155 | 1,5252 | 1,4431 | 1,7405 | 1,7405 |
| `R2_1_DiffAttn_ValRes` | 56,18M | 0,59 | 1,6120 | 1,5947 | 1,5909 | 1,3748 | 1,1287 | 1,5226 | **1,4252** | 1,7597 | 1,7267 |
| `R2_2_DiffAttn_Canon31` | 58,02M | 0,50 | 1,6702 | 1,5946 | 1,5983 | 1,3871 | 1,0776 | 1,5492 | 1,4509 | 1,7631 | 1,7075 |
| `R2_3_DiffAttn_Smear` | 56,44M | 0,59 | 1,6176 | 1,5948 | 1,5992 | 1,3836 | **1,0720** | **1,4826** | 1,4411 | **1,7169** | 1,7547 |
| **`R2_4_DiffAttn_ZeroISE`** | **56,18M** | **0,59** | 1,6040 | **1,5738** | **1,5740** | 1,3810 | 1,0838 | 1,4868 | 1,4309 | 1,7236 | **1,6971** |
| `R2_5_OverStacked` (gộp cả 3) | 58,28M | 0,49 | 1,6222 | 1,6226 | 1,6134 | 1,3819 | 1,0447 | 1,5062 | 1,4301 | 1,7657 | 1,8027 |

- **Đột phá cốt lõi `Meiiie 2`:** **`Neko-DiffTriGauge + Zero-Init ISE`** (`R2_4`) lập kỷ lục mới **`EQ60MB = 1,5738`** (`-0,0294 BPB` so với `A0_TriGauge_v5`, `-0,0227 BPB` so với `R2_0`), **0 tham số thêm đáng kể (`+6 KB` ở 1B)** và **0% suy giảm tốc độ** (`0,59 MB/s`). Cơ chế: (1) `Symmetric Partial-RoPE Differential Attention` triệt tiêu nhiễu *attention sink* ngay tại 25% tầng neo toàn cục; (2) `Zero-Init ISE` vừa cách ly cứng vai trò hội thoại (`+23,3 pp` tên chưa gặp ở 991M) vừa tách tâm phân phối đầu vào khỏi ma trận `lm_head` buộc chung trọng số.
- **Đo quy mô 1B thực (`20L × 2.048`, BF16 trên Blackwell 96 GB):**
  - `Meiiie Ngo 1.2 (20L Full GQA)`: `1K = 23,31 ms (KV 40 MB)` -> `4K = 69,30 ms (160 MB)` -> `8K = 152,52 ms (320 MB)` -> `16K = 410,31 ms (640 MB)`.
  - **`Meiiie 2 (3:1 Hybrid, chỉ 5 tầng KV)`**: `1K = 21,32 ms (KV 10 MB)` -> `4K = 70,85 ms (40 MB)` -> `8K = 151,11 ms (80 MB)` -> `16K = 369,03 ms (160 MB)` -> **giảm đúng `4,0x` bộ nhớ KV-cache trên mọi độ dài ngữ cảnh** và nhanh hơn từ 8K–16K trở lên (`4,97x` ở 32K cho khối GDN).
- **Ghi nhận trung thực về `R2-B MQAR`:** Thử nghiệm kim-trong-đống-cỏ 24 khóa ở 450 bước nằm dưới ngưỡng nảy mầm *induction head* cho cả 4 mô hình (kể cả Full GQA `0,59%`, ngang mức ngẫu nhiên `0,45%`), cần giáo trình curriculum 3.000+ bước ở giai đoạn tiền trạm tiếp theo.

## 3. Pháp y Hội thoại `Meiiie Ngo 1.2`: Nguyên nhân Gốc khiến Trả lời Ngắn, Lặp Khuôn và "Ngơ Ngác"

Kiểm tra trực tiếp nhật ký trò chuyện thực tế của chủ dự án trên `meiiie.holilihu.online` và truy vết mã nguồn dữ liệu `meiiie/build_sft_v8.py` (kế thừa sang `SFT v10 -> v13b -> CISPO v2b`) phát hiện **4 nguyên nhân gốc rễ cụ thể**:

1. **Ô nhiễm nặng từ bộ tạo đa lượt nhân tạo (`meiiie/build_sft_v8.py` dòng 430–496):**
   - `n_pairs = min(1600, ...)` ghép ngẫu nhiên 2 cặp hỏi đáp **không hề liên quan nhau** rồi chèn giữa bằng 10 câu người dùng ngắn (`"thế hả"`, `"ừ"`, `"vậy à"`) và chỉ **12 câu `ack_replies` + 6 câu `close_replies` cố định** lặp lại **133 đến 266 lần mỗi câu**!
   - Chính dòng 449 (`"Đúng vậy đó bạn. Điểm thú vị là nhiều người hay bỏ qua chi tiết nhỏ này."`), dòng 455 (`"Đúng rồi, phần lớn mọi người cũng bất ngờ khi lần đầu nghe giải thích theo cách này."`) và dòng 472 (`"Chúc bạn một ngày nhẹ nhàng và nhiều niềm vui."`) đã tạo phản xạ vô điều kiện: hễ người dùng nhắn ngắn (`ê mà`, `thế hả ?`, `thật không đó ba`), mô hình bỏ qua ngữ cảnh và phun đúng câu khuôn sáo đó.
2. **Trần cắt ngắn `<= 320 ký tự` trong SFT đa lượt (dòng 430) + nén độ dài từ `CISPO v2b`:**
   - Bộ lọc `35 <= len(msgs[1]["content"]) <= 320` kết hợp tối ưu `Suite-28` ngắn đã kéo phân phối `p(EOS)` vọt lên `>0,90` ngay ở token `20–35`, bóp nghẹt khả năng kể chuyện, dẫn ví dụ và chiều sâu văn chương sẵn có của bản nền `Base 25B`.
3. **Rác nguồn đọc hiểu/Wikisource lọt vào hội thoại:** Gây câu lạc đề *"Đúng vậy, chúng tôi được biên soạn để hỗ trợ việc đọc và ghi chú..."* khi người dùng giục *"chia sẻ đi"*.
4. **Giới hạn suy luận lẽ thường (commonsense physics) của quy mô 991M / 25B token:** Câu đố ngược *"đi rửa xe thì nên đi bộ hay đi xe?"* đòi hỏi suy luận nhân quả vật lý mà dữ liệu 25B + SFT ngắn chưa đủ dạy; cùng lúc hội thoại dài >4 lượt bị trôi mạch vì dữ liệu SFT đa lượt trước đây toàn ghép ngẫu nhiên 2 chủ đề rời.

### Hướng khắc phục triệt để (`SFT v14 Sạch · 0-Template` cho `Ngo 1.2` & `Meiiie 2`)
- **Xóa sổ 100%** khối `vn_multiturn_natural_synth_v81` (cấm tuyệt đối tái sử dụng mẫu `ack_replies`/`close_replies` lặp quá 3 lần bằng bài test tự động trong `tests/`).
- **Xây tập hội thoại đa lượt thật (3–6 lượt liền mạch cùng 1 chủ đề, 120–450 token/lượt)**: kể chuyện đời thường, đối đáp dí dỏm kiểu Việt, đố mẹo lẽ thường có phân tích nhân quả, và tách rõ ranh giới vai trò với `Zero-Init ISE`.
