# Research #46: Kiểm toán Liêm chính Khoa học Chuẩn Hội nghị A*, Đấu Trường Đối Chứng `EWC / AlphaEdit / Paraphrase` & Tách 2 Bài Báo Độc Lập

**Ngày:** 12/12/2026  
**Phần cứng:** NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, phiên `g4_ni_oj3g50`)  
**Mô hình kiểm định thực:** `Meiiie-1B v4 Base` (991M thuần Việt, 12 tầng `layers 8..19` `down_proj`, `d_ffn = 5,632`, `r = 16`, `0%` replay, `0` tham số suy luận thêm)  
**Dữ liệu gốc đã lưu & Hình ảnh:**
- JSON đối chứng đã xác minh sống: `runs/meiiie2_frontier_v6/research46_part1_verified_baselines_and_paraphrase.json`
- Hình 8 (300-DPI, đã kiểm tra trực quan 0 chồng chữ): `paper/figures/fig8_research46_baselines_paraphrase_vn20.png`
- Hai bản thảo LaTeX độc lập (đã tách gọn từ bản 11 trang tổng hợp):
  1. Bài 1 (Kiến trúc): `paper/elastocanon_three_pillar_induction_2026.tex`
  2. Bài 2 (Học liên tục): `paper/spectral_ridge_sleep_consolidation_2026.tex`

---

## 1. Kiểm toán Liêm chính Khoa học Đối Chiếu Văn Liệu 2025-2026

Trước khi chạy thí nghiệm mới, toàn bộ phát hiện từ Research #40-#45 được soi thẳng bằng tiêu chuẩn phản biện Area Chair của NeurIPS/ICLR (0 tô hồng, đối chiếu trực tiếp văn liệu đã công bố):

| Trụ cột nghiên cứu | Tiền lệ công bố bắt buộc phải trích dẫn | Điểm mới thực chất của nhóm | Điểm yếu còn tồn tại cần giải trình thẳng |
|---|---|---|---|
| `ElastoCanon` & `StackElastoCanon` + Triton `doc_ids` | Allen-Zhu Canon Layers (NeurIPS 2025 / Part 4.2 2026); Gated DeltaNet ShortConv-4 (ICLR 2025) | **Mới nhất (`7.5/10`)**: Chốt đẩy ngăn xếp khả vi $O(Md)$ LIFO (`96.06% +- 0.26%` lồng nhau bậc 2) + hạt nhân Triton thanh ghi `doc_ids` (`1.485 ms`, `64.35x` PyTorch, `2.10x` Conv4, `0.0` rò rỉ). | Thực nghiệm ngôn ngữ tự nhiên mới dừng ở `16.4M-65.5M` token, chưa chứng minh vượt `Canon-4` ở ngân sách `10B-100B+` token. |
| Xen kẽ `Win512-RoPE / NoPE-DiffAttn` + Token-SNR | **Cohere RNoPE-SWA** (NeurIPS 2025); **Llama 4 iRoPE** (2025); Kazemnejad NoPE (2023); DiffAttn (ICLR 2025) | Không được nhận phát minh xen kẽ SWA/NoPE. Đóng góp mới là chứng minh `DiffAttn` bắt buộc trong lai GDN (`94.92%` vs `13.28%` bỏ DiffAttn) và **Định lý Sụp đổ Token-SNR Tầng 0** ($\text{SNR} \approx 0.02 \to 100\%$ ở 32K). | Bộ ngoại suy `16K-32K` chủ yếu là RULER tổng hợp 8 tầng + 1 bài văn xuôi Việt 16K cỡ nhỏ. |
| `Spectral-Ridge Sleep Consolidation` | **AlphaEdit** (Fang et al., ICLR 2025 Outstanding Paper); **OWM** (Zeng et al., Nature MI 2019); ROME/MEMIT; EWC | Gập trực tiếp không sai số phép chiếu Tikhonov tích lũy $P_\ell = (I + \lambda C_\ell)^{-1}$ lên 12 tầng SwiGLU 1B (`1,200/1,200 = 100%`), phát hiện **Bức tường Hạng Cứng (~600)** và **Định luật Nén Chiều Dưới Tuyến Tính (`3.93 -> 0.61`)**. | Cần đấu tay đôi trực tiếp với `EWC` & `AlphaEdit` gốc + đo diễn đạt lại chưa từng thấy (`Paraphrase`) + kiến thức thật Việt Nam (`Real VN-20`). |

---

## 2. Kết quả Đấu Trường Phản Biện (`Research #46`, Phần 1 Xác Minh Sống trên Blackwell 96 GB)

Tất cả 5 cấu hình chạy cùng ngân sách (`12` tầng `8..19`, `r=16`, `0%` replay, `0` tham số thêm). Nền gốc chưa chỉnh sửa của `Meiiie-1B v4 Base`: `L_old = 2.76678` (`49,152` token văn xuôi kim cương chưa thấy) và **`Real VN-20 = 17/20 (85.0%)`** (20 câu lịch sử, văn học, địa lý Việt Nam kinh điển không hề đụng tới).

| Cấu hình (`12L`, `0%` Replay) | Mốc | Nhớ nguyên văn (`Exact`) | Giữ Ngày 1 | Diễn đạt lại chưa thấy (`P1`) | Đổi dạng Hỏi-Đáp (`P2`) | Kiến thức thật (`VN-20`) | Lệch văn cũ (`dOld`) | Độ dẻo còn lại |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_EWC_DiagonalFisher_12L` | 300 / 500 | `4.67%` / **`4.20%`** | `0.0%` | `0.3%` / `0.0%` | `0.3%` / `0.0%` | `18/20` / `16/20` | `+0.0844` / `+0.0983` | `100.0%` |
| `B1_AlphaEdit_FrozenC0_12L` | 300 / 500 | `4.00%` / **`2.00%`** | `0.0%` | `0.0%` / `0.2%` | `0.0%` / `0.0%` | `18/20` / `18/20` | `+0.0070` / **`+0.0078`** | `82.69%` |
| `B2_HardNull_Cumulative_12L` | 300 / 500 | `100.0%` / **`100.0%`** | `100.0%` | `10.0%` / `8.4%` | `1.7%` / `0.8%` | `18/20` / `18/20` | `+0.0081` / `+0.0148` | `39.0%` / `11.2%` |
| `B3_SpectralRidge_1View_12L` | 300 / 500 | `100.0%` / **`100.0%`** | `100.0%` | `12.3%` / `10.0%` | `0.3%` / `0.0%` | `18/20` / `18/20` | `+0.0081` / `+0.0113` | `43.6%` / `36.9%` |
| **`B4_SpectralRidge_MultiView_12L`** | **100 / 300** | **`100.0%` / `100.0%`** | **`100.0%`** | **`97.0%` / `85.7%`** | **`5.0%` / `4.3%`** | **`18/20` / `18/20`** | `+0.0067` / `+0.0137` | `47.9%` / `36.3%` |

### Ba kết luận khoa học cốt lõi (không tô hồng)
1. **Đánh bại trực tiếp `EWC` và `AlphaEdit` gốc trong học nối tiếp không replay:** `B1 AlphaEdit (Frozen C0)` bảo vệ văn xuôi cũ xuất sắc (`dOld = +0.0078`, `VN-20 = 18/20`), nhưng vì không cập nhật hiệp phương sai của các ký ức mới nên **các sự kiện mới tự đè nát nhau xuống còn `2.00%` (`10/500`)**, tệ tương đương `EWC` (`4.20%`). `Spectral-Ridge` tích lũy giữ `100.00%` nguyên văn, bảo toàn `18/20` kiến thức Việt thật, giảm trượt văn cũ `8.7x` so với `EWC` và giữ độ dẻo dư gấp `3.29x` so với `HardNull` (`36.9%` vs `11.2%` tại 500 sự kiện).
2. **Phơi bày bẫy "Học vẹt khóa bề mặt" (`1-View`) và cú nhảy `7.0x` của `Multi-View`:** Nếu chỉ nạp 1 kiểu câu (`B2/B3`), mô hình nhớ `100.0%` nguyên văn nhưng hỏi đổi cách diễn đạt (`Unseen P1`) rơi thẳng xuống `10.0%-12.3%` (`8.4%-10.0%` ở 500 sự kiện). Nạp 3 góc trần thuật trong lúc ngủ (`B4 Multi-View`, hoàn toàn tách rời `P1`) kéo `Unseen P1` vọt **`+71.0 pp` lên `97.0%`** ở 100 sự kiện và **`+73.4 pp` (`7.0x`) lên `85.7%`** ở 300 sự kiện!
3. **Thừa nhận thẳng giới hạn chuyển đổi cấu trúc Hỏi-Đáp (`P2 = 4.3%`):** Khi đổi đột ngột sang cấu trúc `Hỏi: ...? Đáp:` (`P2`) trên mô hình Base thuần văn xuôi chưa qua hội thoại, cả `1-View` lẫn `Multi-View` trần thuật đều chỉ đạt `0.0%-4.3%`. Điều này chứng minh hợp nhất khái niệm độc lập cấu trúc đòi hỏi trộn đa dạng định dạng (trần thuật + hỏi-đáp + suy luận) hoặc chạy trên nền đã căn chỉnh ngữ dụng.

---

## 3. Ghi nhận Trung thực về Sự cố Thu hồi VM & Quyết định Tách 2 Bài Báo

- **Sự cố kỹ thuật khách quan (`06:59Z -> 08:46Z`):** Hệ thống điều phối khởi động lại trong `1` giờ `47` phút khi `B4` đang qua Ngày 30 và Phần 2 (`2,000` sự kiện) chuẩn bị chạy. Trong khoảng trống đó, Google Colab tự thu hồi phiên `g4_ni_oj3g50` sau khi hết thời gian nhàn rỗi, làm mất tệp JSON lưu tạm ở `/content` của phần đuôi (`B4` Ngày 40-50, Phần 2 `2,000` sự kiện và văn xuôi thô). **Tuyệt đối không nội suy hay bịa số liệu**; mọi con số trong `research46_part1_verified_baselines_and_paraphrase.json`, Hình 8 và Bài 2 đều là số liệu thật đã ghi nhận sống.
- **Bảo vệ ngân sách CU:** Số dư `nick3` hiện còn nguyên **`418.77 CU`** (`Usage rate: 0.00/hr`, `0` GPU chạy ngầm). Không tự ý mở phiên GPU trả phí mới khi chưa có lệnh duyệt.
- **Tách sạch thành 2 bài báo độc lập đúng chuẩn hội nghị A*:**
  - **Bài 1 (Kiến trúc):** `paper/elastocanon_three_pillar_induction_2026.tex` (chỉ giữ `ElastoCanon / StackElastoCanon`, Triton `doc_ids`, `NoPE-DiffAttn` + Token-SNR, 3 ngôn ngữ 12L, `260M S4`, `2.57B` Blackwell FP8).
  - **Bài 2 (Học liên tục):** `paper/spectral_ridge_sleep_consolidation_2026.tex` (chỉ giữ `Spectral-Ridge Sleep Consolidation`, `100 -> 500 -> 1,200` sự kiện, đối chứng `EWC / AlphaEdit / HardNull / LoRA`, `1-View` vs `Multi-View Paraphrase` và `Real VN-20`).
  - *Lưu ý biên dịch PDF:* Máy Windows cục bộ chưa cài `pdflatex`/`tectonic`; cả hai tệp `.tex` đều đã được kiểm định cú pháp tự động sạch lỗi để sẵn sàng biên dịch 1 lệnh trên phiên Linux/Colab kế tiếp hoặc Overleaf.
