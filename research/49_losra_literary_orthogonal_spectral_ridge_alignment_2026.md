# Research #49: Căn Chỉnh Trực Giao Bảo Toàn Linh Hồn (`LOSRA`: Literary-Orthogonal Spectral-Ridge Alignment) - Lời Giải Toán Học Cho Nghịch Lý Căn Chỉnh & Linh Hồn

**Ngày:** 12/12/2026  
**Mã nguồn & Kiểm chứng cục bộ:**
- Mô-đun lõi sản xuất: `meiiie/losra.py` (`LOSRALinear`, `build_literary_projector`, `measure_subspace_overlap`, `compute_creative_entropy_metrics`)
- Hàm thưởng Sàn Kỹ Thuật (`floor_only=True`, trả lại 100% tự do nghệ thuật & lặp nghệ thuật Nam Cao): `meiiie/pragmatic_soul.py`
- Kiểm thử định lý toán học + sai phân + A/B chạy thực CPU: `tests/test_losra.py`
- Kịch bản đối chứng A/B trực diện trên `Meiiie-1B v4 Base` (sẵn sàng chạy trên Blackwell G4, lưu tự động Google Drive): `scratch/exp_stage_b1_pragmatic_nghi_soul_1b.py`

---

## 1. Bối Cảnh Văn Liệu (2024-2026) & Khoảng Trống Khoa Học Thật Sự

Đối chiếu trung thực các công trình công bố tới tháng 12/2026 xác nhận hai sự thật lớn:
1. **Nghịch lý Căn chỉnh - Linh hồn (*RLHF Mode Collapse & Typicality Bias*, 2024-2026):** Nhiều nghiên cứu chứng minh mô hình Base liên tục thắng mô hình sau RLHF/DPO về văn chương sáng tạo, thơ ca và sự bất ngờ vì dữ liệu ưu tiên của con người mắc *Thiên lệch Điển hình (Typicality Bias)*: ép phân phối xác suất co cụm về "trung vị an toàn, dễ chịu", bóp nghẹt phần đuôi dài sáng tạo và biến mọi mô hình thành một giọng AI đồng phục. Các cách vá hiện hành chủ yếu dùng mẹo prompt tại suy luận (*Verbalized Sampling*) hoặc phạt vô hướng KL, chưa bảo vệ trực tiếp không gian hình học văn chương bên trong trọng số.
2. **Các phương pháp trực giao hiện có (`OPLoRA`, `NP-LoRA`, `SEA/GESPU`, `DOC`, 2024-2026):**
   - `OPLoRA` / `NP-LoRA` lấy SVD của **ma trận trọng số tĩnh $W$**, không phụ thuộc dữ liệu -> không thể phân biệt chiều nào chứa **linh hồn văn chương Nam Cao** và chiều nào chứa **mẫu robot hóa thạch `sft_v8`**.
   - `SEA / GESPU` tập trung vào tẩy độc an toàn (safety unlearning) và benchmark chuẩn hóa, chưa kết hợp phép chiếu Tikhonov liên tục $P_{\text{lit}}$ vào vòng **On-Policy Online RL (`Dr.GRPO`) với hàm thưởng Sàn Kỹ Thuật (`floor_only`)** để giải bài toán bảo toàn bản sắc văn học dân tộc.

---

## 2. Lý Thuyết Toán Học Của `LOSRA` (Định Lý 1 - Chứng Minh Chính Xác 3 Dòng)

Cho ma trận hiệp phương sai kích hoạt của kho văn chương & khẩu ngữ Việt tinh hoa trên mô hình Base tại tầng $\ell$ (gồm SwiGLU `down_proj` và Attention `o_proj`):
$$C_{\text{lit},\ell} = \frac{1}{N} X_{\text{lit},\ell}^\top X_{\text{lit},\ell}, \qquad v_{\text{scale}} = \frac{\operatorname{tr}(C_{\text{lit},\ell})}{d}, \qquad \tilde{C}_{\text{lit},\ell} = \frac{C_{\text{lit},\ell}}{v_{\text{scale}}}.$$

Định nghĩa toán tử chiếu Tikhonov liên tục lên phần bù không gian văn chương và lớp `LOSRALinear`:
$$P_{\text{lit},\ell} = \big(I + \lambda \tilde{C}_{\text{lit},\ell}\big)^{-1} = V \operatorname{diag}\!\left(\frac{1}{1 + \lambda s_i}\right) V^\top, \qquad y_\ell(h) = W_\ell h + s \,(B_\ell A_\ell)\big(P_{\text{lit},\ell} h\big).$$

### Định Lý 1 (Bất Biến Bậc Nhất Phổ Quát Của Không Gian Văn Chương)
Với **mọi** ma trận hiệp phương sai bán xác định dương $C_{\text{lit},\ell}$ (bất kể hạng hay phân bố trị riêng) và **mọi** ma trận cập nhật căn chỉnh $M_\ell = s B_\ell A_\ell$ (từ SFT, Unlearning, SimPO hay On-Policy RL), kỳ vọng bình phương độ nhiễu loạn lên đầu ra văn chương thỏa mãn cận trên chặt phổ quát:
$$\mathbb{E}_{h \sim \mathcal{D}_{\text{lit}}} \big[\|\Delta W_\ell h\|_2^2\big] = \operatorname{tr}\!\big(M_\ell P_{\text{lit},\ell} C_{\text{lit},\ell} P_{\text{lit},\ell} M_\ell^\top\big) \le \frac{v_{\text{scale}}}{4\lambda}\,\|M_\ell\|_F^2.$$

**Chứng minh:** Vì $P_{\text{lit}} C_{\text{lit}} P_{\text{lit}} = v_{\text{scale}} V \operatorname{diag}\!\big(\frac{s_i}{(1 + \lambda s_i)^2}\big) V^\top$ và hàm $f(s) = \frac{s}{(1 + \lambda s)^2}$ trên $s \ge 0$ đạt cực đại toàn cục duy nhất tại $s^* = 1/\lambda$ với $f(s^*) = \frac{1}{4\lambda}$, suy ra $P_{\text{lit}} C_{\text{lit}} P_{\text{lit}} \preceq \frac{v_{\text{scale}}}{4\lambda} I$, dẫn trực tiếp tới bất đẳng thức trên. Sau huấn luyện, $\Delta W_\ell = M_\ell P_{\text{lit},\ell}$ gập thẳng vào $W_\ell$ với **sai số đại số bằng `0` và `0` tham số suy luận thêm**.

### Kết Hợp 3 Tầng Chống Sập Đa Dạng (Anti-Mode-Collapse)
1. **Bảo vệ hình học trong trọng số ($P_{\text{lit}}$):** Ngăn mọi cập nhật SFT/Unlearning/RL ghi đè lên các trục văn phong Nam Cao, Thạch Lam, Vũ Trọng Phụng, đồng thời giữ nguyên độ dẻo theo các trục ngữ dụng trực giao.
2. **Hàm thưởng Sàn Kỹ Thuật (`floor_only=True` trong `meiiie/pragmatic_soul.py`):** Chỉ phạt các lỗi kỹ thuật/thực tế rõ ràng (hóa thạch `sft_v8`, rò thẻ, lặp vô hạn `rep3 > 0.45`, mâu thuẫn vật lý, rò chủ đề gà->mèo, xin lỗi quỵ lụy, lộ *"dựa trên trí nhớ"*). **Tuyệt đối không giới hạn chiều dài sáng tạo, không phạt lặp nghệ thuật kiểu Nam Cao (`rep3 <= 0.45`), không áp đặt tính trung tính công sở phương Tây.**
3. **Đo lường định lượng chống tự lừa mình:** Song song với độ thông minh ngữ dụng (`UNSEEN_SOUL_GAUNTLET_30`), đo trực tiếp **Góc chồng lấp không gian $\rho(C_{\text{lit}}, C_{\text{slop}})$**, **Trượt văn xuôi nền `Delta_Lit_Loss`**, **Entropy sáng tạo (`Distinct-2/3`, `Unigram Entropy`)** và **Chấm mù A/B nguyên văn bởi chủ dự án**.

---

## 3. Bằng Chứng Kiểm Định Đã Chạy Cục Bộ & Kế Hoạch A/B Trên Blackwell G4

- **Kiểm chứng cục bộ (`tests/test_losra.py`):**
  1. Xác minh Định lý 1 trên 10 phổ trị riêng ngẫu nhiên có đuôi nặng ở 3 mức $\lambda \in \{10, 100, 1000\}$ (nhiễu loạn thực luôn nằm dưới cận $\frac{v_{\text{scale}}}{4\lambda}\|M\|_F^2$ và giảm đơn điệu).
  2. Xác minh sai phân gập trọng số `fold_into_base_()` đạt tương đương `< 1e-5` (`0` tham số suy luận thêm).
  3. Xác minh thực nghiệm A/B đầu-cuối trên CPU dưới điều kiện mô phỏng **Thiên lệch Điển hình RLHF (Typicality Bias)** (`35%` ngữ pháp chung giữa văn chương & hội thoại + lực kéo làm phẳng không gian văn chương):
     - `Standard LoRA (lam=0)` hấp thụ thiên lệch -> trượt không gian văn chương **`2.95135`**, sai số ngữ dụng thật **`0.38311`**.
     - **`LOSRA (lam=500, Fwd)`** chặn thiên lệch dọc $C_{\text{lit}}$ -> giảm trượt văn chương xuống **`0.00000047` (nhỏ hơn `6.29 triệu lần`!)** VÀ đồng thời cải thiện sai số ngữ dụng thật gấp **`11.2x`** (`0.03420` vs `0.38311`).
     - **`DeltaProj LOSRA (lam=50 -> 200 -> 500)`** (`project_step_delta_`, không cộng dồn lũy thừa $P^T$) tạo đường cong Pareto mượt (`lit_drift: 0.1394 -> 0.0037 -> 0.00048`, đạt `#1` sai số ngữ dụng **`0.02977`, tốt hơn `12.9x`**).
  4. Xác minh `floor_only=True` giữ nguyên **0 phạt oan** trên đoạn văn lặp nghệ thuật kiểu Nam Cao (*"nó gặm nhấm từ miếng ăn, nó gặm nhấm sang giấc ngủ..."*) nhưng bắt trúng 100% vòng lặp rác vô nghĩa.
- **Thí nghiệm quyết định trên Blackwell G4 (`Stage B1 Pareto A/B`, `~25-35 CU`, sẵn sàng chạy ngay khi có G4):** Đối đầu sòng phẳng 3 mức **`lam = 0` (`Standard LoRA`) vs `lam = 50` (`Soft LOSRA`) vs `lam = 200` (`Strong LOSRA`)** trên cùng dữ liệu, cùng seed, cùng `0%` prose replay trên `Meiiie-1B v4 Base` để vẽ đường cong Pareto thực tế giữa trí khôn ngữ dụng và độ bảo toàn linh hồn Việt ở quy mô 1B.
