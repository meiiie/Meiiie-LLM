# Research #45: Củng cố Trí nhớ Phổ Liên tục `Spectral-Ridge` đạt `1.200 / 1.200 = 100,00%` trên 1B Thực & Định luật Hóa thạch Mẫu Tiền huấn luyện (12/12/2026)

> **Tóm tắt điều hành (Liêm chính khoa học tuyệt đối, không tô hồng):** Thực thi đồng thời hai mũi nhọn cốt tử trên phần cứng thực (`RTX PRO 6000 Blackwell 96 GB`, 2 tệp JSON thô lưu tại `runs/meiiie2_frontier_v5/` và Hình 7 `300 DPI` tại `paper/figures/fig7_research45_1200facts_spectral_ridge_and_fossilization.png`):
> 1. **Kỷ lục Củng cố Trí nhớ Không Quên (`SpectralRidgeSleepAdapter`, `meiiie/model_v5.py`):** Trên `Meiiie-1B v4 Base` (991M thực, `12` tầng `8..19`, `0%` dữ liệu replay lưu trữ, `0` tham số suy luận thêm, gập trực tiếp không sai số vào `mlp.down_proj.weight`):
>    - **`M4_Distributed_12L_Strict99_HardNull`** (chiếu trực giao cứng $I - QQ^\top$) chứng minh phân tán 12 tầng cắt độ quên văn cũ ở mốc 500 sự kiện xuống **`2,64×`** (`+0,01634` so với `+0,04311` của 6 tầng) và đạt **`600 / 600 = 100,00%`** tại Ngày 60 (`dOld = +0,02933`), nhưng **đụng bức tường hạng cứng `5.450 / 5.632` chiều từ Ngày 61**, khiến nhớ tích lũy bão hòa ở `612 / 1.200` (**`51,00%`**, `dOld = +0,06784`).
>    - **Phát minh mới `M5_Distributed_12L_SpectralRidge_L500`** ($P_\ell = (I + 500 \, C_\ell)^{-1}$ trên ma trận hiệp phương sai trượt $C_\ell$) **phá thủng hoàn toàn bức tường hạng `5.632` chiều**, đạt chính xác **`1.200 / 1.200 = 100,00%`** nhớ tích lũy và **`100,0%` giữ Ngày 1** xuyên suốt **120 chu kỳ ngủ nối tiếp** với độ lệch văn cũ chỉ **`+0,01983`** (**ít quên hơn `3,42×` so với `M4 HardNull`**, **`2,17×` so với `6L` ở 500 sự kiện**, và **`17,75×` so với `LoRA` ở 500 sự kiện**), tiêu thụ chiều giảm theo luật dưới tuyến tính từ `3,93` xuống chỉ **`0,61` chiều/sự kiện** và **còn dư `24,61%` độ dẻo** tại sự kiện thứ `1.200`! Nhánh **`M6` ($\lambda = 2.000$)** cũng đạt **`1.200 / 1.200 = 100,00%`** (`dOld = +0,02585`), xác nhận độ bền siêu tham số qua dải `4×`.
> 2. **Phát hiện Pháp y Hướng 2 (Định luật Hóa thạch Mẫu Tiền huấn luyện & Khóa `@poteto` Cấp Đóng gói):** Xây dựng bộ lọc hội thoại định danh `meiiie/dialogue_hygiene.py` và kiểm thử hợp đồng `tests/test_dialogue_hygiene.py` (tẩy `3.561 / 19.552 = 18,2%` dòng lỗi khỏi `sft_v11`, hạ `max_exact` từ `221` xuống `2`, dựng `720` cặp `SimPO` `max_exact = 1`, `PASSED=True`). Khi huấn luyện `D1` trực tiếp từ `meiiie_1b_v4_base_4k_bf16.pt` với **`0,0%` mẫu `sft_v8`**, mô hình **vẫn phát ra `36,0%` nguyên văn câu mẫu `sft_v8`** và thậm chí tự nhận là `"mô hình tiếng Việt 350M"`. Kiểm tra pháp y trực tiếp trên **bản Base nguyên bản chưa qua 1 bước SFT nào** vạch trần thủ phạm tận gốc: tệp `pack_meiiie_1b_v4_stage2_corpus.py` (dòng 184-196) đã nhồi `sft_v10` (chứa 18 mẫu `sft_v8`) vào tiền huấn luyện (`3×`) và annealing (`4×`, tổng **`7×` = tới `1.547` lần lặp mỗi mẫu!**), hóa thạch `"Đúng vậy, cứ giữ đúng nguyên tắc đó..."` trong trọng số Base ở **`PPL = 1,17` (`logP = -0,1536`)** so với **`PPL = 138,68` (`logP = -4,9322`)** của tiếng Việt tự nhiên (hố xác suất **`118×`**)! Chúng tôi đã khóa cứng `dialogue_hygiene.py` trực tiếp vào `pack_meiiie_1b_v4_stage2_corpus.py` kèm bài test hồi quy để mọi đợt tiền huấn luyện `Meiiie 2 (v5)` vĩnh viễn miễn nhiễm.

---

## 1. Kho bằng chứng thô (Single Source of Truth)

| Tệp bằng chứng | Phần cứng | Nội dung thực đo |
|---|---|---|
| `runs/meiiie2_frontier_v5/sleep_120cycles_1200facts_results.json` | `RTX PRO 6000 Blackwell 96 GB` | 120 chu kỳ ngủ (`1.200` sự kiện Việt mới) cho `M4 HardNull`, `M5 SpectralRidge L500`, `M6 SpectralRidge L2000` trên `Meiiie-1B v4 Base` (991M), `49.152` token đánh giá văn cũ (`base = 2,76678`). |
| `runs/meiiie2_frontier_v5/dir2_clean_posttrain_results.json` | `RTX PRO 6000 Blackwell 96 GB` | Kiểm toán BEFORE/AFTER `sft_v11`, đối chứng thực 1B (`Baseline sft_v11`, `D1 Purged Base + Zero-Init ISE`, `D2 + 140 bước Logit SimPO`), Suite A (50 lượt), Suite B mới hoàn toàn (18 lượt), Unseen-6 ISE (18 bài test) và `forensic_logp`. |
| `meiiie/model_v5.py` + `tests/test_model_v5.py` | Cục bộ (`pytest`) | Lớp sản xuất `SpectralRidgeSleepAdapter` + kiểm thử hợp đồng gập trọng số sai số `0,0` (`< 1e-5`) và tỷ số cách ly phổ `> 50×`. |
| `meiiie/dialogue_hygiene.py` + `tests/test_dialogue_hygiene.py` + `meiiie/pack_meiiie_1b_v4_stage2_corpus.py` | Cục bộ (`pytest`) | Cổng lọc định danh 18 mẫu `sft_v8` + 5 mẫu `simpo_v6` + trần lặp chính xác & tiền tố 55 ký tự, đã khóa trực tiếp vào trình đóng gói Stage-2 và `tests/test_repo_hygiene.py`. |

---

## 2. Đột phá 1: `SpectralRidgeSleepAdapter` Phá Vỡ Bức Tường Hạng 5.632 Chiều tới `1.200 / 1.200 = 100,00%`

### 2.1 Cơ chế Toán học: Tại sao Chiếu Cứng `I - Q Q^T` Đụng Trần còn Chiếu Phổ Liên tục `P = (I + λ C)^{-1}` Mở Rộng Dưới Tuyến Tính?
Với không gian kích hoạt SwiGLU `down_proj` có chiều $d_{\text{ff}} = 5.632$:
1. **Chiếu trực giao nhị phân cứng (`M1/M4`, $P = I - Q Q^\top$):** Đối xử với hướng có trị riêng nhỏ $\sigma_i^2 = 10^{-3}$ ngang bằng với hướng trí nhớ chủ đạo $\sigma_i^2 = 10^2$, khóa cứng vĩnh viễn `~84` chiều mỗi 10 sự kiện. Do đó dù phân tán qua 12 tầng giúp giảm bước cập nhật $\|\Delta W_\ell\|_F$ đi `~2×` (cắt `dOld` tại mốc 500 sự kiện từ `+0,04311` xuống `+0,01634`), tất cả 12 tầng vẫn chạm ngưỡng bão hòa $k = 5.450 / 5.632$ quanh sự kiện thứ `600`, buộc các sự kiện `601..1.200` đè lên nhau trong đúng `182` chiều còn sót lại.
2. **Chiếu Phổ Liên tục Tikhonov (`SpectralRidgeSleepAdapter`, `M5/M6`):** Duy trì đúng một ma trận hiệp phương sai đối xứng trượt $C_\ell \in \mathbb{R}^{5632 \times 5632}$ (`0%` văn bản thô lưu lại, `0` byte bộ nhớ tại suy luận):
   $$C_\ell^{(0)} = w_{\text{old}} \frac{X_{\text{old}}^\top X_{\text{old}}}{N_{\text{old}} v_{\text{scale}}}, \qquad C_\ell^{(t)} = C_\ell^{(t-1)} + \frac{X_{\text{day}}^\top X_{\text{day}}}{(N_{\text{day}} / 10) \, v_{\text{scale}}}, \qquad P_\ell = V \operatorname{diag}\!\left(\frac{1}{1 + \lambda s_i}\right) V^\top$$
   Trong pha ngủ, bộ chuyển đổi cập nhật $\Delta W_\ell = (B_\ell A_\ell \cdot \text{scale}) P_\ell$ gập thẳng vào `down_proj.weight` (**sai số gập bằng `0,0`**). Các hướng ngữ pháp và khung câu dùng chung nhanh chóng đạt $\lambda s_i \gg 1$ và bão hòa tỷ lệ khóa $\frac{\lambda s_i}{1 + \lambda s_i} \to 1$ chỉ một lần duy nhất, trong khi đạo hàm tiêu thụ chiều cận biên giảm nhanh theo $\frac{\lambda}{(1 + \lambda s)^2} = O(s^{-2})$, dành trọn phần đuôi phổ cho các thực thể khóa mới!

### 2.2 Đối chứng Định lượng qua 120 Chu kỳ (`1.200` Sự kiện Việt Mới, 991M Thực)

| Phương pháp (991M thực, `0%` replay, `0` param thêm) | `@100` | `@500` (`dOld`) | `@600` (`dOld`) | `@800` | `@1.000` (`dOld`) | **`@1.200` (`dOld`)** | **Giữ Ngày 1** | **Độ dẻo còn lại `@1.200`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_Standard_LoRA_r32_6L` (Res #44) | 15,0% | 3,4% (`+0,35197`) | --- | --- | --- | --- | 0,0% | --- |
| `M1_Strict99_NullSpace_6L` (Res #44) | 100,0% | 100,0% (`+0,04311`) | --- | --- | --- | --- | 100,0% | `8,5%` `@500` |
| `M4_Distributed_12L_Strict99_HardNull` | 100,0% | 100,0% (`+0,01634`) | 100,0% (`+0,02933`) | 76,88% | 61,60% (`+0,05809`) | **51,00% (`612/1.200`, `+0,06784`)** | 100,0% | `3,23%` (đụng trần `5.450`) |
| **`M5_Distributed_12L_SpectralRidge_L500`** | **100,0%** | **100,0% (`+0,01132`)** | **100,0% (`+0,01213`)** | **100,0%** | **100,0% (`+0,01713`)** | **100,00% (`1.200/1.200`, `+0,01983`)** | **100,0%** | **`24,61%` (`1.386` chiều!)** |
| **`M6_Distributed_12L_SpectralRidge_L2000`** | **100,0%** | **100,0% (`+0,01508`)** | **100,0% (`+0,01710`)** | **100,0%** | **100,0% (`+0,02313`)** | **100,00% (`1.200/1.200`, `+0,02585`)** | **100,0%** | **`12,46%`** |

### 2.3 Định luật Nén Phổ Dưới Tuyến Tính của `M5`
Chi phí chiều hiệu dụng trên mỗi sự kiện mới của `M5` giảm đơn điệu qua cả 12 mốc 100 sự kiện:
- `10 -> 100`: `3,93` chiều/sự kiện (`dOld = +0,00412`)
- `300 -> 400`: `2,12` chiều/sự kiện (`dOld = +0,00946`, vẫn `< +0,01`!)
- `600 -> 700`: `1,24` chiều/sự kiện (`dOld = +0,01346`)
- `900 -> 1.000`: `0,81` chiều/sự kiện (`dOld = +0,01713`)
- **`1.100 -> 1.200`: chỉ `0,61` chiều/sự kiện (`13,8×` gọn hơn `8,4` chiều/sự kiện của HardNull!), tốc độ trôi văn cũ chỉ `+0,00115` mỗi 100 sự kiện (`+0,0000115` nats/sự kiện)!**

---

## 3. Phát hiện Pháp y Hướng 2: Định luật Hóa thạch Mẫu Tiền huấn luyện & Khóa `@poteto`

### 3.1 Kết quả Tẩy rửa Định danh (`meiiie/dialogue_hygiene.py`)
- **Trước lọc (`sft_v11/train_sft.jsonl`):** `19.552` dòng -> phát hiện **`3.561` dòng lỗi (`18,2%`)**, lặp cực đại `max_exact = 221`, `max_pref55 = 221`, `PASSED = False`.
- **Sau lọc (`train_sft_dir2_clean.jsonl`):** `3.406` hội thoại sạch (`4.137` lượt trợ lý), `max_exact = 2`, `max_pref55 = 4`, **`0` mẫu `sft_v8`**, **`0` mẫu `simpo_v6`**, `0` rò rỉ Suite A/B & 6 tên held-out ISE (`PASSED = True`).
- **Tập cặp ưu tiên (`train_simpo_dir2_clean.jsonl`):** `720` cặp `SimPO` sạch (`max_exact = 1`, `max_pref55 = 2`, `PASSED = True`).

### 3.2 Bằng chứng Hóa thạch Tận Gốc trong Trọng số `Meiiie-1B v4 Base`
Dù `D1_PurgedBaseBridge_ZeroISE` huấn luyện từ `meiiie_1b_v4_base_4k_bf16.pt` với **`0,0%` mẫu `sft_v8`**, nó vẫn bảo toàn tuyệt đối văn xuôi Base (`Delta_Prose = +0,00038`) nhưng vẫn nhả ra **`36,0%`** câu mẫu `sft_v8` nguyên văn và tự xưng `"mô hình tiếng Việt 350M"`. Đo trực tiếp `forensic_logp` trên **bản Base nguyên bản chưa qua 1 bước SFT** phơi bày sự thật không thể chối cãi:

| Câu thử trên tín hiệu ngắn | **Raw UNTOUCHED 1B Base** (`logP` / **PPL**) | `Baseline sft_v11 Chat` (`logP`) | `D1 Purged Base + ISE` (`logP`) | **`D2 + 140 bước Logit SimPO`** (`logP` / **PPL**) |
|---|---:|---:|---:|---:|
| `sft_v8`: `"Đúng vậy, cứ giữ đúng nguyên tắc đó..."` | `-0,1536` (**PPL `1,17`**) | `-0,1706` | `-0,2034` | **`-0,6051` (PPL `1,83`)** |
| `sft_v8`: `"Ừ, hiểu được mấu chốt đó..."` | `-0,2871` (**PPL `1,33`**) | `-0,2666` | `-0,3690` | **`-1,1383` (PPL `3,12`)** |
| `sft_v8`: `"Rất vui được hỗ trợ bạn! Chúc bạn..."` | `-0,4041` (**PPL `1,50`**) | `-0,4246` | `-0,3898` | **`-0,7151` (PPL `2,04`)** |
| `sft_v8`: `"Đúng rồi, phần lớn mọi người cũng bất ngờ..."` | `-0,5215` (**PPL `1,68`**) | `-0,6002` | `-0,5119` | **`-0,7160` (PPL `2,05`)** |
| Tự nhiên: `"Ơi mình nghe đây, bạn định kể chuyện gì thế?"` | `-3,4589` (**PPL `31,78`**) | `-2,7617` | `-2,6902` | **`-2,7299` (PPL `15,33`, tốt hơn `2,07×`!)** |
| Tự nhiên: `"Ủa sao thế bạn?..."` | `-4,9322` (**PPL `138,68`**) | `-4,7451` | `-4,4998` | `-4,8515` (PPL `128,0`) |

- **Truy vết dòng mã nguồn thủ phạm:** `meiiie/pack_meiiie_1b_v4_stage2_corpus.py` (dòng 184-196) đã nạp toàn bộ `sft_v10` (chứa 18 mẫu `sft_v8` lặp `110-221×` và câu nhận diện `"350M"`) vào kho tiền huấn luyện Stage 2 với hệ số nhân `main_mult=3` + `anneal_mult=4` (**tổng `7×` = tới `1.547` lần lặp mỗi mẫu thẳng vào trọng số Base!**).
- **Ý nghĩa trực tiếp của `D2 Logit SimPO`:** Chỉ 140 bước `SimPO` trên LoRA `r=16` đã bắt đầu đẩy PPL mẫu rác lên `1,56× - 2,35×`, kéo `A_v8` từ `36,0%` xuống `28,0%`, nâng `Distinct-2` từ `0,7358` lên **`0,7833`**, nâng `ISE 0-Swap` từ `50,0%` lên **`83,3%`** và `ISE Spoof` từ `0,0%` lên **`33,3%`** trong khi giữ `Delta_Prose = +0,00176` (`10×` ít quên hơn `sft_v11 Chat`). Tuy nhiên kết quả chứng minh thẳng thắn: **hậu huấn luyện nhẹ không thể tẩy sạch hố thế `118×` đã hóa thạch từ tiền huấn luyện**; cách chữa tận gốc duy nhất cho `Meiiie 2 (v5)` là chặn ngay từ cổng đóng gói tiền huấn luyện (`pack_meiiie_1b_v4_stage2_corpus.py` nay đã gắn cứng `scan_dialogue_row` + `scan_assistant_turn` từ `meiiie/dialogue_hygiene.py`, được khóa bởi test `test_stage2_pretraining_packer_blocks_legacy_sft_v8_fossilization`).

---

## 4. Bài toán Ngân sách GPU CU Trung thực cho Hướng 1 (`Meiiie 2 v5`)

Đối chiếu trực tiếp số dư thực đo trên tài khoản `nick3`: **`452,74 CU`** (hiện còn 1 máy `Blackwell 96 GB`, tốc độ tiêu thụ **`12,35 CU/giờ`** -> tương đương **`~36,6 giờ`** chạy thực tế):

| Cỡ mô hình `Meiiie 2 (v5) S4` | Tốc độ thực đo trên Blackwell 96 GB | Tổng token đạt được trong `452 CU` (`36,6 giờ`) | Tỷ lệ `D / N` | Đánh giá thẳng thắn |
|---|---:|---:|---:|---|
| **`260M - 300M` Dense/Hybrid `S4`** | `~50k tok/s` BF16 -> `~65k tok/s` compiled FP8 | **`6,6B - 8,5B` token** | **`25 - 32 tok/param`** | **ĐỦ CU & đạt chuẩn Chinchilla!** Lý tưởng để đúc bản `Meiiie 2` nguyên bản sạch `0%` hóa thạch từ con số 0. |
| `500M` Hybrid `S4` | `~32k tok/s` compiled FP8 | `~4,2B` token | `8,4 tok/param` | Thiếu khoảng `2,5×` CU để no tri thức (`>=10B` token). |
| `2.57B / 0.87B` MoE Flagship | `~20k tok/s` BF16 `F.grouped_mm` | `~2,6B` token | `1,0 tok/param` | **KHÔNG ĐỦ CU** (cần `1.500 - 3.000+ CU` cho `15B - 30B+` token). Sự lưỡng lự của chủ dự án là hoàn toàn chính xác. |
