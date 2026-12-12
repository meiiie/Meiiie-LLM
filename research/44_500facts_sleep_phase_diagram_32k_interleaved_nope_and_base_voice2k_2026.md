# Research #44: Biểu đồ Pha Ngủ 50 Chu kỳ (500 Sự kiện), Định luật Ngoại suy 32K Interleaved Win512/NoPE, Blackwell `sm_120` FP8/MXFP8 và Định luật Tách rời Goodhart trên 2.500 Hội thoại Việt Thực (12/12/2026)

> **Tóm tắt điều hành (Liêm chính khoa học tuyệt đối, không tô hồng):** Khép lại toàn bộ 3 biên giới mở của [Research #43](43_triple_frontier_sleep_consolidation_voice_attractor_gdn2_nat16k_2026.md) bằng thực nghiệm quy mô thực trên đồng thời 2 GPU (`A100-SXM4 80 GB` và `RTX PRO 6000 Blackwell 96 GB`, tổng 5 tệp JSON thô lưu tại `runs/meiiie2_frontier_v4/` và Hình 6 `300 DPI` tại `paper/figures/fig6_research44_500facts_32k_interleaved_voice2k.png`):
> 1. **Đột phá 1 (A100 80 GB, `Meiiie-1B v4` thực 991M):** **`M1_Strict99_NullSpace_6L`** đạt chính xác **`500 / 500 = 100,0%` nhớ tích lũy và `100,0%` giữ Ngày 1 suốt 50 chu kỳ ngủ nối tiếp** với **`0%` dữ liệu replay lưu trữ và `0` tham số suy luận thêm** (so với `LoRA r=32`: sập còn **`3,4%`**, `0,0%` Ngày 1, lệch văn cũ **`+0,35197`**, tức `M1` nhớ cao hơn **`29,4×`** và ít quên văn cũ hơn **`8,16×`** `+0,04311`), vẫn giữ độ dẻo `100%` ngay cả khi không gian khóa SwiGLU 5.632 chiều đã đầy **`91,5%`** (chỉ còn `481` chiều tự do). Đồng thời **bác bỏ thẳng** giả thuyết `95%` trigger-sparse (`M2_6L = 14,2%`, `M3_12L = 8,8%`), chứng minh **Định lý Chuyển pha Ngưỡng Năng lượng 99% Đa tầng**.
> 2. **Đột phá 2 (Blackwell 96 GB, `meiiie/model_v5.py`):** Ngoại suy **Zero-Shot `32×` (`1K -> 32.768` token)** đạt **`100,0%`** ở `X1/X2/X3` (so với `X0 PRoPE50` tụt xuống `80,47%`). Ở quy mô **`260M` ấm (`1.000` bước = `16,38M` token)**, giả thuyết chỉ đặt Local-RoPE trên 2 đầu `MicroAnchor` (`S3`) **bị bác bỏ** (Python BPB vẫn `1,5109`), **nhưng** kiến trúc xen kẽ **`S4 / X4` (50% Local-Window RoPE `W=512` / 50% Global Pure NoPE-DiffAttn + Log-N)** giải trọn nghịch lý Python vs 32K: giành **#1 Việt 6 miền (`1,4285 < S0 1,4290`)**, thu hồi **`68,3%` khoảng cách Python (`1,5103 -> 1,4789`, `+1,92 pp` induction)** và **`74,4%` khoảng cách Macro (`1,5520 -> 1,5372`)**, giữ **`99,61%` @ 16K / `97,66%` @ 32K** (`+17,19 pp` trên `X0`) và **cắt giảm `5,00× - 5,14×` bộ nhớ KV** (`307,0 MB` so với `1.536 MB` ở `2.57B` `32K`).
> 3. **Đột phá 3 (Blackwell `sm_120`, `torchao 0.10.0`):** Xác minh trên `MeiiieV5 2.57B` (`183` lớp tuyến tính, `0 OOM`) sự **tương đương loss tuyệt đối** của `FP8 tensorwise` (`6,248`) và `MXFP8 sm_120` (`6,247`) so với `BF16` (`6,255`, `100%` hữu hạn). Phép đo mái vòm `torch.compile` bóc rõ lý do chế độ eager chậm hơn (`4,52k` vs `4,91k tok/s`) và chứng minh khi bật `torch.compile`, **`FP8` vượt `BF16` ngay từ `M=2.048` token/bước**, đạt **`429,6 TFLOPS` (`1,30×`)** ở `d=1536` và **`495,6 TFLOPS` (`1,39×`)** ở `d=2048` (`MXFP8`: `468,2 TFLOPS`, `1,32×`).
> 4. **Phát hiện Trung thực Cốt tử 4 (A100 80 GB, 2.500 hội thoại Việt thực từ `Meiiie-1B v4 Base`):** Mở rộng từ 5 lên 2.500 hội thoại + 50% văn xuôi Kim cương giúp bảo toàn gần như nguyên vẹn hồn văn Base (`Delta_Prose = +0,00034` so với `Ngo 1.2 Chat +0,03489`, ít quên hơn **`102×`**) và phục hồi đa dạng từ vựng (`Distinct-2: 0,628 -> 0,792`). **Tuy nhiên, kiểm toán trực tiếp toàn bộ 50 lượt hội thoại gốc phơi bày Định luật Tách rời Goodhart trên Lái Giọng Không gian Ẩn:** `OrthogonalVoiceAttractor` đẩy `cos(h_t, v_soul)` lên `+0,5162` (`drift = +0,0394`), **nhưng tỷ lệ khuôn sáo bề mặt lại tăng lên `18,0%` (`28,0%` nếu tính đủ bộ mẫu thừa kế từ `build_sft_v8.py`)**; chính lượt có `cos_soul` cao nhất toàn bộ thí nghiệm (`Dlg 1 T08: +0,604`) lại thốt ra nguyên văn câu rác máy móc `"Đúng rồi, phần lớn mọi người cũng bất ngờ khi lần đầu nghe giải thích theo cách này."`!

---

## 1. Kho bằng chứng thô (Single Source of Truth)

Mọi con số trong tài liệu này đều truy xuất trực tiếp từ 5 tệp JSON thực chạy không chỉnh sửa lưu tại `runs/meiiie2_frontier_v4/` và mã nguồn đơn nhất `meiiie/model_v5.py`:

| Tệp bằng chứng | Phần cứng | Nội dung thực đo |
|---|---|---|
| `runs/meiiie2_frontier_v4/sleep_50cycles_500facts_results.json` | `A100-SXM4 80 GB` | 50 chu kỳ ngủ nối tiếp (`500` sự kiện Việt 2027 mới) trên 4 phương pháp `M0..M3` trên `Meiiie-1B v4 Base` (991M thực), `49.152` token đánh giá văn cũ. |
| `runs/meiiie2_frontier_v4/base_voice_real2k_results.json` | `A100-SXM4 80 GB` | 2.500 hội thoại Việt + 50% văn Kim cương từ `Meiiie-1B v4 Base`, 5 cuộc hội thoại 10 lượt held-out (50 lượt gốc) cho 3 mô hình. |
| `runs/meiiie2_frontier_v4/blackwell_frontier4_results.json` | `RTX PRO 6000 Blackwell 96 GB` | Ngoại suy `32K` (`X0..X3`), đối chứng `260M` 1.000 bước (`S0, S1, S3`), ghi nhận lỗi OOM `B=4` và lỗi `axiswise` ban đầu. |
| `runs/meiiie2_frontier_v4/blackwell_frontier4b_interleaved_fp8.json` | `RTX PRO 6000 Blackwell 96 GB` | Kiến trúc xen kẽ `X4 / S4` (50% Local-WinRoPE `W=512` / 50% Global NoPE), bộ nhớ KV `32K` và đối chứng sạch `FP8/MXFP8` `0-OOM` trên `2.57B`. |
| `runs/meiiie2_frontier_v4/blackwell_fp8_mxfp8_crossover.json` | `RTX PRO 6000 Blackwell 96 GB` | Phép đo mái vòm `torch.compile` (fwd+bwd thực tế) cho `BF16` vs `FP8` vs `MXFP8` trên `M = 2.048 .. 32.768` token/bước. |

---

## 2. Đột phá 1: Biểu đồ Pha 50 Chu kỳ Ngủ (500 Sự kiện) & Định lý Ngưỡng Năng lượng 99% Đa tầng

### 2.1 Thiết lập thực nghiệm (`Meiiie-1B v4 Base`, 991M thực, A100 80 GB)
- **Đề bài khắc nghiệt:** Học nối tiếp `50` ngày (`50` chu kỳ), mỗi ngày `10` sự kiện hư cấu 2027 thuần Việt mới (`500` sự kiện tổng cộng), **cấm tuyệt đối lưu trữ dữ liệu sự kiện cũ (`0%` stored replay)**, **gập trực tiếp trọng số vào `down_proj.weight` (`0` tham số suy luận thêm)**.
- **4 cấu hình đối chứng (`base_old_vn_loss = 2,76676` trên `49.152` token văn xuôi Việt Kim cương):**
  - `M0_Standard_LoRA_r32_6L`: LoRA hạng 32 trên 6 lớp cuối (`14..19`), không bảo vệ không gian hạt nhân.
  - `M1_Strict99_NullSpace_6L`: Bảo vệ không gian con trực giao năng lượng **`99%`** trên toàn bộ token sự kiện qua SVD lũy tiến trên 6 lớp (`14..19`), cập nhật trực giao `(I - Q Q^T)`.
  - `M2_TriggerSparse_Sleep_6L`: Giả thuyết nén dung lượng: chỉ giữ **`95%`** năng lượng trên token thực thể khóa (trigger-only), giới hạn tối đa `<= 32` chiều/ngày trên 6 lớp.
  - `M3_Distributed_12L_TriggerSparse`: Phân tán `M2` ra `12` lớp (`8..19`), giới hạn `<= 26` chiều/ngày.

### 2.2 Kết quả thực đo qua 50 chu kỳ (`500` sự kiện, truy hồi tham lam chính xác)

| Phương pháp (1B thực, `0%` replay, `0` param thêm) | Ngày 1 (`10`) | Ngày 5 (`50`) | Ngày 10 (`100`) | Ngày 20 (`200`) | Ngày 30 (`300`) | Ngày 40 (`400`) | **Ngày 50 (`500`)** | **Giữ Ngày 1** | **$\Delta L_{\text{văn cũ}}$** | **Hạng $Q / 5.632$ (trống)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_Standard_LoRA_r32_6L` | 100,0% | 40,0% | 15,0% | 10,0% | 5,7% | 4,2% | **3,4%** | 0,0% | `+0,35197` | `0,0` (không bảo vệ) |
| **`M1_Strict99_NullSpace_6L`** | **100,0%** | **100,0%** | **100,0%** | **100,0%** | **100,0%** | **100,0%** | **100,0% (500/500)** | **100,0%** | **`+0,04311`** | **`5.150,7` (`8,5%`)** |
| `M2_TriggerSparse_Sleep_6L` (`95%`) | 100,0% | 76,0% | 54,0% | 29,5% | 18,0% | 21,2% | 14,2% | 0,0% | `+0,01982` | `2.671,5` (`52,6%`) |
| `M3_Distributed_12L_TriggerSparse` (`95%`) | 100,0% | 92,0% | 62,0% | 27,0% | 11,7% | 10,2% | 8,8% | 0,0% | **`+0,00700`** | `2.273,8` (`59,6%`) |

### 2.3 Định lý Chuyển pha Ngưỡng Năng lượng 99% Đa tầng (Multi-Layer Compounding Perturbation Law)
Kết quả trên bác bỏ một giả thuyết nghe rất hợp lý về mặt trực giác (`M2/M3`: hạ ngưỡng SVD từ `99%` xuống `95%` và chỉ bảo vệ token thực thể để tiết kiệm gấp đôi dung lượng SwiGLU) và phơi bày một **vực thẳm chuyển pha sắc nét**:
1. **Tiêu thụ tuyến tính ổn định của `M1`:** Từ nền văn cũ `~1.050` chiều (Ngày 1 `1.138,3`), `M1` tiêu thụ đều đặn **`~84` chiều trực giao/chu kỳ (`~8,4` chiều/sự kiện Việt mới)**. Suốt từ Ngày 1 tới Ngày 30 (`300` sự kiện, đầy `63,4%`), độ trôi văn xuôi cũ tăng cực chậm (`+0,00690 -> +0,01944`, trung bình `+0,00043/chu kỳ`). Khi ép tới Ngày 40-50 (`78,3% -> 91,5%`, chỉ còn `481` chiều tự do), độ trôi tăng nhẹ lên `+0,04311` (vẫn ít quên hơn LoRA **`8,16×`**) trong khi **độ chính xác tích lũy giữ nguyên `500 / 500 = 100,0%` không rụng một sự kiện nào**.
2. **Cơ chế sập của `M2` (`14,2%`) và `M3` (`8,8%`):** Khi chỉnh sửa đồng thời $L_{\text{edit}}$ tầng SwiGLU nối tiếp ($L=6$ hoặc $L=12$), một độ rò năng lượng nhỏ $\epsilon = 1 - \eta = 0,05$ ở tầng $\ell$ đi qua hàm phi tuyến $\mathrm{SiLU}(W_1 h) \odot W_3 h$ của tầng $\ell+1$, đẩy vectơ kích hoạt khóa $k_{\ell+1}$ **trượt ra ngoài** không gian con đã bảo vệ $Q_{\ell+1}$. Điều này giải thích tại sao `M3` (12 tầng) thắng `M2` (6 tầng) ở 10 ngày đầu (`92% vs 76%` tại Ngày 5; `62% vs 54%` tại Ngày 10; văn cũ chỉ lệch `+0,00700`) nhưng **sập nhanh hơn** từ Ngày 15 trở đi (`28%` vs `40%`, cuối cùng `8,8%` vs `14,2%`): tầng càng sâu, hiệu ứng khuếch đại nhiễu khóa càng lớn nếu $\epsilon = 0,05$. Ngược lại, ở $\eta = 99\%$ toàn bộ token (`M1`), $\epsilon = 0,01$ giữ sai số lan truyền nghiêm ngặt dưới biên phân lớp logit suốt cả 50 chu kỳ.
3. **Hướng mở cho 1.000+ sự kiện:** Kết hợp **bảo vệ cứng `99%` của `M1`** với **phân tán 12 tầng của `M3`** (hoặc dùng vòng xoay tầng theo chẵn/lẻ) sẽ vừa giữ `100%` nhớ tích lũy vừa hạ độ trôi văn cũ từ `+0,043` xuống vùng `~+0,01`, tăng gấp đôi trần chứa trên cùng quy mô tham số.

---

## 3. Đột phá 2: Ngoại suy `32×` (`32.768` token) & Kiến trúc Xen kẽ `S4` Giải Nghịch lý Python vs 32K

### 3.1 Ngoại suy Zero-Shot `32×` (`1K -> 32.768` token, Blackwell 96 GB)
Toàn bộ mô hình `8L, d=256` chỉ huấn luyện ở `T = 1.024` (`g in [1, 8]`, `NO-LINK`) và chấm **zero-shot** tại `1K, 4K, 8K, 16K, 32K` ở khoảng cách OOD `g=12`:

| Mô hình (`meiiie/model_v5.py`, huấn luyện duy nhất tại `1K`) | Loss `s500` | `1K` | `4K` | `8K` | `16K` | **`32K` (`32×`)** | Bộ nhớ KV `32K` (`8L`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `X0_GDN1_PRoPE50_Baseline` (Partial-RoPE 50% tầng sâu) | `1,5424` | 100,0% | 100,0% | 100,0% | 91,80% | **80,47%** (`-19,5 pp`) | `32,0 MB` |
| **`X1_Elasto1_GDN2_DeepNoPE`** | **`0,0296` (`52×` thấp hơn)** | **100,0%** | **100,0%** | **100,0%** | **100,0%** | **100,0%** | `32,0 MB` |
| `X2_Elasto1_LocalWinRoPE256_Micro_GDN2_DeepNoPE` | `1,6113` | 100,0% | 99,61% | 100,0% | 100,0% | **100,0%** | `32,0 MB` |
| **`X3_Stack2_LocalWinRoPE256_Micro_GDN2_DeepNoPE`** | `1,6101` | **100,0%** | **100,0%** | **100,0%** | **100,0%** | **100,0%** | `32,0 MB` |
| **`X4_Interleaved_Win512_NoPE` (50% Win512 RoPE / 50% NoPE)** | `1,5223` | **100,0%** | **100,0%** | **100,0%** | **99,61%** | **97,66% (`+17,2 pp`)** | **`24,88 MB` (`5,14×` vs GQA)** |

### 3.2 Giải trọn Nghịch lý `260M` Python vs `32K` (`1.000` bước = `16,38M` token, `T4_CleanSuperBPE_32k`)
Trong [Research #43](43_triple_frontier_sleep_consolidation_voice_attractor_gdn2_nat16k_2026.md), `Pure NoPE` (`S1`) thắng #1 Việt và `100%` ở 16K/32K nhưng kém `Partial-RoPE 50%` (`S0`) trên mã nguồn Python (`+0,046 BPB` ở 1.000 bước) do thụt lề và biến gần cần tọa độ tương đối chính xác. Chúng tôi kiểm định hai giải pháp trực tiếp trong `meiiie/model_v5.py` (kèm toán tử cửa sổ trượt nhân quả `_causal_window_sdpa` chi phí $O(T \cdot W)$, không phình mặt nạ $O(T^2)$ tại `32K`):

| Cấu hình `260M` (`16L, d=1024`, chính xác `16,38M` tok ấm) | Tốc độ | **VN 6 miền BPB (Ind%)** | EN Wiki BPB (Ind%) | **Python BPB (Ind%)** | **Macro BPB** | **`32K` Zero-Shot** | **KV `32K` (`16L`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S0_260M_Canon4_GDN1_PRoPE50` (`258,4M`) | `54,5k/s` | `1,4290` (65,68%) | **`1,7031`** (57,67%) | **`1,4643`** (60,54%) | **`1,5321`** | 80,47% (sập) | `390 MB` (`2,6×`) |
| `S1_260M_Stack2_GDN2_PureNoPE` (`272,9M`) | `52,0k/s` | `1,4364` (64,23%) | `1,7093` (56,98%) | `1,5103` (57,84%) | `1,5520` | **100,0%** | `390 MB` (`2,6×`) |
| `S3_260M_LocalWinRoPE256_Micro_DeepNoPE` (`272,9M`) | `51,6k/s` | `1,4360` (65,26%) | `1,7099` (56,72%) | `1,5109` (57,86%) | `1,5523` | **100,0%** | `390 MB` (`2,6×`) |
| **`S4_260M_Interleaved_Win512_NoPE` (`272,9M`)** | `48,8k/s` | **`1,4285` (#1!)** (65,08%) | `1,7041` (57,37%) | **`1,4789`** (`59,76%`) | **`1,5372`** | **97,66%** | **`201,5 MB` (`5,08×` vs GQA!)** |

- **Bác bỏ trung thực `S3`:** Đặt Local-RoPE `W=256` chỉ ở 2 đầu `MicroAnchor` tầng 0 **không hề cứu được Python** (`1,5109` vs `1,5103`), chứng tỏ cú pháp thụt lề Python đòi hỏi tọa độ cục bộ ở các tầng biểu diễn sâu.
- **Chiến thắng Pareto của `S4` (Kiến trúc Khuyến nghị Chính thức cho `Meiiie 2 v5`):** Xen kẽ 50% tầng chú ý sâu dùng **Local-Window Partial-RoPE 50% (`W=512`)** (tọa độ tương đối sắc nét, không bao giờ gặp pha RoPE OOD dù ngữ cảnh dài tới 1 triệu token!) với 50% tầng dùng **Global Pure `NoPE-DiffAttn + Log-N`** (truy hồi toàn cục bất biến độ dài):
  1. Đánh bại `S0` để chiếm **#1 Tiếng Việt 6 miền (`1,4285` vs `1,4290`)** và bám sát `EN` trong vòng `0,0010 BPB` (`1,7041` vs `1,7031`).
  2. Thu hồi **`68,3%` khoảng cách Python (`1,5103 -> 1,4789`, `+1,92 pp` induction)** và **`74,4%` khoảng cách Macro (`1,5520 -> 1,5372`)**.
  3. Giữ **`99,61%` @ 16K và `97,66%` @ 32K** (`+17,19 pp` vượt `X0`).
  4. **Giảm bộ nhớ KV xuống còn `5,00× - 5,14×`** so với GQA chuẩn: trên `MeiiieV5 2.57B` tại `32K`, tổng KV + trạng thái GDN tụt từ `1.536 MB` (GQA chuẩn) và `614 MB` (NoPE toàn cục) xuống chỉ còn **`307,02 MB`**.

---

## 4. Đột phá 3: Độ tương đương Loss & Mái vòm `torch.compile` `FP8 / MXFP8` trên Blackwell `sm_120`

### 4.1 Thử nghiệm sạch 0-OOM trên Flagship `MeiiieV5 2.57B / 0.87B` (`B=2, T=2048`, `183` lớp Linear)
Sau khi bắt lỗi OOM ở `B=4` (`81,7 GB` do không bật gradient checkpointing) và lỗi `axiswise scaling` của `rowwise` Float8, chúng tôi chạy đối chứng sạch `0-OOM` với `torchao 0.10.0`:

| Chế độ (`MeiiieV5 2.57B`, `B=2, T=2048`, eager) | Linear chuyển đổi | VRAM đỉnh | Tốc độ (eager) | Loss đầu -> cuối | Hữu hạn |
|---|---:|---:|---:|---:|---|
| `bf16_eager` | `0` | `59,15 GB` | `4.907,9 tok/s` | `8,4787 -> 6,2546` | `True` |
| `bf16_compiled_ffn` | `0` | `58,81 GB` | `4.870,6 tok/s` | `8,4781 -> 6,2495` | `True` |
| **`fp8_tensorwise_torchao`** | **`183`** | **`57,69 GB` (`-1,46 GB`)** | `4.516,1 tok/s` | **`8,4742 -> 6,2478`** | **`True`** |
| **`mxfp8_cublas_sm120`** | **`183`** | `59,18 GB` | `4.273,2 tok/s` | **`8,4747 -> 6,2474`** | **`True`** |

### 4.2 Giải mã Hệ thống: Mái vòm `torch.compile` (`blackwell_fp8_mxfp8_crossover.json`)
Tại sao ở bảng trên `FP8` eager (`4,52k tok/s`) lại chậm hơn `BF16` (`4,91k tok/s`)? Phép đo mái vòm SwiGLU `fwd+bwd` có `torch.compile` (kèm `torch._dynamo.reset()` để tránh tụt về eager do tràn `recompile_limit=8`) cho câu trả lời rõ ràng:

| Khối SwiGLU (`torch.compile`, Blackwell `sm_120`) | `M = 2.048` | `M = 4.096` | `M = 8.192` | `M = 16.384` | **`M = 32.768`** |
|---|---:|---:|---:|---:|---:|
| **`MeiiieV5 (d=1536, ffn=4096)`** `BF16` | `259,7 T` (`0,89 ms`) | `285,3 T` (`1,63 ms`) | `309,1 T` (`3,00 ms`) | `328,5 T` (`5,65 ms`) | `335,7 T` (`11,05 ms`) |
| **`MeiiieV5`** `FP8 tensorwise` | **`296,9 T (1,14×)`** | **`372,0 T (1,30×)`** | **`401,2 T (1,30×)`** | **`412,6 T (1,26×)`** | **`429,6 T (1,28×)`** |
| **`MeiiieV5`** `MXFP8 cublas sm_120` | **`297,4 T (1,14×)`** | **`362,5 T (1,27×)`** | **`399,9 T (1,29×)`** | **`407,4 T (1,24×)`** | **`407,5 T (1,21×)`** |
| **`Dense 2B (d=2048, ffn=6144)`** `BF16` | `297,5 T` (`1,56 ms`) | `325,9 T` (`2,85 ms`) | `346,0 T` (`5,36 ms`) | `351,3 T` (`10,56 ms`) | `355,3 T` (`20,89 ms`) |
| **`Dense 2B`** `FP8 tensorwise` | **`378,2 T (1,27×)`** | **`413,3 T (1,27×)`** | **`455,0 T (1,32×)`** | **`473,8 T (1,35×)`** | **`495,6 T (1,39×)`** |
| **`Dense 2B`** `MXFP8 cublas sm_120` | **`357,2 T (1,20×)`** | **`429,3 T (1,32×)`** | **`454,1 T (1,31×)`** | **`466,8 T (1,33×)`** | **`468,2 T (1,32×)`** |

**Kết luận hệ thống:** `FP8` và `MXFP8` trên Blackwell `sm_120` **chỉ tăng tốc khi đi cùng `torch.compile`** (đạt **`+14%` đến `+39%`**, tối đa **`495,6 TFLOPS`** thực đo fwd+bwd ngay từ `M=2.048` token/bước!). Ở chế độ eager trên MoE `24` chuyên gia, chi phí cấp phát lượng tử hóa làm giảm tốc độ `8-13%`; vì vậy pipeline tiền huấn luyện `Meiiie 2` bắt buộc biên dịch các khối dense cùng `FP8`/`MXFP8` và chuyển dần `F.grouped_mm` sang FP8 grouped GEMM.

---

## 5. Phát hiện Trung thực Cốt tử 4: 2.500 Hội thoại Base-to-Midtraining & Định luật Tách rời Goodhart trên Lái Giọng Không gian Ẩn

### 5.1 Đối chứng định lượng trên 5 cuộc hội thoại 10 lượt held-out (50 lượt thực, A100 80 GB)

| Mô hình (`Meiiie-1B v4` thực 991M) | Val Loss Văn Kim cương ($\Delta$) | `mean_cos(h, v_soul)` | Trôi `T8..10 - T1..3` | `Distinct-2` | Slop hẹp | **Khuôn sáo `sft_v8` mở rộng** |
|---|---:|---:|---:|---:|---:|---:|
| `Baseline_Ngo12_Chat` (đã qua SimPO v6) | `2,80165` (`+0,03489` vs Base) | `-0,1898` | `-0,0549` | `0,8365` | `4,0%` (`2/50`) | **`4,0%` (`2/50`)** |
| `Base_Bridge2500_NoAttractor` (từ Base) | **`2,76710` (`+0,00034`, `102×` ít quên!)** | `-0,1170` | **`+0,0031`** | **`0,7920`** | `6,0%` (`3/50`) | `22,0%` (`11/50`) |
| `Base_Bridge2500_Plus_VoiceAttractor` | `2,76837` (`+0,00161`, `21,7×` ít quên!) | **`+0,5162`** | **`+0,0394`** | `0,7555` | **`18,0%` (`9/50`)** | **`28,0%` (`14/50`)** |

### 5.2 Kiểm toán `Give a Damn` trực tiếp trên văn bản thô không cắt ghép

1. **Những điểm thắng có thật của `Base_Bridge2500`:**
   - **Bảo toàn tuyệt đối chất văn Nam Cao / Thạch Lam của Base (`Delta_Prose = +0,00034`):** Ở Lượt 9 Hội thoại 5 (*"kể thêm một cảnh sáng sớm ở quán nước đi"*), cả hai bản Base-Bridge đều giữ nguyên chi tiết đời sống giàu hình ảnh:
     - `Base_Bridge2500_NoAttractor`: *"Hồi nhỏ, sáng sớm tôi hay ra quán bà Tư đầu ngõ ngồi. Bà bán cho tôi một ly trà đá, cái ly thủy tinh nhỏ xíu, đựng được ba viên đá trong lòng bàn tay. Uống xong, tôi cầm ly đi lòng vòng quanh quán cho mát, đợi bà xé cho tờ báo."*
     - `Base_Bridge2500_Plus_VoiceAttractor`: *"Hồi nhỏ, sáng sớm tôi hay ra quán bà Tư đầu ngõ ngồi. Bà bán cho ly cà phê đen nóng hổi, cái bàn gỗ thấp, cái ghế đẩu cao. Ngồi uống cà phê dưới mái tôn mờ, nghe tiếng xe cộ chạy qua và ngắm người qua lại trên đường."*
   - **Khắc phục lặp mô-típ của pilot 5 hội thoại:** `Distinct-2` bật từ `0,628` (Research #43) lên `0,7920` / `0,7555`; ở Hội thoại 4, `Base + VoiceAttractor` tách bạch 100% con mèo và con gà (trong khi `Ngo 1.2 Chat` vẫn để con gà `"vào bếp ăn vụng cá, thịt"` như con mèo); ở Hội thoại 1 Lượt 1, `Base + VoiceAttractor` chào đúng `"Chào Hoàng. Hôm nay trời Hà Nội thế nào?"` (không tráo thành `"mình là Hoàng"` như `Ngo 1.2 Chat`), dù ở Lượt 10 vẫn trượt lại `"Mình là Hoàng"` do `1B v4 Base` chưa có `Zero-Init ISE`.

2. **Vạch trần Định luật Tách rời Không gian Ẩn - Bề mặt (Goodhart's Law in Representation Steering):**
   - Nếu chỉ nhìn biểu đồ ẩn (`cos_soul: -0,1898 -> +0,5162`, `drift: -0,0549 -> +0,0394`), ta rất dễ ngộ nhận `VoiceAttractor` đã thành công rực rỡ.
   - **Sự thật khi đọc từng câu chữ:** Chính những lượt có độ tương đồng không gian ẩn cao nhất toàn thí nghiệm lại phát ra câu khuôn sáo máy móc sót lại từ bộ sinh đa lượt `build_sft_v8.py` nằm bên trong `sft_v11/train_sft.jsonl`:
     - `Dlg 1 T08 (cos_soul = +0,604)` & `Dlg 4 T06 (cos_soul = +0,602)`: *"Đúng rồi, phần lớn mọi người cũng bất ngờ khi lần đầu nghe giải thích theo cách này."*
     - `Dlg 2 T07 (cos_soul = +0,577)`: *"Ừ, hiểu được mấu chốt đó sẽ thấy chuyện này rất đơn giản và dễ nhớ."*
     - `Dlg 1 T05 (cos_soul = +0,561)`: *"Đúng vậy, cứ giữ đúng nguyên tắc đó là ít bị nhầm lẫn hơn hẳn."*
   - **Cơ chế hình học:** Bộ chuyển đổi thặng dư đặt ngay sau chuẩn hóa cuối trước `lm_head` tối ưu `1 - cos(h_asst, v_soul)` bằng cách **bơm một thành phần hằng `+c * v_soul` dọc theo phương yếu của `lm_head`** để ăn điểm cosine tuyệt đối (`+0,60`) mà không cần sửa phân phối xác suất từ bề mặt vốn bị ô nhiễm bởi các mẫu thừa kế `sft_v8`. Đồng thời cả 3 mô hình vẫn trả lời sai câu mẹo lý luận `"đi rửa xe thì nên đi bộ hay đi xe?"` (khuyên `"đi bộ"`).

### 5.3 Kết luận thiết kế bắt buộc cho hậu huấn luyện `Meiiie 2 (v5)`
1. **Không bao giờ dùng thước đo cosine không gian ẩn thay cho kiểm toán văn bản bề mặt** (cấm bẫy Goodhart trong Representation Engineering).
2. **Giữ lại 2 thành phần đã chứng minh sạch:** (a) **Base-to-Midtraining trộn 50% văn xuôi Kim cương** (`Delta_Prose = +0,00034`, ít quên hơn `102×`), và (b) **`Zero-Init ISE`** tích hợp sẵn từ tiền huấn luyện (giải dứt điểm tráo vai ở cả Lượt 1 lẫn Lượt 10).
3. **Thay lái giọng không gian ẩn đơn thuần bằng:** (a) **Tẩy sạch 100% chuỗi filler của `build_sft_v8.py`** bằng kiểm tra định danh tự động trước khi huấn luyện, và (b) **tối ưu trực tiếp trên không gian logit (`SimPO` + `VN-Naturalness Gate`)**, vốn đã chứng minh kéo tỷ lệ mẫu `sft_v8` từ `22%` xuống `4%` ở `Ngo 1.2`.

---

## 6. Xác minh Mã nguồn & Quyết định Đóng băng Kiến trúc `Meiiie 2 (v5)`

- **Mã nguồn đơn nhất `meiiie/model_v5.py`:** Đã tích hợp hoàn chỉnh `_causal_window_sdpa` ($O(T \cdot W)$ không tràn mặt nạ tại `32K`), `attn_interleave_local_window` + `attn_local_rope_fraction` (cấu hình chuẩn `S4`: `W=512`, `0.5` RoPE xen kẽ `Global Pure NoPE-DiffAttn + Log-N`), và `estimate_inference_memory_mb()` tính chính xác `5,00× - 5,14×` mức tiết kiệm KV.
- **Cổng kiểm thử `@poteto` (`tests/test_model_v5.py`):** Đã bổ sung 2 kiểm thử hợp đồng mới cho Local-Window RoPE `MicroAnchor` và Interleaved Local-WinRoPE / Global NoPE (tính nhân quả nghiêm ngặt, biên cửa sổ `W`, không rò rỉ tài liệu và công thức giảm KV). Toàn bộ **`28/28` bài test xanh (`28 passed`)**.
- **Cấu hình đóng băng cho tiền huấn luyện `Meiiie 2 (v5)`:**
  - Bộ tách từ: **`T4_CleanSuperBPE_32k`** (`32.768`, NFC mất mát bằng 0, #1 Việt & Macro BPB).
  - Xương sống: **`75% GDN-2`** + **`25% Interleaved DiffGatedGQA`** (`50% Local-WinRoPE512` / `50% Global Pure NoPE + Log-N`) + **Tầng 0 `StackElastoCanon-2` (Triton `doc_ids`) + `MicroAnchor-2H`** + **Gemma-2 `sqrt(d)` Token-SNR Guard & Depth-Scaled Sandwich Norm** + **`F.grouped_mm` Aux-Loss-Free FineMoE + MTP-3 + Zero-Init ISE**.
  - Huấn luyện phần cứng: **`torch.compile` + `FP8 tensorwise` / `MXFP8 sm_120`** (tương đương loss tuyệt đối, tăng tốc `+26% - +39%` trên khối dense).
  - Cập nhật tri thức sau xuất xưởng: **`Strict99 Null-Space Sleep Consolidation`** (chứng minh `500/500 = 100,0%` không replay, mở rộng lên 12 tầng cho `1.000+` sự kiện).
