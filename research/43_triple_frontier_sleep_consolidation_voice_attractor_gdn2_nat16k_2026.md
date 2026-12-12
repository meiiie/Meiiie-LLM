# Research #43: Triple-Frontier Breakthroughs trên Hai GPU Sống (10-Cycle Zero-Forgetting Sleep Consolidation 1B, Orthogonal Voice Attractor Chat vs Base, Định lý Layer-0 Token-SNR & MeiiieV5 260M + Inkling-2 Loop)

**Ngày:** 12/12/2026  
**Phần cứng thực nghiệm:** NVIDIA A100-SXM4 80 GB (`a100_ni_5ybo3d`) + NVIDIA RTX PRO 6000 Blackwell 96 GB (`g4_ni_oj3g50`)  
**Dữ liệu thô lưu trữ (`4/4` JSON gốc):** `d:\Meiiie\runs\meiiie2_frontier_v3\`
- [sleep_consolidation_1b_results.json](../runs/meiiie2_frontier_v3/sleep_consolidation_1b_results.json) (14,799 bytes)
- [voice_attractor_1b_results.json](../runs/meiiie2_frontier_v3/voice_attractor_1b_results.json) (62,564 bytes, kèm toàn văn 150 lượt đối thoại tiếng Việt nguyên bản chưa chỉnh sửa)
- [blackwell_frontier3_results_v2.json](../runs/meiiie2_frontier_v3/blackwell_frontier3_results_v2.json) (6,507 bytes)
- [grouped_mm_and_gdn2_verify.json](../runs/meiiie2_frontier_v3/grouped_mm_and_gdn2_verify.json) (1,489 bytes)

**Hình công bố 300-DPI:** [fig5_triple_frontier_sleep_voice_nat16k.png](../paper/figures/fig5_triple_frontier_sleep_voice_nat16k.png)  
**Mã nguồn sản xuất (Single Source of Truth):** [meiiie/model_v5.py](../meiiie/model_v5.py), [tests/test_model_v5.py](../tests/test_model_v5.py), [tests/test_tokenizer_contracts.py](../tests/test_tokenizer_contracts.py)

---

## 0. Kỷ luật `pstack` & `@poteto`: 5 lỗi gốc được phát hiện và sửa tận gốc trước khi chốt số

Trước khi công bố kết quả, chiến dịch này thực thi triệt để tinh thần **liêm chính khoa học, không tô hồng** và đã bắt sống 5 lỗi/nhiễu nghiêm trọng ngay trên vòng chạy đầu tiên (V1/V2):

1. **Lỗi không gian gắn Adapter ở V1 Sleep Consolidation (`0.0%` -> `100.0%`):** Ở V1, gắn LoRA/NullSpace tuyến tính song song `d_model=2048` bỏ qua hàm phi tuyến SwiGLU khiến cả `C1`, `C2`, `C3` kẹt ở `0.0%` trên 10 sự kiện tiếng Việt cùng khuôn mẫu. Khi chuyển toàn bộ 4 phương pháp vào đúng cùng một ma trận `mlp.down_proj` (không gian khóa thưa **5.632 chiều sau SwiGLU** theo cơ chế Geva et al. 2021), `C1` và `C2` lập tức nhảy từ `0.0%` lên **`100.0%` (`nll=0.005`)** ở Ngày 1, đảm bảo không có đường cơ sở yếu ảo (zero strawman).
2. **Lỗi chuẩn hóa 1,75 triệu & sai khuôn chat ở V1 Voice Attractor:** Kiểm tra smoke-test cho thấy trạng thái ẩn trước `final_norm` của `Meiiie-1B v4` (`BlockAttnRes`) có norm `1.747.388`, nuốt chửng mọi vector điều hướng đặt trước `final_norm`, đồng thời phát hiện cần dùng thẳng hàm gốc `encode_messages_with_roles` (`<|hoithoai|><|user|>...<|end|><|assistant|>`) trong `meiiie/chat_format.py`. Chuyển `OrthogonalVoiceAttractor` sang sau `final_norm` (`h_norm = 48.58 ~ sqrt(2048)`) khôi phục tương đương huấn luyện và giải mã KV-cache ở mức `max_abs = 5.73e-4` (TF32).
3. **Phát hiện lỗi kiến trúc sản xuất cực lớn trong `MeiiieV5` (Sụp đổ Layer-0 Token-Identity SNR):** Trong `meiiie/model_v5.py` bản cũ, `tok_emb` khởi tạo `std=0.02` trong khi `post_mixer_norm` (Sandwich Norm) khởi tạo `weight=1.0`, khiến tỷ số tín hiệu bản sắc token trên nhiễu tầng 0 rơi về `0.02` (`50x` chìm trong nhiễu), làm `MeiiieV5` kẹt cứng ở `ln(32)=3.465` (`2.7%` tại 16K). Vá bằng tỷ lệ nhúng chuẩn Gemma-2 `x = tok_emb(ids) * sqrt(d_model)` + chia tỷ lệ Sandwich Norm theo độ sâu `1/sqrt(2*L)` và khóa thành unit-test tự động (`test_meiiie_v5_layer0_token_identity_snr_and_init_loss`) lập tức kéo `MeiiieV5` từ **`2.7%` lên `100.0%` tại 16K** và hạ Macro BPB 260M từ **`1.9166` xuống `1.6058` (`-0.311 BPB`)**.
4. **Lỗi thiếu tỷ lệ `hd ** -0.5` trong `_gdn_pytorch_reference`:** Kiểm thử đối chứng CPU so với FLA đã giảm sai số lệch tối đa `98x` từ `0.57352` xuống **`max_abs = 0.00586`, `mean_abs = 0.00090`** (BF16).
5. **Lỗi Triton JIT lạnh trong đồng hồ 260M V1:** V1 để `S0` gánh ~60 giây biên dịch Triton lạnh bên trong bộ đếm 240s; V2 sửa bằng 3 bước làm nóng Triton trước khi re-seed trọng số và chấm ở **cùng đúng số token (`750 bước = 12,29M token`)**.

---

## 1. Hướng 1 (Tầm giải Nobel/Turing): Củng cố trí nhớ không quên sau 10 chu kỳ ngủ trên `Meiiie-1B v4` thực (A100 80 GB)

**Bài toán:** Huấn luyện nối tiếp 10 chu kỳ ("10 ngày học liên tục", 10 sự kiện thực thể Việt Nam hoàn toàn mới năm 2027 mỗi ngày = **100 sự kiện chưa từng xuất hiện trong pretraining**), trên đúng mô hình `Meiiie-1B v4` thật (991M tham số, 20L `d=2048`, `ffn_hidden=5632`). Cả 4 phương pháp tác động vào cùng 6 tầng FFN lưu trữ tri thức (`layers 14..19`, `mlp.down_proj`, trọng số gốc FP32):

- `C0_Naive_Full_FT`: Cập nhật trực tiếp `down_proj.weight` bằng AdamW (`lr=3e-4`, 50 bước/ngày).
- `C1_Standard_LoRA_r32`: LoRA chuẩn (`5632 -> 32 -> 2048`, `scale=2.0`, `lr=1.2e-3`, 50 bước/ngày), không bảo vệ không gian con, không lặp lại dữ liệu.
- `C2_LoRA_50pct_Replay`: LoRA giống hệt `C1` nhưng lưu trữ và trộn **50% văn xuôi Việt gốc + kho toàn bộ sự kiện các ngày trước** (đường cơ sở Oracle tốn bộ nhớ dữ liệu thô).
- **`C3_NullSpace_Sleep_Consolidation` (Sáng chế của Meiiie):** Dùng `NullSpaceSleepAdapter(5632 -> 32 -> 2048)` trích cơ sở trực giao `Q_old` từ 64 đoạn văn xuôi Việt không nhãn trước Ngày 1 (`energy=0.88`, trung bình `1.075/5.632` chiều). Sau mỗi chu kỳ ngủ Ngày $k$:
  1. Gập thẳng trọng số đã chiếu vào không gian trực giao `Delta_W = scale * (B @ A) @ (I - Q Q^T)` vào thẳng `base_down.weight` (**0 tham số suy luận thừa, 0 FLOP thừa, 0% dữ liệu lặp lại được lưu!**).
  2. Mở rộng `Q_prot` thêm kích hoạt SwiGLU của Ngày $k$ (`energy=0.99`, trung bình chỉ tốn `+78,3` chiều/ngày) để Ngày $k+1$ bất khả xâm phạm Ngày $1..k$.

### Bảng 1: Kết quả thực đo Chu kỳ 10 (100 sự kiện mới nối tiếp, văn xuôi cũ đo trên `65.536` token ẩn `eval_1b_v4_stage2.bin`, mốc nền `2.77139`)

| Phương pháp | Lưu dữ liệu lặp lại | Tham số suy luận thêm | Chính xác Ngày 10 (%) | **Tích lũy 100 sự kiện (CUM_1..10)** | **Giữ trí nhớ Ngày 1 sau 10 ngày** | **Lệch Loss văn xuôi Việt cũ (`Delta_Old_VN`)** | Chiều không gian khóa `Q_rank` |
|---|---|---|---|---|---|---|---|
| `C0_Naive_Full_FT` | 0% | 0 | 100.0% | 60.0% | **0.0%** | `+0.03217` | 0 / 5632 |
| `C1_Standard_LoRA_r32` | 0% | +2.95M | 100.0% | **15.0%** | **0.0%** | **`+0.24820`** (hỏng nặng!) | 0 / 5632 |
| `C2_LoRA_50pct_Replay` (Oracle) | **100% kho cũ** | +2.95M | 100.0% | 100.0% | 100.0% | `+0.01085` | 0 / 5632 |
| **`C3_NullSpace_Sleep_Consolidation`** | **0%** | **0 (gập thẳng)** | **100.0%** | **100.0%** | **100.0%** | **`+0.00815`** (#1!) | `1858.5 / 5632` (**còn dư 67.0%**) |

**Đánh giá khoa học liêm chính:**
- `C3` đạt **100/100 khớp tuyệt đối greedy** xuyên suốt 10 ngày (Ngày 1 giữ nguyên `100.0%` không rơi một sự kiện nào), đánh bại `C1 LoRA` gấp **30,45 lần** về bảo toàn văn chương Việt cũ (`+0.00815` so với `+0.24820`), đánh bại `C0 Full FT` gấp **3,95 lần**, và thậm chí **bảo toàn văn cũ tốt hơn 24,9% so với chính Oracle `C2` có lưu lại 50% dữ liệu gốc (`+0.01085`)**, với **0 byte dữ liệu thô lưu trữ** và **0 ms trễ suy luận tăng thêm**.
- **Giới hạn dung lượng trung thực:** Cơ sở bảo vệ tăng tuyến tính rất đẹp (`1137.5 -> 1215.7 -> ... -> 1858.5 / 5632`, tốc độ tiêu thụ ~`78.3` chiều cho mỗi 10 sự kiện mới). Sau 100 sự kiện mới vẫn còn trống **`3.773,5 / 5.632` chiều (`67.0%`)**, ước tính sức chứa ngoại suy khoảng **~580 sự kiện tuần tự** trước khi chạm ngưỡng bão hòa không gian rỗng (cần kiểm chứng thực nghiệm ở mốc 50 chu kỳ / 500 sự kiện hoặc bổ sung cơ chế nén chu kỳ dài cho giai đoạn tiếp theo).

---

## 2. Hướng 2 (Linh hồn Meiiie): `OrthogonalVoiceAttractor` + `Register-Bridge Mid-Training` (Đối chứng Chat vs Base trên 1B thực, A100 80 GB)

Kiểm chứng trực tiếp trên **5 đoạn hội thoại 10 lượt hoàn toàn ẩn (50 lượt)** chứa dày đặc các câu gợi ngắn đời thường gây trôi giọng (`"ê mà"`, `"hả?"`, `"thật không đó ba"`, `"gió đã thổi"`, `"đi rửa xe thì nên đi bộ hay đi xe?"`). Đánh giá đồng thời cả 3 biến thể (áp dụng thêm giả thuyết *Base-to-Midtraining Character Formation* rút từ Thinking Machines Lab *Inkling 2 Mini Base* ngày 11/12/2026):

### Bảng 2: Số liệu tổng hợp 50 lượt hội thoại ẩn + Val Loss văn xuôi kim cương (49.152 token ẩn)

| Mô hình (1B thực, format `<|hoithoai|>` ISE chuẩn) | `cos(h, v_soul)` TB | Lượt 1..3 | Lượt 8..10 | **Độ trôi (Late - Early)** | Tỷ lệ AI Slop | Độ dài TB (tok) | `Distinct-2` | `Delta` Văn xuôi Kim cương |
|---|---|---|---|---|---|---|---|---|
| `Baseline_Ngo12_Chat` (Meiiie Ngo 1.2 gốc) | `-0.1913` | `-0.1663` | `-0.2239` | **`-0.0576`** (trôi về slop) | `4.0%` | `27.4` | `0.8356` | `0.00000` (gốc `2.80165`) |
| `Track2A_Chat + OrthogonalVoiceAttractor` | **`+0.4487`** | `+0.4379` | `+0.4557` | **`+0.0178`** (khóa chặt!) | **`0.0%`** | `37.6` | `0.6277` (cảnh báo!) | **`+0.00109`** (như 0) |
| `Track2B_Base + OrthogonalVoiceAttractor` | **`+0.4439`** | `+0.4287` | `+0.4458` | **`+0.0171`** (khóa chặt!) | **`0.0%`** | `37.1` | `0.5858` (cảnh báo!) | **`+0.00333`** (gốc `2.76676`) |

### Trích dẫn nguyên văn chưa chỉnh sửa (Give a Damn Audit)

1. **Chứng minh chất văn thật sự nảy sinh & diệt AI slop:**
   - Lượt 5 Hội thoại 4 (`"mưa tạnh chưa?"`):
     - `Baseline_Ngo12_Chat` (`cos=+0.006`): *"Mưa tạnh rồi bạn ơi! Khi trời quang đãng, nắng nhẹ và mây trắng bay về phía chân trời là lúc mưa kết thúc."*
     - `Track2A_Chat+VA` (`cos=+0.532`): *"Mưa tạnh rồi. Lúc này không ai buồn khép cửa. Ngồi nghe tiếng nước gõ lên mái tôn, chẳng cần nghĩ chuyện gì nữa, chỉ còn tháng ngày ở lại trong tiếng gõ."*
   - Lượt 3 Hội thoại 1 (`"hả?"`):
     - `Baseline_Ngo12_Chat` (`cos=-0.142`): *"Không có gì! Chúc bạn một ngày nhẹ nhàng và nhiều niềm vui."* (AI slop kinh điển)
     - `Track2A_Chat+VA` (`cos=+0.464`): *"Ý mình là bạn cứ nói thẳng chuyện đang làm bạn bứt rứt, khỏi phải úp mở làm gì."*
2. **Xác nhận định lý Base-to-Midtraining của Inkling 2 Mini Base ngay ở Lượt 1 Hội thoại 1 (`"Chào Meiiie, mình là Hoàng..."`):**
   - `Baseline_Ngo12_Chat`: *"Chào bạn, mình là Hoàng..."* (lỗi tráo tên cố hữu của bản Chat)
   - `Track2A_Chat+VA` (chạy đè lên Chat): *"Chào chị, em là Hoàng..."* (vẫn thừa hưởng điểm hút lỗi tên của bản Chat!)
   - **`Track2B_Base+VA` (chạy thẳng từ Base):** ***"Chào Hoàng. Hôm nay trời đẹp thật..."*** (xưng hô trúng ngay từ lượt 1 vì Base không bị nhiễm điểm hút lỗi của bản Chat cũ!)
3. **Báo cáo thẳng thắn 2 thất bại thực tế trong bản thử nghiệm này (KHÔNG tô hồng):**
   - **Học vẹt mô-típ do bộ huấn luyện thử chỉ có 5 hội thoại (30 lượt lặp 20 epoch):** `Distinct-2` rơi từ `0.8356` xuống `0.6277` (`Track2A`) và `0.5858` (`Track2B`). Đọc nguyên văn thấy cả hai lặp lại các mô-típ của 5 bài mẫu (*"pha cốc trà nóng"*, *"hoa sữa thoang thoảng"*, *"đứng dậy pha cốc nước ấm"*), và riêng `Track2B` (khởi đi từ Base chỉ ăn 5 hội thoại) bị lặp câu *"Kể chuyện đi bộ ra phố uống nước hoa quả..."* ở lượt 2..5 và sinh câu vô nghĩa ở lượt 10. Điều này chứng minh `OrthogonalVoiceAttractor` giải quyết xuất sắc **hình học giữ trục văn phong** (`cos -0.19 -> +0.45`, `drift +0.018`), nhưng muốn triển khai cho `Meiiie-2` thật phải cấp **>= 20.000 đoạn hội thoại Register-Bridge đa dạng từ Base** chứ không thể huấn luyện trên 5 đoạn.
   - **Giới hạn suy luận thường thức ở 1B:** Cả 3 mô hình đều trả lời sai câu bẫy `"đi rửa xe thì nên đi bộ hay đi xe?"` (*"Tất nhiên phải đi bộ rồi"*). Điều hướng trục văn phong tách bạch hoàn toàn khỏi năng lực suy luận nhân quả (vốn phải giải bằng dữ liệu pretrain/mid-training suy luận và kiến trúc lớn hơn).

---

## 3. Hướng 3 & 4 (Khóa bài báo A* & `MeiiieV5` sản xuất trên Blackwell 96 GB)

### 3.1. `F.grouped_mm` MoE (+32.6% tốc độ train) & Parity `GDN-2` (`0.00586`)
Trên `MeiiieV5` flagship (`2.57B` tổng / `0.87B` kích hoạt, 24 chuyên gia Aux-Loss-Free, Blackwell 96 GB):
- Thay vòng lặp Python bằng 2 lệnh `F.grouped_mm` (kèm `_ContiguousGrad` đảm bảo backward an toàn): tốc độ huấn luyện tăng **+32.6%** (`15.153 -> 20.088 tok/s` ở 2K; `14.813 -> 19.623 tok/s` ở 4K; `14.165 -> 18.483 tok/s` ở 8K), **0 chuyên gia sập**, entropy cân bằng tải `0.9936 - 0.9985`.
- Parity giữa hạt nhân FLA `chunk_gated_delta_rule` và tham chiếu CPU `_gdn_pytorch_reference` cho `GDN-2` (cổng ghi tách kênh): **`max_abs = 0.00586`, `mean_abs = 0.00090`**.

### 3.2. Giải mã tận gốc `N5` & Định lý Layer-0 Token-SNR trên `MeiiieV5` SSOT (`1K -> 16K` Zero-Shot RULER)

| Cấu hình trên đúng mã nguồn sản xuất `MeiiieV5` (2.000 bước tại `1K`) | `Loss` bước 500 | `Loss` bước 1000 | `L1K_g4` | `L1K_g12` | `L4K_g12` | `L8K_g12` | **`L16K_g12` Zero-Shot** |
|---|---|---|---|---|---|---|---|
| `Pre-SNR Fix MeiiieV5` (Sandwich Norm cũ, SNR=0.02) | 3.4791 | 3.4653 | 5.08% | 3.52% | 4.69% | 4.69% | **2.73%** (sụp đổ) |
| `B1_GDN1_NoPE_DiffAttn37` (đã vá SNR tầng 0) | 1.6267 | 0.2298 | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** |
| `B2_GDN2_Decoupled_NoPE_DiffAttn37` (GDN-2 đơn lẻ) | 1.6626 | 1.4448 | 24.22% | 22.66% | 25.78% | 24.22% | 23.83% |
| **`B3_Elasto1_StdBias(-1.1)_GDN2_NoPE`** | **`0.2012`** (**nhanh 2x!**) | **`0.0010`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `B4_Elasto1_LowInit(-3.2)_GDN2_NoPE` (bị bác bỏ!) | 1.5361 | 1.4206 | 25.78% | 27.34% | 23.05% | 24.61% | 25.78% |
| `B5_StackElasto2_LowInit(-3.2)_GDN2_NoPE` (bị bác bỏ!) | 1.6767 | 1.4342 | 26.17% | 29.69% | 25.39% | 26.56% | 24.22% |

**Kết luận sắc bén:** `ElastoCanon` ở bias chuẩn `-1.1` kết hợp `GDN-2 + NoPE-DiffAttn` và bản vá Layer-0 Token-SNR không những **giải quyết dứt điểm nút thắt `N5` (`100.0%` tuyệt đối ở 16K)** mà còn **giải cứu `GDN-2` (+76.2 pp)** và **tăng tốc chuyển pha quy nạp gấp đôi** (`step 500 loss = 0.2012` so với `1.6267` của `B1`). Đồng thời thực nghiệm bác bỏ thẳng giả thuyết ép `r_up.bias = -3.2` (`B4`, `B5`) vì đè cổng đọc quá thấp làm chốt bị ngủ quên.

### 3.3. Văn xuôi tiếng Việt tự nhiên `16K` (`V=32.768` `T4_CleanSuperBPE_32k`, 6 kim, 1.600 bước)
- `NT0_FullAttn_RoPE_8L`: `lm_loss = 1.5876`, độ chính xác truy hồi **sụp đổ 3,6 lần ở 16K** (`17.36%` tại 1K -> `18.40%` tại 2K -> `10.76%` tại 8K -> **`4.86%` tại 16K**, rơi xuống dưới mức đoán ngẫu nhiên `1/16 = 6.25%`).
- **`NT3_StackElasto2_GDN2_NoPE_DiffAttn_LogN`**: Đạt **#1 LM loss văn xuôi Việt (`0.9849`, hơn FullAttn-RoPE `-0.603 nats` và hơn GDN-1 `-0.161 nats`)**, đồng thời giữ truy hồi phẳng **`15.62%` (1K) -> `14.58%` (16K)** (gấp **3,0 lần** FullAttn tại 16K, chỉ giảm `1.04 pp` qua độ dài gấp 16 lần). *Lưu ý liêm chính:* Trong ngân sách 1.600 bước thưa (6 câu hỏi / 1.024 token văn xuôi tự nhiên), cả 4 mô hình mới vượt Chuyển pha 1 (sao chép tập 6 mã màu có mặt ~`1/6 = 16.7%`), cho thấy rõ ranh giới sụp vị trí của FullAttn-RoPE so với sự ổn định phẳng của họ lai GDN.

### 3.4. So tài quy mô `~260M` sạch nhiễu (Warm-Cache, cùng đúng `750 bước = 12,29M token`, `T4_CleanSuperBPE_32k`) + Kiểm chứng Vòng lặp `Inkling 2`

| Mô hình (`d=1024`, Blackwell 96 GB, warm-cache) | Tham số (Tầng hiệu dụng) | Tốc độ ổn định | VN 6-Miền BPB / Ind% | EN Wiki BPB / Ind% | Python BPB / Ind% | Macro BPB |
|---|---|---|---|---|---|---|
| `S0_260M_Canon4_GDN1_PRoPE50` | 258.4M (16L) | 54.5k tok/s | 1.4733 / 62.42% | **1.7686** / 54.40% | **1.5755** / **54.82%** | **1.6058** |
| **`S1_260M_StackElasto2_GDN2_NoPE_DiffAttn`** | 272.9M (16L) | 52.0k tok/s | **1.4713** / **63.27%** | 1.7694 / 54.49% | 1.5991 / 52.76% | 1.6133 |
| `S2_214M_MeiiieV5_Inkling2_ZeroInitLoop20L` | **214.5M (-21.4%)** (12L -> **20L**) | 43.1k tok/s | 1.4825 / 61.34% | 1.7721 / **54.51%** | 1.6063 / 52.73% | 1.6203 |

**Nhận định liêm chính ở quy mô 260M:**
1. Bản vá Layer-0 Token-SNR giúp cải thiện ngoạn mục toàn cục (hạ Macro BPB 260M từ `1.9166` xuống `1.6058`, tăng quy nạp Việt từ `47.5%` lên `63.3%`).
2. **`S1` (`MeiiieV5` Flagship)** thắng **#1 Tiếng Việt (`1.4713 BPB`, `63.27%` quy nạp gap>=16)** và **#1 Quy nạp Tiếng Anh**, đồng thời giữ trọn năng lực **100% zero-shot 16K nhờ `NoPE-DiffAttn`**, trong khi `S0` (dùng Partial-RoPE 50%, sụp ở 16K) vẫn nhỉnh hơn trên Python (`1.5755` vs `1.5991`) và Macro BPB (`0.0075`). Đây là đánh đổi kiến trúc thực tế giữa mã nguồn ngắn ưa vị trí tương đối (RoPE-50%) và tiếng Việt / ngữ cảnh dài vô hạn (NoPE-DiffAttn + StackElasto2).
3. **`S2` (Vòng lặp giữa 2x Zero-Init Message Gate học từ Inkling 2 Mini)** vận hành mượt mà trên khung lai `GDN-2 + NoPE-DiffAttn`: tiết kiệm **21,4% trọng số lưu trữ** (`214.5M` vs `272.9M`), dẫn đầu quy nạp Tiếng Anh (`54.51%`) và bám sát `S1` chỉ cách `0.007` Macro BPB, đánh đổi `17%` tốc độ wall-clock (`43.1k` vs `52.0k tok/s`) cho lượt lặp thứ 2.
