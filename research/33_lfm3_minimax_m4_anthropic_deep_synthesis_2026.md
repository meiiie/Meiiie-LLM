# 33. Tổng hợp sâu 3 công trình 12/2026 (LFM3, MiniMax-M4/Forge V2 & Anthropic Pretraining Misalignment) cho Meiiie

**Ngày lập:** 10/12/2026  
**Nguồn gốc đã đọc toàn văn:**
1. **Liquid AI `LFM3` Technical Report** (`arXiv:2612.00514`, 319k ký tự): Tri-Hybrid Backbone (Conv `k=7` + SWA + Global GQA Partial RoPE), SFT 2 pha, **Antidoom / FTPO** diệt vòng lặp (`20.5% -> 0.4%`), Mixed RL & MOPD.
2. **MiniMax-M4 & Forge V2** (`arXiv:2612.11484`, 263k ký tự + `huggingface.co/blog/MiniMaxAI/forge-v2` + `MSA2 arXiv:2612.07395` + `MFlashKV arXiv:2612.09588`): *Scaling Model Intelligence Under Compute Constraints*, **CISPO RL** với **ổn định hóa `AdamW eps` chống trôi LM-head**, **Positive-Negative Ordering Preservation** (Eq. 30-31), Scale-Out-Then-Scale-In MOPD.
3. **Anthropic Alignment Science** (`alignment.anthropic.com/2026/pretraining-misalignment/`, 09/12/2026): Chứng minh thực nghiệm dữ liệu pretraining (chỉ từ 250 tài liệu nhiễm độc / AI transcript) cấy lệch hành vi tồn tại bền vững sau cả SFT và RL, cùng 9 nhóm lọc rủi ro cao và kỹ thuật Alignment-Prefixing.

---

## 1. Bốn nâng cấp thực chiến ĐÃ ÁP DỤNG NGAY vào `Meiiie-1B v4` (theo thang 7 tầng `@poteto`)

Không dừng ở lý thuyết, toàn bộ 4 phát hiện toán học và kỹ thuật quan trọng nhất từ 3 công trình đã được chuyển ngay thành mã nguồn xác định + test hợp đồng (`tests/test_post_train_contracts.py`):

| # | Nguồn công trình | Lỗ hổng thật phát hiện trong Meiiie | Nâng cấp đã triển khai & khóa bằng test |
| :--- | :--- | :--- | :--- |
| **1** | **MiniMax-M4** Sec 6.2.2 Eq. (23)-(24) | Trong `CISPO RL`, mọi token không được chọn `k != y_t` trong 32,768 hàng LM-head nhận gradient dư softmax `A_t * pi(k) * h_t`. Dùng mặc định `AdamW(eps=1e-8)` khuếch đại nhiễu nhỏ này thành trôi trọng số LM-head & embedding. | Thêm tham số `eps` vào `_make_adamw()` và đặt mặc định **`adamw_eps = 1e-5`** trong `run_grpo()` (`meiiie/post_train.py`) để triệt nhiễu residual LM-head mà vẫn giữ nguyên tín hiệu policy sắc nét. |
| **2** | **MiniMax-M4** Sec 6.2.3 Eq. (30)-(31) | Bộ cộng điểm tự nhiên (`use_naturalness_gate`) cũ cộng trực tiếp `base_rw + mod` nên trong trường hợp biên có thể khiến một rollout **SAI** (`base_rw=0.45`) vượt điểm một rollout **ĐÚNG** bị phạt nhịp câu (`1.0 - 0.60 = 0.40`). | Tách hàm thuần `shape_rlvr_reward_preserving_order()` bảo đảm bất biến toán học **`min(passed) >= 0.55 > 0.50 >= max(failed)`** mọi lúc, khóa bằng test lưới cực trị. |
| **3** | **Liquid AI LFM3** Sec 7.1 (`Antidoom / FTPO`) | Sau SFT, ngay cả mô hình 1.7B tốt nhất vẫn bị lặp câu tới `20.5%`; bộ kiểm tra 3-gram cũ của Meiiie chỉ bắt câu dài (`>=24` từ), bỏ lọt vòng lặp ngắn. | Thêm `detect_span_repetition_loop()` vào `audit_humanities_draft_failure()` (`meiiie/run_pillar23_pipeline.py`) để tự bắt và upsample mọi bản nháp lặp cụm ngắn ngay khi đào `SimPO v6` on-policy. |
| **4** | **Anthropic** Dec 9, 2026 Sec 5 | Chỉ cần 250 tài liệu nhiễm prompt-injection / jailbreak / AI transcript là đủ tạo lệch prior bền vững qua cả SFT và RL. | Thêm màng lọc `HIGH_RISK_ALIGNMENT_CONTAMINATION_RE` vào `sanitize_and_validate_messages()` (`meiiie/build_sft_v11.py`), chặn injection, jailbreak, canary leak trên cả lượt `user` lẫn `assistant`. |

---

## 2. Giá trị chiến lược dài hạn cho `Meiiie-1B v4` (Trụ 2/3) và Blueprint `Meiiie v5`

### 2.1. Từ Liquid AI `LFM3` (`arXiv:2612.00514`)
1. **Tri-Hybrid Backbone cực tiết kiệm VRAM/KV cho bản `Meiiie v5` chạy máy cá nhân:**
   - Trong 24 tầng của `LFM3-1.7B`: chỉ có **6 tầng Global GQA (Partial RoPE, chỉ xoay 50% chiều tần số cao nên không cần đổi `rope_theta` khi kéo ngữ cảnh 32K -> 256K!)**, **5 tầng Sliding-Window GQA (`W=256`)**, và **13 tầng Gated Short Convolution (`k=7`)**, cộng **Head-wise output gates** và **Sandwich Normalization** (RMSNorm cả đầu vào lẫn đầu ra từng sublayer để khống chế residual update).
   - Kết quả: 128K ngữ cảnh chỉ tốn **1.6 GB KV-cache**! Kết hợp rất tự nhiên với `Canon4 + EngramLite + LoopSplit` của `Meiiie v5`.
2. **Kỷ luật Antidoom / FTPO cho hậu huấn luyện:**
   - Khi mở rộng Trụ 2: chỉ chỉnh logit tại **đúng vị trí token đầu tiên bắt đầu vòng lặp** + giữ MSE các logit khác bám sát bản tham chiếu, và **DỪNG SỚM tại ngưỡng thắng 35%** (chạy quá 35% làm mô hình lặp nhiều hơn!).
   - Trong SFT đa lượt: **che loss (mask loss)** những lượt assistant có lỗi định dạng, suy luận quá dài, lặp chữ hoặc rỗng thay vì vứt cả hội thoại.
3. **Nên nhớ nhận xét cực thực tế của LFM3 Sec 7.6:** Ở cỡ `1.7B`, mô hình nhỏ hơn không thắng các mô hình khổng lồ ở lượng kiến thức ghi nhớ vặt, nhưng thắng bằng **độ trung thực ("hiếm khi đoán bừa"), tuân thủ hướng dẫn và tác vụ chuyên sâu**. Khớp 100% triết lý "không bịa chuyện, sâu văn Việt" của Meiiie!

### 2.2. Từ MiniMax-M4 & Forge V2 (`arXiv:2612.11484`)
1. **Scale-Out-Then-Scale-In (Hội tụ chuyên gia):** Huấn luyện các nhánh RL chuyên biệt độc lập theo từng miền (như Song đạo **Xã hội thuần Việt** và **Tự nhiên STEM/Code** của Meiiie) rồi gộp/chưng cất hợp nhất, thay vì ép một vòng RL duy nhất ôm đồm mọi mục tiêu mâu thuẫn.
2. **Phạt độ dài theo phân vị nhóm (Group-Relative Length Cost) + Tách pha:** Giai đoạn RL đầu tiên **KHÔNG phạt độ dài** (tập trung kéo điểm đúng lên trước); chỉ bật phạt độ dài ở nửa sau RL và luôn bảo toàn thứ tự Đúng > Sai (Eq. 31).
3. **MFlashKV & MSA2 (`arXiv:2612.07395`, `2612.09588`):** Khi `Meiiie v5` hướng tới ngữ cảnh dài trên máy cá nhân / server nhỏ, sparse attention + offload KV sang SSD là hướng mở rộng thực dụng thay vì đòi HBM khổng lồ.

### 2.3. Từ Anthropic Alignment Science (`Dec 9, 2026`)
1. **Minh chứng khoa học vững chắc nhất cho kỷ luật "Thuần Việt 0% AI transcript" của Meiiie:**
   - Khi web 2025-2026 ngày càng ngập rác do AI tự viết cho AI đọc (agent logs, AI forum, văn bản tổng hợp, AI slop), dữ liệu pretraining nhiễm rác sẽ tạo ra **"prior nhân cách méo mó" mà SFT và RL không bao giờ tẩy sạch hoàn toàn được**.
   - Vì vậy kho dữ liệu **văn học tiền-2022, tác phẩm Nam Cao / Vũ Trọng Phụng / Nguyễn Công Hoan, báo chí và sử liệu người Việt thật** của Meiiie chính là **tài sản chiến lược không thể sao chép** cho cả `v4` lẫn `v5`!
2. **Kỹ thuật Alignment-Prefixing (cho `Meiiie v5`):** Nếu bắt buộc phải giữ văn bản có hành vi tiêu cực (ví dụ ngữ liệu phê phán, trào phúng hoặc dữ liệu giáo dục an toàn) trong pretrain v5, gắn một nhãn tiền tố cảnh báo được **mask loss** trước văn bản đó giúp triệt tiêu phần lớn nguy cơ nhiễm lệch hành vi.
