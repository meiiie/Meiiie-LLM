# 32. Chiến lược Song đạo Xã hội - Tự nhiên & Blueprint Neko Core v5 (Hấp thụ Nanbeige4.3 / 4.5)

**Ngày chốt:** 09/12/2026  
**Phạm vi:** Định vị bản sắc cốt lõi của họ mô hình thuần Việt **Meiiie** (Neko Core) cho phần cuối `Meiiie-1B v4` (Trụ 2 & Trụ 3) và bản thiết kế kiến trúc cho thế hệ `Meiiie v5`.  
**Nguồn khảo sát thực nghiệm:** Model card, `config.json`, 3 biểu đồ chuẩn và 2,756 dòng mã nguồn `modeling_nanbeige.py` của `Nanbeige/Nanbeige4.3-3B` và `Nanbeige/Nanbeige4.2-3B` (chứa trước mã nguồn kiến trúc `Nanbeige4.5`), cùng `arXiv:2607.22083`.

---

## 1. Chiến lược Song đạo: Xã hội (Linh hồn chính) vs Tự nhiên (Động cơ bổ trợ)

Chủ dự án chốt nguyên tắc phân tách cứng hai mảng năng lực của Meiiie để vừa đạt **độ sâu văn chương và trào phúng người Việt ở đẳng cấp cao nhất**, vừa vẫn sắc bén ở **toán, lập trình và suy luận logic** mà không đánh mất linh hồn:

| Trục | Vai trò với Meiiie | Chuẩn dữ liệu & Hậu huấn luyện | Tường lửa Giáo viên ngoại (Qwen / Nanbeige / Frontier) |
| :--- | :--- | :--- | :--- |
| **Môn Xã hội (Ưu tiên số 1)**<br>Văn học, trào phúng, đời sống, lịch sử, văn hóa, giao tiếp duyên ngầm | **Linh hồn và lợi thế cạnh tranh cốt lõi** (hướng Nam Cao, Vũ Trọng Phụng, Nguyễn Công Hoan, Thạch Lam; tiết chế, sâu cay, đời thường) | Kho văn học Việt & thế giới chuyển ngữ chuẩn + `SFT v11` thuần Việt + **Capability-Aware Failure Mining** + `SimPO v6` On-Policy Contrastive (`chosen` 100% thuần Việt) + **Chủ dự án chấm mù A/B** | **CẤM TUYỆT ĐỐI (0%):** Không dùng token-level Reverse-KL, không dùng đáp án sinh từ mô hình ngoại làm `chosen`, không chưng cất văn phong để tránh 100% AI slop và giọng dịch máy. |
| **Môn Tự nhiên (Bổ trợ cách ly)**<br>Toán CoT, Python AST, STEM, logic đa bước | **Khung xương tư duy sắc bén** giúp Meiiie trả lời có lý, không ngáo số liệu hay lỗi thuật toán cơ bản | `anneal_1b_v4_stage2_diamond.bin` (3.40B token) + **9 bộ chấm xác định `MiniMax CISPO RLVR`** + **RLVR Failure Curriculum Upsampling** | **ĐƯỢC PHÉP CÓ CÁCH LY (từ cuối v4 mở rộng / v5):** Có thể dùng mô hình bậc cao (Qwen4, Nanbeige4.3-33B, Frontier Teacher) làm **Logic Critic** hoặc **Isolated STEM OPD** chỉ riêng trên tập toán/code/STEM có nhãn cách ly tuyệt đối khỏi tập Xã hội. |

### Quy tắc tường lửa Song đạo (Bắt buộc)
1. **Không trộn đường ống:** Mọi dữ liệu có sự tham gia của mô hình bậc cao (dù là Logic Critic hay STEM OPD trong tương lai) bắt buộc phải gắn nhãn domain thuộc nhóm Tự nhiên (`<|toanhoc|>`, `<|laptrinh|>`, `<|khoahoc|>`) và chỉ chấm tính đúng sai khách quan (kết quả số, AST/unit test, trắc nghiệm logic).
2. **Mảng Xã hội tự rèn bằng phản ví dụ của chính mình:** Dùng chính `SFT v11` sinh bản nháp on-policy để săn lỗi thật (lặp chữ 3-gram, lẫn nhân vật văn học, AI slop, nói lắp tiếng Anh) rồi đẩy vào `SimPO v6` với đáp án mẫu (`chosen`) 100% là văn tiếng Việt chuẩn.
3. **Chế độ Hybrid-Thinking lệch về Non-Thinking mặc định:** Khi trò chuyện đời thường, bàn văn học hay trào phúng xã hội, Meiiie trả lời thẳng, gọn, có nhịp văn và duyên ngầm (`Non-Thinking` mặc định, không lảm nhảm "Bước 1... Bước 2..."). Chỉ bật suy luận bước ngắn khi gặp bài toán đa bước hoặc viết mã thuật toán.

---

## 2. Kết quả giải mã kỹ thuật `Nanbeige4.3-3B` & Mã nguồn `Nanbeige4.5`

### 2.1. Điều tạo nên bước nhảy #1 dưới 20B của `Nanbeige4.3-3B`
1. **Looped Transformer (22 tầng vật lý x 2 vòng = 44 tầng hiệu dụng):**
   - Trong `config.json`: `num_hidden_layers=22`, `num_loops=2`, `hidden_size=3072`, `intermediate_size=10752`, `48Q/8KV`, `rope_theta=120M`, `512K` ngữ cảnh.
   - Đánh đổi thực chất: dung lượng trọng số chỉ 3B (nạp RAM máy cá nhân rất nhẹ), nhưng `modeling_nanbeige.py` (L1184) cấp phát `22 x 2 = 44` khe KV-cache và tốn **2x FLOPs** ngang mô hình 6B.
2. **Reward-Weighted On-Policy Distillation (OPD) đặt giữa SFT và RL:**
   - **Capability-Aware Data Curation:** Tăng tỷ trọng các ca hỏng và phục hồi lỗi (lỗi công cụ, **vòng lặp chữ / repetition loops**, lập kế hoạch, tóm tắt), chỉ giữ lịch sử mà giáo viên làm tốt còn học sinh làm yếu.
   - **Batch-Normalized Error Weighting:** Dồn cập nhật vào những phản hồi kém và dễ sai nhất thay vì rải đều lên câu dễ.

### 2.2. Xác nhận độc lập cho kiến trúc `Meiiie-1B v4` từ mã nguồn `Nanbeige4.5`
Đọc trực tiếp `Nanbeige4.2-3B/modeling_nanbeige.py` (2,756 dòng) cho thấy thế hệ `Nanbeige4.5` sắp ra mắt hội tụ đúng 2/3 khối kiến trúc mà Meiiie-1B v4 đã triển khai từ trước:
- **`NanbeigeNgramLayerFusion` (L532-560):** Băm n-gram (mod số nguyên tố) + cổng `sigmoid(sign(g) * sqrt(|g|))` cộng residual -> tương đồng trực tiếp với **`EngramLite`** của Meiiie-1B v4.
- **`NanbeigeHyperConnectionModule` (mHC Sinkhorn-Knopp) + `_depth_attention_mix_value` (L293-358):** Trộn `Value` xuyên chiều sâu bằng softmax -> cùng dòng họ với **`BlockAttnRes`** của Meiiie-1B v4.
- **`LoopSplit` (`_get_double_loop_split_layer_order`, L403-432):** Mảnh ghép mới đáng giá nhất để đưa vào **Meiiie v5**!

---

## 3. Hạng mục triển khai ngay cho `Meiiie-1B v4` vs Blueprint `Meiiie v5`

### 3.1. Triển khai ngay cho `Meiiie-1B v4` (0 rủi ro cho pretrain 20.61B -> 25.00B)
- **Giữ nguyên 100% kiến trúc và lịch pretrain hiện tại** (đang ở 82.4%, chỉ còn 0.64B token tới WSD Cooldown + 75% Diamond Anneal).
- **Đã tích hợp vào `meiiie/run_pillar23_pipeline.py`:**
  1. **Capability-Aware Failure Mining cho mảng Xã hội (`audit_humanities_draft_failure` + `mine_onpolicy_simpo_pairs`):** Khi đào cặp on-policy cho `SimPO v6`, tự động phát hiện bản nháp của `SFT v11` bị AI slop, lặp 3-gram, ký tự rác hoặc nói lắp tiếng Anh và **upsample (nhân đôi trọng số xuất hiện)** các ca vấp lỗi đó đối sánh trực tiếp với văn `chosen` thuần Việt.
  2. **RLVR Failure Curriculum cho mảng Tự nhiên (`mine_rlvr_failure_curriculum`):** Trước khi vào `MiniMax CISPO RLVR`, chạy soi nhanh 1 lượt trên tập prompt verifier (`math_cot`, `python_ast`, `mcq`, `math`, `grounded`, `luc_bat`...) bằng chính các bộ chấm xác định (`dispatch_rlvr_reward`) và **upsample các câu mô hình làm sai (`reward <= 0`)** để dồn 100% CU vào lỗ hổng thật.

### 3.2. Blueprint kiến trúc cho `Meiiie v5` (Thế hệ sau)
1. **`LoopSplit` cho lõi tư duy mà vẫn giữ vẹn văn phong Việt:**
   - Với `N` tầng vật lý (ví dụ `20L` ở bản 1B hoặc `24L` ở bản 2B-3B): giữ nguyên `25%` tầng đầu (đọc ngữ pháp, thanh điệu, sắc thái Việt) và `25%` tầng cuối (xuất ngôn từ tự nhiên, trào phúng) **chạy 1 lần duy nhất**; chỉ lặp `50%` tầng giữa (khối suy luận trừu tượng) **2 đến 3 lần** (`LoopSplit`).
   - Lợi ích: nâng chiều sâu tư duy từ `20L -> 30-40L` mà **không tăng 1 byte trọng số**, chỉ tốn ~1.5x FLOPs (rẻ hơn 2x của full loop), vừa bảo vệ độ mượt của tầng ngôn ngữ đầu/cuối vừa tăng lực suy luận cho cả văn học hàm ý lẫn STEM.
2. **Nâng cấp cổng `EngramLite` theo `sign(g) * sqrt(|g|)`** trước `sigmoid` để ổn định biên độ tín hiệu n-gram dài hạn.
3. **Song đạo Hậu huấn luyện v5:**
   - **Mảng Xã hội (chủ đạo):** Mở rộng kho văn học hiện thực phê phán, trào phúng, tản văn, lịch sử, văn hóa vùng miền + On-Policy Contrastive SimPO + chấm mù A/B bởi chủ dự án (0% teacher ngoại).
   - **Mảng Tự nhiên (cách ly):** Kết hợp Isolated STEM OPD / Logic Critic từ mô hình bậc cao + `CISPO RLVR` nhiều vòng trên toán CoT, Python thực thi sandbox và khoa học tự nhiên.
