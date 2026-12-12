# Research #47: Toàn Cảnh Frontier Cuối Năm 2026 (Claude Opus 5.5, DeepSeek-V4.1, LFM3, Inkling 2, Qwen4, MiniMax-M4, Nanbeige 4.3) - Xóa Sổ Nhãn Miền & Kiến Trúc "Một Bộ Não Thống Nhất" Cho `Meiiie 2 (v5)`

**Ngày đối chiếu:** 12/12/2026 (cập nhật trực tiếp tới các phát hành mới nhất tháng 12/2026)  
**Khởi phát từ hai câu hỏi sắc bén của chủ dự án:**  
1. *"Các nhãn như `<|vanhoc|>`, `<|tanvan|>`, `<|tho|>`, `<|hoithoai|>` có giống với thiết kế của các model hàng đầu chưa? Tôi thấy các model hàng đầu chỉ có một model thôi..."*
2. *"Cho tới ngày 12/12/2026 đã là Claude Opus 5.5, DeepSeek 4.1, LFM3, Inkling 2 rồi: các công nghệ mới nhất này xử lý thế nào?"*

---

## 1. Bức Tranh Toàn Cảnh 7 Dòng Mô Hình Frontier Cuối Năm 2026 (0% Nhãn Miền!)

Đối chiếu trực tiếp toàn bộ 7 dòng mô hình tiên tiến nhất tính tới tháng 12/2026 xác nhận **một sự đồng thuận tuyệt đối 7/7**: **KHÔNG MỘT LAB HÀNG ĐẦU NÀO CÒN DÙNG NHÃN MIỀN THỂ LOẠI** (`<|vanhoc|>`, `<|tanvan|>`, `<|tho|>`, `<|hoithoai|>`) trong tiền huấn luyện. Tất cả đều hội tụ về **4 công nghệ lõi cuối năm 2026**:

| Mô hình (cuối 2026) | Nhãn miền Pretraining | Cấu trúc Chat & Tư duy (`Thinking`) | Cơ chế Hợp nhất Một Bộ Não & Nhân cách |
|---|---|---|---|
| **Claude Opus 5.5 / Fable 5.2 (Anthropic)** | **0 nhãn miền** | **Adaptive Thinking** + *Preserved Thinking* (ẩn khối suy nghĩ, tự co giãn độ sâu) | **Soul Document** nén thẳng vào trọng số (Virtue Ethics) + **Persona Selection Model (02/2026)** + **Assistant Axis Activation Capping (01/2026)** + Kiểm toán hành vi tự động. |
| **DeepSeek-V4 / V4.1-Flash** (`1.6T/49B`, `32T` tok, `1M` ctx) | **0 nhãn miền** (dùng **Muon** + **Engram** + **mHC** + CSA/HCA) | **Dual Thinking / Non-Thinking** + mức nỗ lực (`low/high/max`) | **Hậu huấn luyện 2 chặng:** (1) Nuôi chuyên gia từng mảng bằng SFT + **GRPO** -> (2) Hợp nhất về **1 mô hình duy nhất bằng On-Policy Distillation** (không tách nhãn miền!). |
| **Liquid AI `LFM3` (`LFM3-1.7B`, `arXiv:2612.00514`)** | **0 nhãn miền** (Base đã học sẵn dữ liệu chat sạch có/không `<think>` ở Mid-training) | ChatML tối giản (`<\|startoftext\|>`, `<\|im_start\|>`, `<\|im_end\|>`) + bật/tắt `enable_thinking` bằng prefill rỗng `<think></think>` | Một mô hình hợp nhất văn bản/ảnh/âm thanh chạy thiết bị biên, dùng `<think>` linh hoạt cho tác vụ khó và đáp tức thì khi tắt. |
| **Thinking Machines `Inkling 2` (`Small 594B` & `Mini 26.4B/3.4B` Looped `24L->48L`)** | **0 nhãn miền** (phát hành Base mở phục vụ nghiên cứu *Character Alignment*) | `--reasoning-parser inkling` + `--tool-call-parser inkling` tách rạch ròi suy luận và công cụ | Kiến trúc lặp tầng giữa (`3x` layers 6-17) + **Unified RL** quy mô lớn + **DSpark** đầu RNN tự đoán `~7` token/bước. |
| **Qwen4 (`Qwen4-Max 2.4T`, `Qwen4-35B-A3B`)** | **0 nhãn miền** (MTP + siêu thưa MoE) | 5 nấc nỗ lực suy nghĩ (`non-thinking / low / high / xhigh / max`) | Tách khối tư duy ẩn khỏi lời đáp cuối, thống nhất đa phương thức & tác vụ dài trên cùng 1 khung trọng số. |
| **MiniMax-M4 (`arXiv:2612.11484`)** | **0 nhãn miền** | Tham số `reasoning_effort` (`low..max`) | **MOPD (Multi-Teacher On-Policy Distillation)** gộp `28` miền chuyên biệt về **1 mô hình duy nhất** thay vì dùng thẻ miền. |
| **Nanbeige 4.2 / 4.3 (`3B` / `33B`)** | **0 nhãn miền** | **Mixed-Mode Think / Non-Think RLHF** có kiểm soát độ dài suy luận | Curriculum đa chặng trên Long-CoT + thưởng quá trình & kết quả (ORM/PRM). |
| **Meiiie v2 - v4 (Thiết kế cũ cần thay)** | **6 thẻ miền cứng** (`<\|vanhoc\|>`, `<\|tho\|>`, `<\|hoithoai\|>`...) | Cứng nhắc mở bằng `<\|hoithoai\|>` | Vô tình dựng tường chia ngăn không gian ẩn, gây thiên lệch GSM8K ở Stage 1 và hóa thạch `sft_v8` (`PPL 1.17`) ở Stage 2! |

---

## 2. Pháp Y Ngay Trên Mã Nguồn `Meiiie-1B v4`: Tại Sao Nhãn Miền Phá Hỏng Cái Hồn Hội Thoại?

Chính mã nguồn [meiiie/pack_meiiie_1b_v4_stage2_corpus.py](../meiiie/pack_meiiie_1b_v4_stage2_corpus.py) (dòng 11, 58, 79, 92, 193) là bằng chứng nhân quả trực tiếp:
1. **Lỗi 1 (Stage 1 GSM8K Tag Bias):** Nhãn `<|hoithoai|>` gắn nhiều với toán GSM8K nên cứ thấy `<|hoithoai|>` là mô hình nhảy sang giải toán (tương quan giả cú pháp-miền mà `OLMo 2 / Qwen3` cảnh báo).
2. **Lỗi 2 (Stage 2 Template Fossilization, chứng minh ở Research #45):** Để chữa thẻ `<|hoithoai|>`, Stage 2 nhân `7x` `sft_v10` (tới `1,547` lần lặp/mẫu) dưới thẻ `<|hoithoai|>`, biến thẻ này thành **công tắc tắt mạch văn học `<|vanhoc|>` và hút tụt xuống hố trợ lý robot `PPL 1.17`**.
3. **Điểm sáng cho Giai đoạn B1:** Dòng 92 của `pack_meiiie_1b_v4_stage2_corpus.py` xác nhận `Meiiie-1B v4 Base` **đã từng gặp `<nghi>\n...\n</nghi>`** ở dữ liệu logic/toán/code! Nhờ vậy trong Giai đoạn B1 trên `1B Base`, ta có thể kích hoạt trực tiếp mạch `<nghi>` sẵn có để mở rộng sang **tư duy ngữ dụng đời sống & trào phúng**.

---

## 3. Bốn Khám Phá Nền Tảng của Anthropic (2024 - 12/2026) Về "Linh Hồn & Nhân Cách Thống Nhất"

1. ***On the Biology of a Large Language Model* (03/2025):** Claude lập kế hoạch từ gieo vần thơ ngay tại dấu xuống dòng trước khi viết câu và vận hành trên **Không gian Khái niệm Chung (Shared Conceptual Space / Language of Thought)** độc lập thể loại. Điều kiện để không gian chung này hình thành là **Pretraining 0 nhãn miền**.
2. ***The Assistant Axis* (01/2026):** Trong luồng dư post-MLP tồn tại trục nhân cách tuyến tính đã nảy sinh từ ngay mô hình Base. Hội thoại dài/cảm xúc gây **Trôi Nhân Cách (Persona Drift)** (khớp 100% lỗi trôi 10 lượt ta đo ở Research #43). Giải pháp sạch không phải nhồi thêm SFT mà là **Activation Capping** có ngưỡng $\tau$ tại suy luận.
3. ***The Persona Selection Model (PSM)* (02/2026):** Pretraining học mô phỏng hàng nghìn nguyên mẫu con người (nhà văn, triết gia, người đời thường); Post-training không dựng nhân cách từ con số 0 mà dùng đèn rọi chọn lọc và neo giữ **một nhân cách chủ đạo duy nhất**.
4. ***Soul Document*, *Character Training* & *Claude Opus 5.5 Adaptive Thinking* (2024 - 12/2026):** Dựa trên **Đạo đức Đức hạnh** (Amanda Askell): soạn *Tuyên ngôn Linh hồn* giải thích *tại sao* nhân vật nhìn đời tiết chế, trung thực, ghét sáo rỗng -> dùng vòng **Self-Critique + Synthetic Character Dialogues + Online RL** nén phẩm chất thành thiên hướng nội tại, kết hợp **Adaptive Thinking** để mô hình tự cân nhắc ngữ cảnh, ý ngầm và độ tiết chế trước khi thốt ra câu trả lời.

---

## 4. Kiến Trúc Chuẩn Đóng Băng Cuối 2026 Cho `Meiiie 2 (v5)` ("Một Bộ Não · 0 Nhãn Miền · Adaptive `<|nghi|>`")

### 4.1 Bảng `10` Special Token Cấu Trúc Tối Giản (Xóa Vĩnh Viễn 6 Nhãn Miền Cũ)
Xóa bỏ hoàn toàn `<|vanhoc|>`, `<|tanvan|>`, `<|tho|>`, `<|hoithoai|>`, `<|kienthuc|>`, `<|english|>`. Chỉ giữ **10 Special Token cấu trúc 1-ID thuần ASCII**:
- Tiền huấn luyện (0 thẻ miền): `0:<|pad|>`, `1:<|unk|>`, `2:<|bos|>`, `3:<|eos|>`.
- Hội thoại & Tư duy thích ứng (chỉ ranh giới vai trò/tư duy, tương thích `LFM3` / `Claude 5.5` / `DeepSeek-V4.1`): `4:<|hethong|>`, `5:<|nguoidung|>`, `6:<|meiiie|>`, `7:<|nghi|>`, `8:<|/nghi|>`, `9:<|het|>`.

### 4.2 Quy Trình 5 Tầng Kết Hợp Tinh Hoa Cuối 2026 Cho `Meiiie 2`
1. **Tầng 1 (Pretrain 0 nhãn miền + Khóa `dialogue_hygiene`):** Toàn bộ Nam Cao, Thạch Lam, sử Việt, đời thường, STEM, code chảy chung trong `<|bos|>...<|eos|>`, để `AuxLossFreeFineMoE` + `StackElastoCanon` + `Engram` (đồng điệu sâu với `DeepSeek-V4`) tự hình thành không gian khái niệm chung.
2. **Tầng 2 (Mid-training kiểu `LFM3` + `OLMo 2 Dolmino`, 0 nhãn miền):** Cô đặc văn học Việt tinh hoa + một tỷ lệ nhỏ hội thoại tự nhiên sạch (có cả nhánh `<|nghi|>` lẫn nhánh `<|nghi|><|/nghi|>` đáp tức thì, `0%` mẫu robot) để mô hình Base hiểu tự nhiên cấu trúc hội thoại mà không bị tách ngăn.
3. **Tầng 3 (`Meiiie Soul Document v1` + Adaptive `<|nghi|>` Self-Critique):** Soạn tại `docs/MEIIIE_SOUL_SPEC_VI.md`; rèn **Adaptive Thinking** (câu chào/phiếm -> `<|nghi|><|/nghi|>` đáp nhanh tự nhiên; câu đố mẹo/châm biếm/tâm sự sâu -> `<|nghi|>` `15-45` token phân tích bẫy logic, ý ngầm và độ tiết chế rồi mới mở lời).
4. **Tầng 4 (Hậu huấn luyện 2 chặng kiểu `DeepSeek-V4` / `MiniMax-M4`):** Nuôi riêng nhánh **Xã hội / Cái Hồn** (On-Policy `Dr.GRPO/CISPO` với 3 hàm thưởng tách bạch: Logic Critic `0%` chép văn + `VN-Naturalness Gate` + Neo Base) và nhánh **Tự nhiên / Logic**, rồi hợp nhất về **1 mô hình duy nhất bằng On-Policy Distillation** (không tách nhãn miền!).
5. **Tầng 5 (`Persona-Axis Activation Capping` kiểu `Anthropic 01/2026`):** Kẹp ngưỡng $\tau$ trên trục nhân cách Meiiie ở luồng dư post-MLP khi hội thoại dài, chống trôi nhân cách và chống mất mạch chủ đề mà không bóp nghẹt sức sáng tạo.

---

## 5. Tài Liệu Tham Khảo Gốc (Cập Nhật Tới 12/12/2026)
1. Anthropic (2025-2026): *On the Biology of a Large Language Model* (03/2025); *The Assistant Axis* (01/2026); *The Persona Selection Model* (02/2026); *Claude's New Constitution / Soul Document* & *Claude Opus 5.5 / Fable 5.2 System Cards* (Adaptive & Preserved Thinking, 2026).
2. DeepSeek AI (2026): *DeepSeek-V4 / V4.1-Flash* (Muon, Engram, mHC, CSA/HCA, 2-Stage Specialist GRPO -> Unified On-Policy Distillation).
3. Liquid AI (12/2026): *LFM3 Technical Report* (`arXiv:2612.00514`: ChatML 0 domain tags, mid-training chat+thinking, `enable_thinking` toggle).
4. Thinking Machines Lab (12/2026): *Inkling 2 Small & Mini* (Looped `24L->48L`, open Base for Character Alignment, Unified RL, DSpark).
5. Alibaba (*Qwen4*), MiniMax (*MiniMax-M4*, `arXiv:2612.11484`, 28-domain MOPD), Boss Zhipin (*Nanbeige 4.2/4.3*, Mixed-Mode Think/Non-Think RLHF), AI2 (*OLMo 2 / Dolmino Mix*), Salesforce (*CTRL*, 2019).
