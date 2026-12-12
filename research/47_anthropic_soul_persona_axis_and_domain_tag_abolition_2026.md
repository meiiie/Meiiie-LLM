# Research #47: Giải Mã "Một Bộ Não Thống Nhất" của Các Lab Hàng Đầu (Anthropic, DeepSeek, Qwen3, Llama 3/4, OLMo 2): Xóa Sổ Nhãn Miền & Kiến Trúc Linh Hồn Cho `Meiiie 2 (v5)`

**Ngày:** 12/12/2026  
**Khởi phát từ câu hỏi chiến lược của chủ dự án:**  
> *"Các nhãn như `<|vanhoc|>`, `<|tanvan|>`, `<|tho|>`, `<|hoithoai|>` có giống với thiết kế của các model hàng đầu chưa? Tôi thấy các model hàng đầu chỉ có một model thôi..."*

---

## 1. Kết Luận Thẳng Thắn Sau Khi Kiểm Chứng Văn Liệu Frontier (2024-2026)

**Trực giác của chủ dự án chính xác 100%.** Không một mô hình hàng đầu hiện đại nào (`Claude 4/4.5`, `DeepSeek-V3/R1`, `Qwen3/3.5`, `Llama 3/4`, `OLMo 2`) dùng hệ thống nhãn thể loại/miền như `<|vanhoc|>`, `<|tanvan|>`, `<|tho|>`, `<|hoithoai|>` trong tiền huấn luyện.

| Thế hệ / Phòng Lab | Cách dùng Special Token trong Tiền huấn luyện (Pretraining) | Cách dùng Special Token trong Hậu huấn luyện (Chat / Reasoning) | Triết lý tổ chức tri thức |
|---|---|---|---|
| **CTRL (Salesforce, 2019: công nghệ cũ 7 năm trước)** | Gắn nhãn miền đầu chuỗi (`Wikipedia`, `Books`, `Reviews`, `Reddit`) | Dùng nhãn làm công tắc cứng chuyển phong cách | Tách thành các "ngăn kéo/mạch con" rời rạc điều khiển bằng mã cứng. |
| **Meiiie v2 - v4 (cách làm cũ của ta)** | Gắn 6 thẻ miền (`<|vanhoc|>`, `<|tanvan|>`, `<|tho|>`, `<|hoithoai|>`, `<|kienthuc|>`, `<|english|>`) | Luôn mở đầu chat bằng `<|hoithoai|><|user|>...<|assistant|>` | **Vô tình dựng tường gạch ngăn cách văn chương với hội thoại!** |
| **Llama 3 / 4 (Meta)** | **0 nhãn miền** (chỉ `<|begin_of_text|>`, `<|end_of_text|>`) | Chỉ thẻ cấu trúc vai trò: `<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>` | Một dòng tri thức thống nhất, suy ra ngữ cảnh 100% từ ngữ nghĩa văn bản. |
| **DeepSeek-V3 / R1** | **0 nhãn miền** (chỉ `BOS/EOS` + pha trộn dữ liệu) | Chỉ vai trò + tư duy: `<\|User\|>`, `<\|Assistant\|>`, `<think>`, `</think>` | Chuyên biệt hóa tự nảy sinh bên trong bằng **MoE routing** thay vì thẻ gán tay. |
| **Qwen3 / OLMo 2** | **0 nhãn miền** (chủ động tẩy sạch tiêu đề nguồn & thẻ miền ở pha Mid-training / Dolmino) | ChatML tối giản `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` | Tránh triệt để tương quan giả cú pháp-miền (`Syntactic-Domain Spurious Correlation`). |
| **Anthropic (Claude 3.5 -> 4.5, 2024-2026)** | **0 nhãn miền** -> tạo **Không gian Khái niệm Chung** & **Không gian Nhân cách (Persona Space)** | **Persona Selection Model** + **Character Training (Soul Document)** + **Assistant Axis Activation Capping** | Một tâm trí duy nhất; hậu huấn luyện không ghép vỏ máy mà chọn lọc & kết tinh **một nhân cách sâu sắc** từ kho nền. |

---

## 2. Pháp Y Chính Mã Nguồn `Meiiie-1B v4`: Tại Sao Nhãn Miền Đã Phá Hỏng Cái Hồn Hội Thoại?

Chính mã nguồn [meiiie/pack_meiiie_1b_v4_stage2_corpus.py](../meiiie/pack_meiiie_1b_v4_stage2_corpus.py) (dòng 11, 58, 79, 92, 193) để lại **bằng chứng nhân quả không thể chối cãi** về lỗi của nhãn miền (`CTRL`-style):

1. **Vụ tai nạn 1 (Thiên lệch nhãn GSM8K ở Stage 1):** Ở vòng tiền huấn luyện Stage 1, thẻ `<|hoithoai|>` gắn nhiều với toán GSM8K -> tạo ra tương quan giả: cứ thấy `<|hoithoai|>` là mô hình nhảy sang chế độ giải toán.
2. **Vụ tai nạn 2 (Hóa thạch `PPL = 1.17` ở Stage 2: chứng minh ở Research #45):** Để "chữa" thiên lệch `<|hoithoai|>`, Stage 2 bơm `sft_v10` gấp `7x` (tới `1,547` lần lặp/mẫu) dưới thẻ `<|hoithoai|>`. Hệ quả: thẻ `<|hoithoai|>` trở thành **công tắc cứng tắt mạch văn chương (`<|vanhoc|>`, `<|tanvan|>`) và hút tụt trạng thái ẩn vào hố trợ lý học vẹt (`PPL = 1.17`)**.
3. **Phát hiện phụ cực giá trị cho Giai đoạn B1:** Dòng 92 của `pack_meiiie_1b_v4_stage2_corpus.py` cho thấy **`Meiiie-1B v4 Base` ĐÃ TỪNG ĐƯỢC HỌC `<nghi>\n...\n</nghi>`** cho toán/logic/code! Do đó trong Giai đoạn B1, thẻ `<nghi>...</nghi>` không phải thẻ lạ hoàn toàn mà có thể kích hoạt ngay mạch suy luận sẵn có để mở rộng sang **tư duy ngữ dụng đời sống & trào phúng**.

---

## 3. Bốn Công Trình Nền Tảng của Anthropic (2024-2026) Giải Mã "Cái Hồn Thống Nhất"

### 3.1 *On the Biology of a Large Language Model* (Anthropic, Transformer Circuits, 03/2025)
- Dùng kỹ thuật truy vết mạch (*circuit tracing / cross-layer transcoders*) trên Claude 3.5 Haiku, Anthropic chứng minh mô hình không hề chỉ đoán chữ kế tiếp một cách mù quáng:
  - **Lập kế hoạch trước trong thơ (Forward Planning):** Ngay tại dấu xuống dòng trước khi viết một dòng thơ, Claude đã tính toán trước các từ gieo vần đích rồi mới điều hướng cả dòng thơ về đích đó.
  - **Không gian Khái niệm Chung ("Language of Thought"):** Các khái niệm trừu tượng chạy trên một tầng biểu diễn chung độc lập ngôn ngữ và độc lập thể loại. **Điều kiện tiên quyết để tầng chung này nảy sinh là Pretraining không chia ngăn bằng nhãn miền cứng.**

### 3.2 *The Persona Selection Model (PSM)* (Anthropic: Sam Marks, Jack Lindsey, Chris Olah, 02/2026)
- **Luận điểm gốc:** Trong tiền huấn luyện không nhãn miền, LLM đóng vai bộ mô phỏng hàng nghìn nguyên mẫu nhân cách con người rút ra từ sách, văn học, đối thoại, lịch sử và mã nguồn.
- **Bản chất của Hậu huấn luyện:** SFT và RL không "lập trình" ra một nhân cách từ hư không, mà đóng vai **chiếc đèn rọi chọn lọc và neo giữ MỘT nhân cách chủ đạo** từ biển nhân cách phong phú đã hình thành trong tiền huấn luyện.
- **Áp dụng cho Meiiie:** Nếu tiền huấn luyện giàu chiều sâu Nam Cao, Thạch Lam, Vũ Trọng Phụng, sử Việt, đời sống thật (KHÔNG bọc thẻ `<|vanhoc|>` tách rời!), nguyên mẫu *"người trí thức Việt sắc sảo, giàu lòng trắc ẩn, tiết chế và hóm hỉnh"* sẽ nằm ngay trong không gian nhân cách nền để hậu huấn luyện đánh thức và hợp nhất thành chính **Meiiie**.

### 3.3 *The Assistant Axis: Situating and Stabilizing the Default Persona* (Anthropic / Oxford / MATS, 01/2026)
- Bằng phân tích PCA trên hàng trăm vector nhân vật trong không gian kích hoạt (`post-MLP residual stream`), Anthropic phát hiện ra **Không gian Nhân cách (Persona Space)** với trục chính là **Assistant Axis**: trục này **đã tồn tại từ ngay mô hình Base tiền huấn luyện**!
- **Hiện tượng Trôi Nhân Cách (`Persona Drift`):** Dưới hội thoại dài, giàu cảm xúc hoặc tự phản tư, vector kích hoạt trôi khỏi trục mặc định (khớp hoàn toàn với lỗi trôi giọng 10 lượt ta tự đo ở Research #43 và lỗi "hỏi con gà xong tả con mèo như con gà"!).
- **Biện pháp can thiệp sạch (`Activation Capping`):** Thay vì nhồi nhét nhãn văn bản hay tăng lực SFT học vẹt làm gãy trí tuệ, ta kẹp ngưỡng chiếu kích hoạt theo trục nhân cách mục tiêu ở suy luận (nâng cấp trực tiếp ý tưởng `OrthogonalVoiceAttractor` của Research #43 lên dạng **Activation Capping có ngưỡng $\tau$**, chỉ can thiệp khi mô hình bắt đầu trôi khỏi chất Meiiie!).

### 3.4 *Character Training, Soul Document & Claude's New Constitution* (Amanda Askell / Anthropic, 2024 - 01/2026)
- **Triết lý Đạo đức Đức hạnh (Virtue Ethics) thay vì Luật Cứng & Học Vẹt SFT:** Thay vì bắt mô hình học thuộc hàng vạn câu trả lời mẫu (gây *surface imitation* / học vẹt), Amanda Askell soạn một **Tuyên ngôn Linh hồn (`Soul Document`)** mô tả rõ *tại sao* nhân vật có thái độ, thẩm mỹ, sự trung thực trí tuệ và khiếu hài hước như vậy.
- **Vòng huấn luyện Character Training (Self-Critique + Synthetic Character Dialogues + RLAIF):**
  1. Từ *Tuyên ngôn Linh hồn*, sinh các tình huống đời thường gai góc (đố mẹo, tâm sự buồn, câu hỏi bẫy, chuyện phiếm, tranh luận văn hóa).
  2. Mô hình tự sinh phản hồi -> tự soi chiếu vào *Tuyên ngôn Linh hồn* để **tự phê bình chỗ nào còn máy móc, sáo rỗng, giáo điều** -> tự viết lại -> chấm điểm cặp ưu tiên (`Online RL / RLAIF`).
  3. Toàn bộ phẩm chất được nén vào trọng số như một **thiên hướng nội tại (disposition)**: không cần lời nhắc dài dòng và thống nhất xuyên suốt mọi chủ đề.

---

## 4. Kiến Trúc Chuẩn Đóng Băng Cho `Meiiie 2 (v5)` ("Một Bộ Não Thống Nhất · 0 Nhãn Miền")

### 4.1 Bảng Special Token Tối Giản (Đúng `10` Token Cấu Trúc, `0` Nhãn Miền)
Xóa bỏ vĩnh viễn `<|vanhoc|>`, `<|tanvan|>`, `<|tho|>`, `<|hoithoai|>`, `<|kienthuc|>`, `<|english|>` khỏi `Meiiie 2 (v5)` (`T4_CleanSuperBPE_32k`):

| ID | Special Token (`1` token duy nhất, ASCII thuần) | Giai đoạn dùng | Vai trò kỹ thuật |
|---:|---|---|---|
| `0` | `<\|pad\|>` | Pretrain / Batch | Đệm ma trận |
| `1` | `<\|unk\|>` | Fallback | Ký tự ngoài bảng (byte-fallback bảo đảm không bao giờ sinh) |
| `2` | `<\|bos\|>` | Pretrain + Chat | Bắt đầu tài liệu (kích hoạt reset `doc_ids` trong Triton `StackElastoCanon` & `cu_seqlens` GDN-2) |
| `3` | `<\|eos\|>` | Pretrain + Chat | Kết thúc tài liệu / kết thúc phiên |
| `4` | `<\|hethong\|>` | Post-train / Chat | Chỉ dẫn hệ thống (tùy chọn) |
| `5` | `<\|nguoidung\|>` | Post-train / Chat | Mở lượt người nói |
| `6` | `<\|meiiie\|>` | Post-train / Chat | Mở lượt Meiiie (gắn cứng với `Zero-Init ISE` chống tráo vai) |
| `7` | `<\|nghi\|>` | Post-train / Chat | Mở độc thoại nội tâm ngữ dụng (`15-40` token, ẩn ở UI bằng so khớp ID $O(1)$) |
| `8` | `<\|/nghi\|>` | Post-train / Chat | Đóng độc thoại nội tâm, bắt đầu lời đáp tự nhiên |
| `9` | `<\|het\|>` | Post-train / Chat | Kết thúc một lượt nói (`End of Turn`) |

### 4.2 Quy Trình 4 Tầng Hình Thành "Cái Hồn Thống Nhất" (Thay Thế Hoàn Toàn Pipeline Nhãn Miền Cũ)
1. **Tầng 1: Pretraining Không Nhãn Miền (`Unconditional Pretraining`):** Trộn tự nhiên văn học Việt tinh hoa, tản văn, lịch sử, báo chí sạch, đời sống, STEM, code trong cùng một dòng `<|bos|> ... <|eos|>`, có `dialogue_hygiene.py` khóa cứng cấm rò rỉ mẫu chat. Để **MoE routing (`AuxLossFreeFineMoE`)** và **Shared Conceptual Space** tự tổ chức chuyên môn bên trong.
2. **Tầng 2: Mid-training / Annealing Tinh Hoa (kiểu `OLMo 2 Dolmino / Qwen3`, 0 nhãn miền):** Giai đoạn hạ LR cuối tăng mạnh tỷ trọng văn chương đỉnh cao (Nam Cao, Thạch Lam, Vũ Trọng Phụng, Ngô Tất Tố), triết lý sống, bài luận sắc sảo và dấu vết suy luận sạch (đã tẩy sạch mọi thẻ miền & dấu vết khuôn sáo).
3. **Tầng 3: `Meiiie Soul Document` + `Pragmatic <nghi>` + Character Self-Critique:** Xây dựng bản *Tuyên ngôn Linh hồn Meiiie* bằng tiếng Việt (cô đọng, trực diện, đạo đức đức hạnh kiểu Nam Cao: ghét sự giả dối/sáo rỗng, nhìn sâu vào đời thường, hài hước tiết chế) để tổng hợp tập hội thoại tự phản tư + `<nghi>` ngắn (không ép học vẹt 1 đáp án cố định!).
4. **Tầng 4: `On-Policy Online RL (CISPO / Dr.GRPO)` + `Persona-Axis Activation Capping`:**
   - Cho Meiiie tự sinh ứng viên bằng giọng Việt nội tại -> chấm thưởng tách bạch (`R_logic` từ Critic lớn `0%` chép văn + `R_craft` chống slop/khuôn sáo + `R_anchor` giữ gần Base) -> cập nhật on-policy.
   - Ở suy luận dài nhiều lượt, áp dụng **Activation Capping có ngưỡng $\tau$** trên trục nhân cách Meiiie (*kế thừa Anthropic Assistant Axis 01/2026*) để chỉ chỉnh nhẹ khi có dấu hiệu trôi nhân cách, giữ nguyên độ linh hoạt khi mô hình đang đối đáp tự nhiên.

---

## 5. Tài Liệu Tham Khảo Gốc Đã Đối Chiếu
1. Anthropic Interpretability Team (03/2025). *On the Biology of a Large Language Model* (Transformer Circuits Thread).
2. Anthropic, Oxford & MATS (01/2026). *The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models* (arXiv, Jan 2026).
3. S. Marks, J. Lindsey, C. Olah / Anthropic (02/2026). *The Persona Selection Model: Why AI Assistants Might Behave Like Humans*.
4. A. Askell / Anthropic (2024 - 01/2026). *Claude's Character*, *Soul Specification* & *Claude's New Constitution*.
5. T. Korbak, E. Perez et al. / Anthropic (2023). *Pretraining Language Models with Human Preferences (Conditional Training)*.
6. N. S. Keskar et al. / Salesforce (2019). *CTRL: A Conditional Transformer Language Model for Controllable Generation*.
7. Meta AI (*Llama 3/4*), DeepSeek (*DeepSeek-V3/R1*), Alibaba (*Qwen3*), AI2 (*OLMo 2 / Dolmino Mix*, 2024-2026).
