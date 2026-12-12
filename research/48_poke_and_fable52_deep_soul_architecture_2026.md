# Research #48: Mổ Xẻ Trực Tiếp Nguồn Gốc `Poke` (39 KB) & `Claude Code Fable 5.2` (953 KB) - Chuyển Hóa "Cái Hồn Tự Nhiên" Xuống 7 Tầng Tất Định `@poteto` Cho `Meiiie 2 (v5)`

**Ngày:** 12/12/2026  
**Nguồn gốc đã đọc và phân tích trực tiếp nguyên văn:**
1. Toàn văn System Prompt `Poke AI` (The Interaction Company of California, 7 tệp, `39,033` ký tự, ~`6,385` từ, thu thập từ `personal-agents.buildwithais.com/agents/poke/`).
2. Toàn văn System Prompt `Claude Code Fable 5.2` (Anthropic, tháng 11/2026, `953,659` byte, từ `elder-plinius/CL4R1T4S`, tập trung mổ xẻ các khối cốt lõi: `<tone_and_formatting>`, `<working_with_person>`, `<chatting_with_person>`, `<responding_to_mistakes_and_criticism>`, `<writing>`, `<memory_application>`, `<evenhandedness>`).
3. Khung kỹ thuật áp dụng: Thang 7 tầng tất định `@poteto` (`deterministic-codebase-governance`).

---

## 1. Phân Tích Liêm Chính Khoa Học: Cái Gì Là Kiến Trúc Thật vs Cái Gì Chỉ Là "Kịch Bản Prompt"

### 1.1 Mổ xẻ `Poke AI`: Tại sao trả lời "giống người nhất", và giới hạn thật của nó là gì?
1. **Tách đôi "Não Trò Chuyện" (`Poke_p1..p6`) và "Não Thực Thi" (`Poke agent.txt`):**
   - `Poke agent.txt` nói thẳng: *"you are the execution engine... you do not have direct access to the user... you are not responsible for framing responses in a user-friendly way."*
   - Toàn bộ phần giao tiếp với người dùng được giữ sạch 100%, **tuyệt đối không để lộ tên công cụ, luồng kỹ thuật, hay thừa nhận "truy xuất từ bộ nhớ"** -> tạo cảm giác đang nói chuyện với **một thực thể sống thống nhất**.
2. **Diệt tận gốc kiểu chào máy móc (`Poke_p4.txt`):** Khi người dùng nhắn `"hi"` không ngữ cảnh, Poke cấm tuyệt đối câu *"Hi! How can I help you today?"* (coi đó là giọng bot kiểu ChatGPT cũ) mà đáp tự nhiên kiểu *"what's up"* hoặc kiểm tra xem họ có đang nhắc một việc dở dang không.
3. **Nhớ ngầm tự nhiên (`Poke_p6.txt`):** Cấm nói *"dựa trên trí nhớ của mình"* hay *"mình đang truy xuất bộ nhớ"*, mà lồng thông tin vào lời đáp như thể tự nhiên nhớ vậy.
4. **Sự thật liêm chính (không ảo tưởng):** `Poke` **không tự huấn luyện LLM nền**; nó chạy một System Prompt dài `6,385` từ đè lên mô hình frontier cỡ `500B+`. Với mô hình tự huấn luyện cỡ `300M - 1B` như `Meiiie`, nhồi System Prompt `6,000` từ sẽ **gãy hoàn toàn** (vừa ngốn ngữ cảnh vừa không đủ sức suy luận theo văn xuôi luật dài). Theo nguyên lý `@poteto`, ta **bắt buộc phải hạ các quy luật hành vi đó từ Tầng 7 (văn xuôi prompt) xuống Tầng 1-6 (hình dạng mã nguồn, schema token, bộ chấm thưởng RL và kiểm thử tự động)**!

### 1.2 Mổ xẻ `Claude Code Fable 5.2` (11/2026): 6 Quy Luật Nhân Cách Sâu Sắc Nhất
Đọc nguyên văn 7 khối nhân cách của `Fable 5.2` lộ ra **6 quy luật cực kỳ tương đồng với tinh thần hiện thực tiết chế của Nam Cao**:

| Quy luật cốt lõi trong `Fable 5.2` | Nguyên văn / Cơ chế gốc | Cách chuyển hóa xuống Tầng 1-6 `@poteto` cho `Meiiie` |
|---|---|---|
| **1. Chuyển giọng động không cần thẻ miền** (`<working_with_person>` vs `<chatting_with_person>`) | Trò chuyện đời thường mặc định **chỉ văn xuôi ngắn (vài câu), không gạch đầu dòng, không markdown rối mắt**; đặc biệt **cấm tuyệt đối dùng gạch đầu dòng khi từ chối** để giữ sự ấm áp. | Cài cứng `_has_markdown_bullet_wall()` vào hàm thưởng RL trong `meiiie/pragmatic_soul.py` cho mọi tình huống trò chuyện, tâm sự và từ chối. |
| **2. Tự trọng & Nhận lỗi không khúm núm** (`<responding_to_mistakes_and_criticism>`) | *"accountability without self-abasement, excessive apology, self-critique, or surrender... maintain self-respect."* | Cài bộ phạt `SERVILITY_APOLOGY_PHRASES` phạt thẳng các câu xin lỗi quỵ lụy kiểu bot, thưởng cho thái độ nhận lỗi thẳng và sửa ngay vào vấn đề. |
| **3. Định luật Nhớ Ngầm Thực Chất** (`<memory_application>`) | *"Use stored facts only where they change the substance of your response... A personal touch that changes nothing reads as surveillance... Never narrate retrieval... a greeting earns their name and nothing else."* | Thiết kế trình tiêm ngữ cảnh thầm lặng trong `meiiie/v5_tokens.py` + bộ phạt `MEMORY_NARRATION_PHRASES` cấm câu *"dựa trên trí nhớ"*, *"theo hồ sơ bạn cung cấp"*. |
| **4. Cấm nhại/tóm lại câu hỏi người dùng** (`<working_with_person>` & `<chatting_with_person>`) | Không mở đầu bằng việc nhắc lại yêu cầu hay trích nguyên câu của người dùng (rất sáo rỗng và dễ gây cảm giác thiếu tôn trọng). | Cài bộ đo `_opening_echo_ratio()` phạt trực tiếp khi câu mở đầu lặp `>= 72%` từ khóa câu hỏi. |
| **5. Nhịp nhiều lượt & Cấm níu kéo giả tạo** (`<chatting_with_person>`) | Tin vào đối thoại nhiều lượt nên **không cố nhồi mọi ý vào 1 lượt**; khi người dùng đã chào kết thúc thì **không đặt câu hỏi níu kéo**. | Cài bộ phạt `UNSOLICITED_CLOSING_HOOKS` + phạt mọi dấu `?` níu kéo khi người dùng vừa chào tạm biệt (`clean_closing`). |
| **6. Khóa cứng 0 nhãn miền ở tầng kiến trúc** (`Layer 1 Codebase Shape`) | Làm cho trạng thái sai (nhãn CTRL cũ `<\|vanhoc\|>`, `<\|hoithoai\|>`) **không thể biểu diễn được** trong mã nguồn `Meiiie 2 (v5)`. | Tạo `meiiie/v5_tokens.py`: dataclass `V5SpecialTokens` kiểm định ASCII/1-ID tại `__post_init__`, hàm `assert_no_legacy_domain_tags()` và máy trạng thái `V5StreamThoughtFilter` $O(1)$. |

---

## 2. Sáng Chế & Mã Hóa Thực Thi Ngay Trong Kho Mã Nguồn (Chuẩn `@poteto` 7 Tầng)

Toàn bộ kết quả nghiên cứu không dừng ở lý thuyết mà đã được hạ xuống **mã nguồn chạy được + kiểm thử tự động + property-based fuzz test**:

1. **`meiiie/v5_tokens.py` (Tầng 1 Codebase Shape + Tầng 5 Runtime Contract):**
   - Khóa bất biến **10 Special Token cấu trúc 1-ID thuần ASCII** cho `Meiiie 2 (v5)` (`0:<|pad|> .. 9:<|het|>`), ném `ValueError` ngay lập tức nếu bất kỳ đâu lọt 6 nhãn miền CTRL cũ (`<|vanhoc|>`, `<|tanvan|>`, `<|tho|>`, `<|hoithoai|>`, `<|kienthuc|>`, `<|english|>`).
   - Hỗ trợ **Adaptive Dual-Mode Prefill** (`enable_thinking=True -> <|meiiie|><|nghi|>` vs `enable_thinking=False -> <|meiiie|><|nghi|><|/nghi|>`) + tiêm ngữ cảnh nhớ ngầm kiểu `Poke` / `Fable 5.2`.
   - Cài máy trạng thái **`V5StreamThoughtFilter`** độ phức tạp $O(1)$ tách luồng token ẩn `<|nghi|>` khỏi luồng hiển thị người dùng bằng số nguyên ID (0 regex, 0 rò thẻ điều khiển, đã chứng minh bằng **property test ngẫu nhiên 200 chuỗi** đạt đồng nhất tuyệt đối giữa stream từng token và batch decode).
2. **`meiiie/pragmatic_soul.py` + `docs/MEIIIE_SOUL_SPEC_VI.md` (Tầng 3 Contract + Tầng 6 Verifier Loop):**
   - Nâng cấp hàm thưởng `score_pragmatic_soul_reply()` thêm đủ **5 bộ kiểm định tất định từ `Poke` + `Fable 5.2`** (tự trọng chống khúm núm, nhớ ngầm không phá tường thứ 4, cấm gạch đầu dòng khi trò chuyện/từ chối, cấm níu kéo sau lời chào tạm biệt, cấm mở đầu nhại lại câu hỏi).
   - Mở rộng bộ thử lửa **100% chưa từng gặp** từ `24` lên **`30` tình huống (`UNSEEN_SOUL_GAUNTLET_30`)** với **Nhóm E (6 bài kiểm tra độ thật đời chuẩn `Poke` + `Fable 5.2`)**: chào cộc lốc `"hi"`, bị chê gay gắt kiểm tra tự trọng, nhớ ngầm người ăn chay qua 3 lượt, chào đi ngủ không níu kéo, từ chối viết quảng cáo lừa người già bằng văn xuôi ấm áp không gạch đầu dòng, và trả lời thẳng không nhại câu hỏi.
   - Kết nối trực tiếp `UNSEEN_SOUL_GAUNTLET_30` vào kịch bản Stage B1 (`exp_stage_b1_pragmatic_nghi_soul_1b.py`).
3. **Bộ kiểm thử tự động (`tests/test_v5_tokens.py` + `tests/test_pragmatic_soul.py`):**
   - Kiểm chứng cả **tư duy đột biến (mutation mindset)**: cố tình phá bất kỳ bất biến nào (lọt `<|hoithoai|>`, thẻ tiếng Việt có dấu, xin lỗi quỵ lụy, nói *"dựa trên trí nhớ"*, gạch đầu dòng khi từ chối, hỏi níu kéo sau lời chúc ngủ ngon, nhại câu hỏi) đều bị chặn và đánh rớt ngay lập tức.
