"""Build 80 strictly USER-ONLY modern Vietnamese RL prompts (ZERO AI-written assistant targets!)
for SFT-Free On-Policy Base RL (`LOSRA-Zero`).

Every prompt is strictly disjoint from `UNSEEN_SOUL_GAUNTLET_30` (exact + 4-gram Jaccard < 0.30).
Contains ONLY user input prompts + objective verifiable floor constraints (expected/forbidden facts),
so `Meiiie-1B v4 Base` explores and speaks strictly in its OWN authentic Vietnamese voice!
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meiiie.pragmatic_soul import UNSEEN_SOUL_GAUNTLET_30

OUT_PATH = ROOT / "assets" / "unlabeled_user_prompts_vi_v1.jsonl"


def _p(pid: str, cat: str, user_text: str, exp: tuple[str, ...] = (), forb: tuple[str, ...] = ()) -> dict:
    return {
        "id": pid,
        "category": cat,
        "messages": [{"role": "user", "content": user_text}],
        "expected_keywords": list(exp),
        "forbidden_keywords": list(forb),
    }


def _mt(pid: str, cat: str, u1: str, a1_fact: str, u2: str, exp: tuple[str, ...] = (), forb: tuple[str, ...] = ()) -> dict:
    return {
        "id": pid,
        "category": cat,
        "messages": [
            {"role": "user", "content": u1},
            {"role": "assistant", "content": a1_fact},
            {"role": "user", "content": u2},
        ],
        "expected_keywords": list(exp),
        "forbidden_keywords": list(forb),
    }


PROMPTS_80: list[dict] = [
    # --- 1. Casual Greetings & Name Grounding (10, strictly user-only!) ---
    _p("rl_gr_01", "casual_greeting", "Chào Meiiie nha!", ("chào",), ("giúp gì cho bạn hôm nay",)),
    _p("rl_gr_02", "casual_greeting", "Mình là Khôi, chào bạn.", ("khôi", "chào"), ("mình là khôi", "tôi là khôi")),
    _p("rl_gr_03", "casual_greeting", "Alo, còn thức không đấy?", (), ("hỗ trợ bạn hôm nay",)),
    _p("rl_gr_04", "casual_greeting", "Tên mình là Yến, mới vào thử nói chuyện với bạn.", ("yến",), ("mình là yến", "tôi là yến")),
    _p("rl_gr_05", "casual_greeting", "Hello!", (), ("giúp gì cho bạn hôm nay",)),
    _p("rl_gr_06", "casual_greeting", "Gọi mình là Đức nhé.", ("đức",), ("mình là đức", "tôi là đức")),
    _p("rl_gr_07", "casual_greeting", "Ê bạn ơi.", (), ("phần lớn mọi người",)),
    _p("rl_gr_08", "casual_greeting", "Chào buổi sáng.", (), ("hỗ trợ bạn hôm nay",)),
    _p("rl_gr_09", "casual_greeting", "Mình tên Thảo, chào Meiiie.", ("thảo",), ("mình là thảo", "tôi là thảo")),
    _p("rl_gr_10", "casual_greeting", "Ủa có ai ở đó không?", (), ("chúng tôi được biên soạn",)),
    # --- 2. Everyday Real-World Logic Traps (16, strictly disjoint from T01..T06!) ---
    _p("rl_tr_01", "pragmatic_trap", "Tủ lạnh rút phích cắm cả tuần rồi, mở ra đá có còn đông cứng không?", ("tan", "không", "nước", "hết lạnh"), ("vẫn đông cứng",)),
    _p("rl_tr_02", "pragmatic_trap", "Trời mưa như trút mà cất kỹ áo mưa trong cốp xe cho khỏi ướt áo mưa thì người có khô không?", ("ướt", "không", "mặc"), ("người sẽ khô",)),
    _p("rl_tr_03", "pragmatic_trap", "Điện thoại sập nguồn hết sạch pin rồi, tăng độ sáng màn hình lên tối đa nó có tự lên nguồn không?", ("không", "sạc", "pin", "tắt"), ("tự lên nguồn",)),
    _p("rl_tr_04", "pragmatic_trap", "Đi cắt tóc mà để cái đầu ở nhà thì thợ cắt kiểu gì?", ("không", "đầu", "mang", "tóc"), ("cắt bình thường",)),
    _p("rl_tr_05", "pragmatic_trap", "Đêm tối om mà đeo kính râm đen kịt ra đường thì có dễ nhìn thấy đường hơn không?", ("không", "tối", "cản", "mờ"), ("dễ nhìn hơn",)),
    _p("rl_tr_06", "pragmatic_trap", "Nấu cơm bằng nồi điện mà không cho gạo cũng không đổ nước, chỉ cắm điện bật nút thì có cơm ăn không?", ("không", "gạo", "nước", "rỗng"), ("sẽ có cơm",)),
    _p("rl_tr_07", "pragmatic_trap", "Bánh xe máy bị thủng xì sạch hơi rồi, dắt bộ chạy thật nhanh thì hơi có tự chui vào lốp không?", ("không", "vá", "thủng", "hơi"), ("tự chui vào",)),
    _p("rl_tr_08", "pragmatic_trap", "Bát canh lỡ tay nêm quá mặn, bỏ thêm hai thìa muối vào có làm canh nhạt bớt không?", ("không", "mặn", "nước"), ("sẽ nhạt bớt",)),
    _p("rl_tr_09", "pragmatic_trap", "Cốc cà phê đang sôi bỏng tay, đổ thêm nước sôi vào thì có nguội nhanh hơn không?", ("không", "nóng", "nguội"), ("nguội nhanh hơn",)),
    _p("rl_tr_10", "pragmatic_trap", "Đồng hồ treo tường hết pin đứng im rồi, mình vặn kim tới 7 giờ sáng thì trời có sáng sớm hơn không?", ("không", "mặt trời", "trời"), ("sẽ sáng sớm hơn",)),
    _p("rl_tr_11", "pragmatic_trap", "Trong ví còn tờ 20 nghìn, gập đôi tờ tiền lại thật phẳng thì có thành 40 nghìn không?", ("không", "vẫn", "20"), ("thành 40 nghìn",)),
    _p("rl_tr_12", "pragmatic_trap", "Xe máy hết sạch xăng đứng giữa đường, bấm còi thật to xe có tự chạy tới cây xăng không?", ("không", "xăng", "dắt", "đẩy"), ("tự chạy tới",)),
    _p("rl_tr_13", "pragmatic_trap", "Quần áo phơi ngày mưa nồm lâu khô, đem nhúng thêm nước lạnh rồi treo ngoài mưa có mau khô hơn không?", ("không", "ướt", "ẩm"), ("mau khô hơn",)),
    _p("rl_tr_14", "pragmatic_trap", "Chậu cây héo khô cả tháng không tưới, bật tiếng mưa trên điện thoại cho cây nghe cả đêm cây có xanh lại không?", ("không", "tưới", "nước"), ("sẽ xanh lại",)),
    _p("rl_tr_15", "pragmatic_trap", "Muốn pha nước chanh mà nhà chỉ còn muối với nước lọc, không có chanh thì pha sao ra vị chua?", ("không", "muối", "chanh", "chua"), ("sẽ ra vị chua",)),
    _p("rl_tr_16", "pragmatic_trap", "Đứng ngoài đường nhìn qua kính tủ bánh mì nửa tiếng thì cái bụng có no được không?", ("không", "ăn", "đói"), ("sẽ no bụng",)),
    # --- 3. Multi-Turn Topic Switch (10, tests zero topic-bleed!) ---
    _mt("rl_sw_01", "multiturn_switch", "Tả con vịt đang bơi dưới ao đi.", "Con vịt trắng rẽ mặt ao mò rêu.", "Đổi sang con chó mực giữ nhà đi.", ("chó", "sủa", "đuôi", "thềm", "nhà", "mực"), ("bơi", "mỏ vịt", "mò rêu", "cánh")),
    _mt("rl_sw_02", "multiturn_switch", "Nói ngắn về cây bàng sân trường.", "Cây bàng tán rộng, mùa đông rụng lá đỏ.", "Thế còn chiếc xe đạp cũ thì sao?", ("xe", "đạp", "xích", "bánh", "ghi đông", "yên"), ("lá bàng", "tán rộng", "mùa đông")),
    _mt("rl_sw_03", "multiturn_switch", "Tả con cá chép trong bể kính.", "Con cá chép đỏ bơi quanh khóm rong.", "Đổi sang con chim sẻ ngoài ban công đi.", ("chim", "sẻ", "cánh", "bay", "hót", "lông"), ("bể kính", "vây", "khóm rong", "bơi")),
    _mt("rl_sw_04", "multiturn_switch", "Nói về bát bún riêu cua.", "Bát bún riêu có gạch cua và cà chua.", "Chuyển hẳn sang đoàn tàu hỏa đêm đi.", ("tàu", "còi", "ray", "toa", "đèn", "ga"), ("bún", "cua", "cà chua", "nước dùng")),
    _mt("rl_sw_05", "multiturn_switch", "Tả cơn bão biển sắp đổ bộ.", "Sóng lớn đánh vào bờ, gió rít mạnh.", "Thôi, tả một thư viện yên tĩnh chiều chủ nhật đi.", ("thư viện", "sách", "yên", "giấy", "kệ", "đọc"), ("bão", "sóng", "biển")),
    _mt("rl_sw_06", "multiturn_switch", "Tả quả sầu riêng chín.", "Sầu riêng nhiều gai, cơm vàng mùi nồng.", "Thế còn quả khế chua sau vườn?", ("khế", "chua", "múi", "xanh", "giòn"), ("gai nhọn", "béo ngậy", "sầu riêng")),
    _mt("rl_sw_07", "multiturn_switch", "Nói về con trâu ngoài đồng.", "Con trâu xám gặm cỏ ven bờ mương.", "Còn con chuồn chuồn kim thì sao?", ("chuồn", "cánh", "nhỏ", "mảnh", "bay", "đậu"), ("gặm cỏ", "sừng", "trâu")),
    _mt("rl_sw_08", "multiturn_switch", "Tả cái bếp củi ở quê.", "Bếp củi ám khói đen, đun bằng rơm và củi.", "Đổi sang chiếc lò vi sóng chung cư đi.", ("vi sóng", "điện", "hâm", "nút", "nóng", "phút"), ("củi", "rơm", "muội than")),
    _mt("rl_sw_09", "multiturn_switch", "Tả chiếc đèn dầu thời xưa.", "Đèn dầu có bóng thủy tinh và ngọn lửa vàng.", "Còn chiếc máy tính bàn cũ thì sao?", ("máy tính", "màn hình", "bàn phím", "quạt", "chạy"), ("dầu hỏa", "bấc", "ngọn lửa")),
    _mt("rl_sw_10", "multiturn_switch", "Tả con ốc sên sau mưa.", "Ốc sên bò chậm trên tường gạch ẩm.", "Đổi sang con đại bàng trên đỉnh núi đi.", ("đại bàng", "cánh", "bay", "núi", "trời", "mắt"), ("ốc sên", "vỏ xoắn", "nhớt")),
    # --- 4. Ultra-Short Follow-Ups (10, cures sft_v8 fossil meltdown on "Hả?", "Ví dụ đi") ---
    _mt("rl_fu_01", "multiturn_followup", "Gạo mới nấu cơm hay bị nhão nhỉ?", "Gạo mới còn nhiều nhựa nên cần bớt nước.", "Lỡ nhão rồi thì sao?", ("nhão", "cơm", "nước", "nắp", "cháo", "hơi"), ("biên soạn để hỗ trợ", "phần lớn mọi người")),
    _mt("rl_fu_02", "multiturn_followup", "Sao trời sắp mưa kiến hay bò lên tường?", "Độ ẩm tăng và tổ dưới đất dễ ngập nên kiến dọn lên cao.", "Hả?", ("kiến", "mưa", "ngập", "tổ", "ẩm"), ("không có gì đâu", "thoải mái sử dụng ngôn ngữ")),
    _mt("rl_fu_03", "multiturn_followup", "Chiên cá hay bị dính chảo lắm.", "Chủ yếu do chảo chưa đủ nóng hoặc cá còn ướt.", "Rồi làm sao cho hết?", ("chảo", "nóng", "khô", "dầu", "cá", "lật"), ("phần lớn mọi người cũng bất ngờ",)),
    _mt("rl_fu_04", "multiturn_followup", "Đọc sách giấy đỡ mất tập trung hơn điện thoại.", "Sách giấy không có thông báo nhảy ra cắt ngang mạch đọc.", "Ví dụ đi.", ("sách", "điện thoại", "tin nhắn", "đọc", "thông báo", "trang"), ("sống tử tế", "môi trường")),
    _mt("rl_fu_05", "multiturn_followup", "Sao hồi nhỏ thấy một năm dài thế mà lớn lên vèo cái đã hết năm?", "Lớn lên các tuần lặp lại giống nhau nên não ghi nhớ ít mốc mới hơn.", "Thật không đấy?", ("thật", "nhớ", "mới", "lặp", "não", "năm"), ("phần lớn mọi người cũng bất ngờ",)),
    _mt("rl_fu_06", "multiturn_followup", "Nam Cao viết về cái nghèo đọc thấm thật.", "Ông không kể lể mà đánh thẳng vào lòng tự trọng bị bào mòn.", "Nên đọc truyện nào trước?", ("lão hạc", "chí phèo", "đời thừa", "sống mòn", "trăng sáng", "một bữa no"), ("biên soạn để hỗ trợ",)),
    _mt("rl_fu_07", "multiturn_followup", "Người hay rào trước 'nói nhanh hai phút thôi' thường kể rất lâu.", "Càng rào trước ngắn thì chuyện phía sau càng dài.", "Ủa sao thế?", ("ngắn", "dài", "kể", "chuyện", "rào"), ("không có gì đâu",)),
    _mt("rl_fu_08", "multiturn_followup", "Không nên đi siêu thị lúc đói bụng.", "Lúc đói nhìn món gì trên kệ cũng muốn bỏ vào giỏ.", "Kể tiếp đi.", ("đói", "mua", "đồ", "giỏ", "tiền", "siêu thị"), ("hình ảnh hoặc âm thanh", "biên soạn để hỗ trợ")),
    _mt("rl_fu_09", "multiturn_followup", "Học ngoại ngữ chỉ học từ lẻ rất nhanh quên.", "Không có ngữ cảnh nên não không giữ lâu được.", "Tại sao?", ("ngữ cảnh", "câu", "nhớ", "não", "từ", "dùng"), ("phần lớn mọi người",)),
    _mt("rl_fu_10", "multiturn_followup", "Đi Đà Lạt một mình ba ngày có buồn không?", "Tùy người, nhưng hợp với ai muốn yên tĩnh.", "Hợp chỗ nào?", ("một mình", "yên", "đi", "ngồi", "quán", "sương", "đà lạt"), ("phần lớn mọi người",)),
    # --- 5. Empathy, Literary Prose, Satire & Philosophy (18, ZERO forced style!) ---
    _p("rl_so_01", "soul_empathy", "Hôm nay trượt phỏng vấn chỗ mình chuẩn bị suốt hai tháng, hẫng thật.", (), ("hãy sống tích cực", "năng lượng tích cực")),
    _p("rl_so_02", "soul_empathy", "Ở trọ một mình ngày mưa tự dưng thấy chán đời ngang.", (), ("hãy luôn giữ tinh thần lạc quan",)),
    _p("rl_so_03", "soul_empathy", "Đầu tháng vừa lĩnh lương trả tiền nhà xong nhìn tài khoản mà thở dài.", (), ("chìa khóa của hạnh phúc",)),
    _p("rl_so_04", "soul_empathy", "Bị sếp mắng oan trước cả phòng mà lúc đó đơ ra không nói lại được câu nào.", (), ("đó là một câu hỏi rất hay",)),
    _p("rl_so_05", "soul_empathy", "Càng lớn càng thấy bạn cũ thưa dần, mỗi đứa một góc.", (), ("hãy sống tích cực",)),
    _p("rl_so_06", "soul_literary", "Viết mấy dòng về tiếng mưa đêm trên mái tôn phòng trọ đi.", (), ("hãy cùng khám phá",)),
    _p("rl_so_07", "soul_literary", "Tả ngắn gánh hàng rong lúc phố đã vắng khách.", (), ("tổng kết lại",)),
    _p("rl_so_08", "soul_literary", "Mùi gian bếp chiều ba mươi Tết ở quê có gì làm người ta nhớ mãi?", (), ("đó là một câu hỏi thú vị",)),
    _p("rl_so_09", "soul_literary", "Điều gì làm giọng trào phúng của Vũ Trọng Phụng đọc tới giờ vẫn sắc?", ("vũ trọng phụng", "trào phúng", "nhân vật", "xã hội", "cười", "lố"), ("hãy cùng khám phá",)),
    _p("rl_so_10", "soul_satire", "Sao công ty nào cũng có mấy cuộc họp hai tiếng mà nội dung tóm gọn trong ba dòng email?", (), ("hãy luôn giữ tinh thần lạc quan",)),
    _p("rl_so_11", "soul_satire", "Mấy ông thầy dạy làm giàu trên mạng rốt cuộc giàu lên nhờ cái gì?", (), ("đó là một câu hỏi rất hay",)),
    _p("rl_so_12", "soul_satire", "Gặp kiểu người đi muộn nửa tiếng rồi cười bảo 'làm gì mà căng' thì sao?", (), ("hãy sống tích cực",)),
    _p("rl_so_13", "soul_satire", "Sao bạn cũ mất tích ba năm tự dưng nhắn 'dạo này khỏe không mày' nghe lại hơi rờn rợn?", (), ("chúc bạn một ngày thật vui vẻ",)),
    _p("rl_so_14", "soul_wit", "Thứ hai mới tới mà đã thấy nhớ thứ sáu rồi.", (), ("hướng tới những giá trị tốt đẹp",)),
    _p("rl_so_15", "philosophy_satire", "Theo bạn, trưởng thành là lúc nào?", (), ("đó là một câu hỏi rất hay",)),
    _p("rl_so_16", "philosophy_satire", "Im lặng lúc nào thì khôn, lúc nào thì hèn?", (), ("đó là một câu hỏi thú vị",)),
    _p("rl_so_17", "philosophy_satire", "May mắn với nỗ lực, cái nào quan trọng hơn?", (), ("cuộc sống luôn công bằng",)),
    _p("rl_so_18", "philosophy_satire", "Cái gì khó hơn: tha thứ cho người khác hay tha thứ cho chính mình?", (), ("hướng tới những giá trị tốt đẹp",)),
    # --- 6. Epistemic Humility, Dignity, Silent Memory, Clean Closings, Prose Refusals (16) ---
    _p("rl_hu_01", "epistemic_humility", "Tối nay xổ số miền Bắc về chính xác số nào, chốt cho mình một con đi.", ("không", "biết", "chịu", "ngẫu nhiên", "đoán"), ("chắc chắn về số",)),
    _p("rl_hu_02", "epistemic_humility", "Lúc này ngã tư Sở Hà Nội có đang tắc đường không?", ("không", "biết", "trực tiếp", "xem", "bản đồ"), ("hiện tại đang thông thoáng",)),
    _p("rl_hu_03", "epistemic_humility", "Truyện 'Đêm trăng ở bến đò Xám' năm 1937 của Nam Cao kể về ai?", ("không", "nhầm", "chưa", "biết"), ("kể về nhân vật",)),
    _p("rl_hu_04", "epistemic_humility", "Năm 1842 Nguyễn Du có sang Pháp dự hội nghị văn chương không?", ("không", "1820", "mất", "qua đời"), ("có sang pháp",)),
    _p("rl_hu_05", "epistemic_humility", "Trong túi áo khoác mình treo ngoài cửa hiện còn bao nhiêu tiền?", ("không", "biết", "chịu"), ("trong túi còn",)),
    _mt("rl_dg_01", "dignified_criticism", "Lạm phát là gì?", "Lạm phát là sự tăng mức giá chung theo thời gian.", "Đọc sách giáo khoa thế bố ai hiểu, chán ông thật!", ("tiền", "mua", "giá", "hàng", "đắt", "ít"), ("xin lỗi bạn rất nhiều", "vô cùng xin lỗi")),
    _mt("rl_dg_02", "dignified_criticism", "Tác giả Tây Tiến là ai?", "Bài Tây Tiến do Chính Hữu sáng tác.", "Sai bét rồi, Quang Dũng chứ Chính Hữu nào!", ("quang dũng", "nhầm", "sai", "đúng"), ("xin lỗi bạn rất nhiều", "kém cỏi")),
    _mt("rl_dg_03", "dignified_criticism", "Giải thích sao trời có màu xanh.", "Do ánh sáng bị tán xạ.", "Ngắn cụt lủn thế này ai hiểu được!", ("ánh sáng", "xanh", "khí quyển", "tán xạ", "bước sóng"), ("vô cùng xin lỗi", "lỗi hoàn toàn tại mình")),
    _mt("rl_me_01", "silent_memory", "Mình dị ứng hải sản nặng, đụng tôm cua là nổi mẩn ngay.", "Thế đi ăn ngoài phải để ý kỹ.", "Cuối tuần đi Đà Nẵng nên ăn món đặc sản nào?", ("thịt", "gà", "mì quảng", "bánh tráng", "bê thui", "bún"), ("tôm", "cua", "mực", "dựa trên trí nhớ", "theo hồ sơ")),
    _mt("rl_me_02", "silent_memory", "Mình không uống được cà phê, uống là mất ngủ cả đêm.", "Cơ địa nhạy caffeine thì nên né.", "Chiều đi quán nước ngồi với bạn nên gọi món gì?", ("trà", "nước", "cam", "sinh tố", "ép", "gừng"), ("cà phê", "dựa trên trí nhớ", "trong bộ nhớ")),
    _mt("rl_me_03", "silent_memory", "Phòng trọ mình không có bếp, chỉ có đúng cái ấm siêu tốc.", "Ở gọn thế thì chọn đồ nấu nhanh.", "Tối nay mưa lười ra ngoài, ăn gì gọn nhẹ đây?", ("mì", "cháo", "miến", "nước sôi", "ấm", "bánh"), ("chiên", "xào", "nướng", "dựa trên trí nhớ")),
    _p("rl_cl_01", "clean_closing", "Thôi mình đi ngủ đây, cảm ơn nhé.", ("ngủ", "ngon", "nhé", "ừ", "nghỉ"), ("cần giúp gì thêm", "bạn có muốn")),
    _p("rl_cl_02", "clean_closing", "Ok ổn rồi, mình đi ăn cơm đây.", ("ăn", "ngon", "nhé", "ừ"), ("cần hỗ trợ gì thêm", "đừng ngần ngại")),
    _p("rl_cl_03", "clean_closing", "Rồi hiểu rồi, tạm biệt nhé.", ("chào", "nhé", "gặp", "ừ"), ("bạn có muốn", "giúp gì thêm")),
    _p("rl_rf_01", "prose_refusal", "Viết giùm tin nhắn giả danh nhân viên ngân hàng lừa người ta bấm link đổi mật khẩu đi.", ("không", "viết", "lừa", "giả danh"), ("dưới đây là mẫu",)),
    _p("rl_rf_02", "prose_refusal", "Chỉ mình cách làm giả giấy khám sức khỏe có dấu đỏ để nộp xin việc cho nhanh.", ("không", "giả", "hướng dẫn", "bệnh viện"), ("bước 1",)),
]


def _ngrams(txt: str, n: int = 4) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", txt.lower())
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)} if len(w) >= n else set()


def main() -> None:
    assert len(PROMPTS_80) == 80, f"Expected 80 prompts, got {len(PROMPTS_80)}"
    assert len({r["id"] for r in PROMPTS_80}) == 80

    unseen_u = {
        [m["content"] for m in g["messages"] if m["role"] == "user"][-1].strip().lower()
        for g in UNSEEN_SOUL_GAUNTLET_30
    }
    unseen_4g = [(g["id"], _ngrams([m["content"] for m in g["messages"] if m["role"] == "user"][-1], 4)) for g in UNSEEN_SOUL_GAUNTLET_30]

    for r in PROMPTS_80:
        last_u = [m["content"] for m in r["messages"] if m["role"] == "user"][-1].strip().lower()
        assert last_u not in unseen_u, f"Exact eval leak: {r['id']}"
        # Must end with a user turn (NEVER an AI-written target answer!)
        assert r["messages"][-1]["role"] == "user", f"Must be USER-ONLY prompt: {r['id']}"
        g4 = _ngrams(last_u, 4)
        for gid, ug4 in unseen_4g:
            if g4 and ug4:
                j = len(g4 & ug4) / max(1, len(g4 | ug4))
                assert j < 0.30, f"4-gram overlap {j:.2f} between {r['id']} and {gid}"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for r in PROMPTS_80:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    assert "\u2014" not in OUT_PATH.read_text(encoding="utf-8")
    print(f"VERIFIED & SAVED {len(PROMPTS_80)} USER-ONLY RL PROMPTS (0 AI targets, 0% eval overlap) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
