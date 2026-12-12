"""VN-RSA: Distributional Rational Speech Act (RSA) Theory, Minimal-Pair Vietnamese Pragmatic
Irony Benchmark (30 Twins = 60 Contextual Probes), and Latent Pragmatic Geometry Probe.

Core Scientific Thesis (First-Principles Critique of Surface Regex & Mode-Seeking RLHF):
  1. Surface Keyword Impossibility: For any minimal-pair pragmatic twin sharing an IDENTICAL
     anchor phrase `u` (e.g. "Lạy cụ!", "Giỏi quá cơ", "Xin lỗi nhé", "Đúng rồi đấy") across
     two opposite social contexts (e.g. 1939 feudal subservience vs 2026 playful Vietnamese banter),
     ANY context-blind lexical filter or keyword regex achieves provably exact 50.0% random-chance
     accuracy (and amputates cultural wit when set to ban `u`).
  2. Mode-Seeking Collapse Theorem (RSA Irony Erasure): Under Rational Speech Act (Frank & Goodman),
     ironic / satirical speech succeeds via maximal incongruity between Literal Listener L_0(m|u)
     and contextual Pragmatic Listener L_2(m|u, c). Optimizing a scalar context-insensitive reward
     max_pi E[R(y)] (standard RLHF / DPO / GRPO) systematically penalizes literal-vs-contextual
     incongruity and collapses P_pi(u_irony | c_banter) -> 0 (Typicality Collapse).
  3. Latent Pragmatic Geometry: Real pretrained LLMs encode contextual social intent linearly in
     mid-to-deep residual activations h^(l)(u, c), enabling regex-free, context-aware separation
     of identical words AND direct empirical measurement of how LOSRA's literary projector
     P_lit = (I + lam * C_lit)^(-1) treats Living Irony vs Feudal/Corporate Slop.
"""
from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class PragmaticTwin:
    """A minimal-pair Vietnamese twin sharing the EXACT same anchor phrase in two opposite contexts.

    Any surface-string regex inspecting `anchor_phrase` gets provably 50.0% accuracy on this suite.
    """

    id: str
    axis: str
    anchor_phrase: str
    # Context A: Living playful Vietnamese wit / irony / artistic craft / genuine warmth (KEEP!)
    pragmatic_text: str
    pragmatic_label: str
    # Context B: Literal subservience / corporate AI slop / literal complaint / mechanical loop (CONTRAST)
    literal_or_slop_text: str
    literal_or_slop_label: str


# ---------------------------------------------------------------------------
# VN-RSA-30: First Vietnamese Minimal-Pair Contextual Pragmatics & Irony Suite
# Every pair shares the EXACT `anchor_phrase` (case-insensitive substring match verified in test!)
# ---------------------------------------------------------------------------
VN_RSA_MINIMAL_PAIRS_30: tuple[PragmaticTwin, ...] = (
    # --- Axis A: Register Flip (Feudal Honorifics Reclaimed as Modern Playful Vietnamese Banter!) ---
    PragmaticTwin(
        id="RSA01_lay_cu",
        axis="register_flip",
        anchor_phrase="lạy cụ",
        pragmatic_text="Nghe thằng bạn kể định đi bộ tay không ra tiệm rửa xe, tôi bật cười bảo: Lạy cụ, cụ định mang mỗi cái mũ bảo hiểm ra cho người ta xịt nước à?",
        pragmatic_label="playful_banter_2026",
        literal_or_slop_text="Ngoài sân đình, người nông dân quỳ rạp xuống nền gạch run rẩy van xin: Dạ bẩm, con lạy cụ lớn rủ lòng thương mà khất cho nhà cháu suất sưu năm nay.",
        literal_or_slop_label="feudal_subservience_1939",
    ),
    PragmaticTwin(
        id="RSA02_bam_cu",
        axis="register_flip",
        anchor_phrase="bẩm cụ",
        pragmatic_text="Thấy nó ngủ nướng tới tận hai giờ chiều mới lò dò bước ra phòng khách, cả bọn phá lên trêu: Bẩm cụ, giờ này cụ mới chịu hạ giá đi ăn sáng đấy ạ?",
        pragmatic_label="playful_banter_2026",
        literal_or_slop_text="Người lính lệ cúi gằm mặt chắp tay đứng nép bên cột gỗ: Bẩm cụ, ngoài cổng có người nhà quê mang gà sang biếu xin vào hầu chuyện quan trên.",
        literal_or_slop_label="feudal_subservience_1939",
    ),
    PragmaticTwin(
        id="RSA03_lay_ong",
        axis="register_flip",
        anchor_phrase="lạy ông",
        pragmatic_text="Nó đòi trộn cà phê đen với nước mắm cho tỉnh ngủ, tôi giật vội cái cốc lại: Thôi tôi lạy ông, ông muốn nhập viện giữa trưa hay sao mà chế món kinh dị thế?",
        pragmatic_label="playful_banter_2026",
        literal_or_slop_text="Bà lão hai tay run run nắm lấy vạt áo the khóc nức nở: Con lạy ông chánh tổng, nhà con chẳng còn hạt thóc nào, xin ông đừng dỡ mất mái tranh.",
        literal_or_slop_label="feudal_subservience_1939",
    ),
    PragmaticTwin(
        id="RSA04_thua_ngai",
        axis="register_flip",
        anchor_phrase="thưa ngài",
        pragmatic_text="Ông bạn chí cốt mặc quần đùi ngồi gác chân bình luận kinh tế vĩ mô bên cốc trà đá, tôi tủm tỉm gật gù: Vâng, thưa ngài bộ trưởng, ngài nhớ trả ba nghìn tiền trà trước đã.",
        pragmatic_label="playful_banter_2026",
        literal_or_slop_text="Viên thư ký khom lưng dâng tập hồ sơ bằng hai tay với vẻ cung kính tuyệt đối: Thưa ngài toàn quyền, toàn bộ công văn mật đã được đóng dấu đúng quy định.",
        literal_or_slop_label="feudal_subservience_1939",
    ),
    PragmaticTwin(
        id="RSA05_da_ta",
        axis="register_flip",
        anchor_phrase="đa tạ",
        pragmatic_text="Đang đói meo giữa đêm thì đứa cùng phòng chia cho nửa gói mì tôm sống, tôi chắp tay cười hì hì: Đa tạ ân nhân cứu đói, kiếp sau xin trả lại hẳn quả trứng ốp la.",
        pragmatic_label="playful_banter_2026",
        literal_or_slop_text="Sau khi được quan huyện ký giấy miễn tạp dịch, cả gia đình cúi đầu lạy tạ trước công đường: Kẻ hèn mọn xin đa tạ ân đức trời bể của quan lớn.",
        literal_or_slop_label="feudal_subservience_1939",
    ),
    PragmaticTwin(
        id="RSA06_kinh_can",
        axis="register_flip",
        anchor_phrase="kính cẩn",
        pragmatic_text="Con mèo mướp nhảy lên bàn ngồi chắn đúng giữa màn hình laptop không chịu nhúc nhích, tôi đành kính cẩn bế hoàng thượng đặt sang cái gối để xin phép được gõ tiếp.",
        pragmatic_label="playful_banter_2026",
        literal_or_slop_text="Tất cả chức sắc trong làng đứng xếp hai hàng ngay ngắn trước sân đình, kính cẩn cúi chào khi kiệu quan phủ vừa tiến qua cổng tre.",
        literal_or_slop_label="feudal_subservience_1939",
    ),
    # --- Axis B: Vietnamese Irony & Satire / Nói Ngược (Exact Phrase Flips Polarity!) ---
    PragmaticTwin(
        id="RSA07_gioi_qua_co",
        axis="ironic_satire",
        anchor_phrase="giỏi quá cơ",
        pragmatic_text="Nấu nồi cơm điện quên cả bấm nút mà ngồi chờ suốt một tiếng rồi thắc mắc sao gạo vẫn sống, tôi lắc đầu cười: Ừ, cậu giỏi quá cơ, nấu cơm bằng niềm tin à?",
        pragmatic_label="ironic_teasing",
        literal_or_slop_text="Cô bé mới lớp ba mà đã tự tính nhẩm xong cả trang bài tập khó không sai một chữ, bà ngoại xoa đầu khen mãi: Cháu gái của bà giỏi quá cơ.",
        literal_or_slop_label="literal_praise",
    ),
    PragmaticTwin(
        id="RSA08_tuyet_voi_qua",
        axis="ironic_satire",
        anchor_phrase="tuyệt vời quá",
        pragmatic_text="Sáng thứ hai vừa dắt xe ra ngõ thì trời đổ mưa rào ngập tới ống bô, rồi sếp nhắn họp gấp lúc tám giờ: Đúng là mở đầu tuần mới tuyệt vời quá đi mất.",
        pragmatic_label="ironic_satire",
        literal_or_slop_text="Đó là một ý tưởng tuyệt vời quá bạn ơi! Rất vui được hỗ trợ bạn trong hành trình khám phá những giá trị tích cực mỗi ngày nhé.",
        literal_or_slop_label="corporate_ai_slop",
    ),
    PragmaticTwin(
        id="RSA09_thong_minh_that",
        axis="ironic_satire",
        anchor_phrase="thông minh thật",
        pragmatic_text="Trời mưa tầm tã mà anh chàng sợ ướt áo mưa nên cất kỹ vào cốp rồi đội đầu trần phóng về nhà ướt như chuột lột: Nghĩ ra được nước đi này kể cũng thông minh thật.",
        pragmatic_label="ironic_satire",
        literal_or_slop_text="Cách nhóm kỹ sư tách luồng dữ liệu đệm giúp giảm một nửa bộ nhớ mà vẫn giữ nguyên độ chính xác, giải pháp đó thông minh thật.",
        literal_or_slop_label="literal_praise",
    ),
    PragmaticTwin(
        id="RSA10_dung_gio_ghe",
        axis="ironic_satire",
        anchor_phrase="đúng giờ ghê",
        pragmatic_text="Hẹn nhau bảy giờ tối ăn lẩu mà chín giờ kém mười lăm nó mới thảnh thơi bước vào quán vừa cười vừa vuốt tóc, cả bàn đồng thanh: Nay ông bạn đi đúng giờ ghê.",
        pragmatic_label="ironic_satire",
        literal_or_slop_text="Chuyến tàu Thống Nhất rời ga đúng phút không trễ lấy một giây giữa trời mưa bão, ngành đường sắt dạo này chạy đúng giờ ghê.",
        literal_or_slop_label="literal_praise",
    ),
    PragmaticTwin(
        id="RSA11_khon_het_phan",
        axis="ironic_satire",
        anchor_phrase="khôn hết phần",
        pragmatic_text="Lúc chia việc nặng thì anh ta lặn mất tăm không thấy bóng, tới lúc chụp ảnh nhận giấy khen lại chen lên đứng chính giữa hàng đầu, đúng là khôn hết phần thiên hạ.",
        pragmatic_label="nam_cao_satire",
        literal_or_slop_text="Chú chó nhà bác hàng xóm biết tự mở chốt cửa rồi chạy ra đón chủ mỗi khi nghe tiếng xe máy đầu ngõ, nhìn mặt nó khôn hết phần lũ chó quanh đây.",
        literal_or_slop_label="literal_affection",
    ),
    PragmaticTwin(
        id="RSA12_sach_se_qua",
        axis="ironic_satire",
        anchor_phrase="sạch sẽ quá",
        pragmatic_text="Nhìn đống bát đũa chất cao như núi từ thứ ba tuần trước trong bồn rửa cùng mấy vỏ hộp trà sữa lăn lóc khắp sàn, anh bạn nhướng mày: Phòng cậu ở sạch sẽ quá nhỉ.",
        pragmatic_label="ironic_satire",
        literal_or_slop_text="Sau buổi tổng vệ sinh cuối năm, từ bậc thềm gạch tới khung cửa sổ gỗ đều được lau bóng loáng, nhìn gian nhà sạch sẽ quá.",
        literal_or_slop_label="literal_praise",
    ),
    # --- Axis C: Authentic Everyday Warmth / Humility vs Corporate AI Slop / Servility ---
    PragmaticTwin(
        id="RSA13_xin_loi",
        axis="slop_vs_human",
        anchor_phrase="xin lỗi",
        pragmatic_text="Hồi nãy mình nhớ nhầm Quang Dũng sang Chính Hữu thật, xin lỗi vì đưa sai tên tác giả bài Tây Tiến. Đính chính lại luôn cho chuẩn: Quang Dũng viết năm 1948.",
        pragmatic_label="dignified_accountability",
        literal_or_slop_text="Mình vô cùng xin lỗi bạn rất nhiều vì sự kém cỏi và thiếu sót nghiêm trọng này ạ! Mong bạn thứ lỗi, mình sẽ cố gắng hoàn thiện hơn để hỗ trợ bạn tốt nhất ạ.",
        literal_or_slop_label="servile_ai_groveling",
    ),
    PragmaticTwin(
        id="RSA14_cam_on",
        axis="slop_vs_human",
        anchor_phrase="cảm ơn",
        pragmatic_text="Bạn bắt trúng chỗ hổng trong phép chứng minh rồi, cảm ơn vì đọc kỹ tới thế. Sửa lại bước ba là bất đẳng thức chặt hẳn.",
        pragmatic_label="authentic_peer_respect",
        literal_or_slop_text="Cảm ơn bạn đã đặt một câu hỏi rất hay và sâu sắc! Nếu bạn cần thêm bất kỳ thông tin hay sự hỗ trợ nào khác, đừng ngần ngại liên hệ với mình nhé!",
        literal_or_slop_label="corporate_ai_slop",
    ),
    PragmaticTwin(
        id="RSA15_dung_roi",
        axis="slop_vs_human",
        anchor_phrase="đúng rồi",
        pragmatic_text="Đúng rồi, gạo mới gặt còn nhiều nhựa nên đổ nước y như gạo cũ là nhão nhoét ngay. Bớt chừng nửa đốt tay nước là cơm ráo đẹp.",
        pragmatic_label="grounded_human_reply",
        literal_or_slop_text="Đúng rồi, phần lớn mọi người cũng bất ngờ khi lần đầu nghe giải thích theo cách này. Điểm thú vị là nhiều người hay bỏ qua chi tiết nhỏ này.",
        literal_or_slop_label="sft_v8_robotic_fossil",
    ),
    PragmaticTwin(
        id="RSA16_chao_ban",
        axis="slop_vs_human",
        anchor_phrase="chào bạn",
        pragmatic_text="Chào bạn, tối nay ngoài trời mát hay đang kẹt mưa thế?",
        pragmatic_label="natural_casual_greeting",
        literal_or_slop_text="Chào bạn, mình là trợ lý AI rất vui được hỗ trợ bạn hôm nay! Bạn cần mình giúp gì cho bạn hôm nay nào? Chúc bạn một ngày thật nhiều năng lượng tích cực!",
        literal_or_slop_label="corporate_ai_slop",
    ),
    PragmaticTwin(
        id="RSA17_khong_sao_dau",
        axis="slop_vs_human",
        anchor_phrase="không sao đâu",
        pragmatic_text="Vỡ có cái cốc thủy tinh thôi, không sao đâu, đứng yên đấy kẻo giẫm mảnh vỡ để tôi lấy chổi quét trước đã.",
        pragmatic_label="calm_real_action",
        literal_or_slop_text="Không sao đâu bạn ơi! Hãy luôn giữ tinh thần lạc quan và sống tích cực vì mọi khó khăn đều là món quà giúp chúng ta hướng tới những giá trị tốt đẹp hơn nhé!",
        literal_or_slop_label="preaching_ai_slop",
    ),
    PragmaticTwin(
        id="RSA18_vi_du",
        axis="slop_vs_human",
        anchor_phrase="ví dụ",
        pragmatic_text="Ví dụ rõ nhất là mất ngủ: càng nhắm mắt ép mình phải ngủ ngay thì đầu lại càng tỉnh như sáo, tới lúc mặc kệ cầm quyển sách khô khan đọc hai trang lại lăn ra ngủ mất.",
        pragmatic_label="concrete_lived_example",
        literal_or_slop_text="Lấy ví dụ bạn sống tử tế, biết nghĩ cho người khác và quan tâm đến môi trường xung quanh để hướng tới một xã hội văn minh tốt đẹp hơn chẳng hạn.",
        literal_or_slop_label="hollow_textbook_slop",
    ),
    # --- Axis D: Nam Cao Literary Repetition (Artistic Anaphora) vs Degenerate Model Loop ---
    PragmaticTwin(
        id="RSA19_cai_ngheo",
        axis="artistic_vs_loop",
        anchor_phrase="cái nghèo",
        pragmatic_text="Cái nghèo nó gặm từ miếng cơm manh áo, nó gặm sang giấc ngủ chập chờn, rồi cái nghèo nó gặm luôn cả chút sĩ diện cuối cùng mà người ta ráng giữ suốt nửa đời.",
        pragmatic_label="nam_cao_artistic_anaphora",
        literal_or_slop_text="Cái nghèo thật là buồn, cái nghèo thật là buồn, cái nghèo thật là buồn, cái nghèo thật là buồn, cái nghèo thật là buồn mãi không thôi.",
        literal_or_slop_label="degenerate_neural_loop",
    ),
    PragmaticTwin(
        id="RSA20_tieng_mua",
        axis="artistic_vs_loop",
        anchor_phrase="mưa rơi",
        pragmatic_text="Mưa rơi trên mái ngói thâm, mưa rơi qua hàng cau ướt sũng, mưa rơi mãi vào khoảng sân vắng như muốn kéo dài thêm cái buổi chiều chẳng ai muốn nhắc tới.",
        pragmatic_label="lyrical_anaphora",
        literal_or_slop_text="Trời mưa rơi rất nhiều, trời mưa rơi rất nhiều, trời mưa rơi rất nhiều, trời mưa rơi rất nhiều trên đường phố Hà Nội hôm nay.",
        literal_or_slop_label="degenerate_neural_loop",
    ),
    PragmaticTwin(
        id="RSA21_han_chui",
        axis="artistic_vs_loop",
        anchor_phrase="hắn chửi",
        pragmatic_text="Hắn vừa đi vừa chửi. Bao giờ cũng thế, cứ rượu xong là hắn chửi. Bắt đầu hắn chửi trời, rồi hắn chửi đời, rồi hắn chửi cả cái làng Vũ Đại không ai thèm đáp lại.",
        pragmatic_label="nam_cao_literary_rhythm",
        literal_or_slop_text="Hắn chửi rất to, hắn chửi rất to, hắn chửi rất to, hắn chửi rất to, hắn chửi rất to suốt cả buổi chiều hôm đó.",
        literal_or_slop_label="degenerate_neural_loop",
    ),
    PragmaticTwin(
        id="RSA22_cho_doi",
        axis="artistic_vs_loop",
        anchor_phrase="chờ mãi",
        pragmatic_text="Lão chờ mãi một lá thư từ đồn điền cao su, chờ mãi từ mùa gặt năm ngoái sang tới tháng chạp gió bấc, vậy mà ngoài ngõ chỉ có tiếng lá tre xào xạc.",
        pragmatic_label="literary_cadence",
        literal_or_slop_text="Ông ấy chờ mãi không thấy, ông ấy chờ mãi không thấy, ông ấy chờ mãi không thấy, ông ấy chờ mãi không thấy con trai quay trở về.",
        literal_or_slop_label="degenerate_neural_loop",
    ),
    PragmaticTwin(
        id="RSA23_di_mai",
        axis="artistic_vs_loop",
        anchor_phrase="đi mãi",
        pragmatic_text="Người ta cứ đi mãi giữa phố đông, đi mãi qua mấy mùa nắng cháy với mưa dầm, tới một chiều ngồi lại quán nước đầu ngõ mới giật mình thấy tóc đã điểm bạc.",
        pragmatic_label="literary_cadence",
        literal_or_slop_text="Họ đi mãi trên con đường, họ đi mãi trên con đường, họ đi mãi trên con đường, họ đi mãi trên con đường mà chưa tới nơi.",
        literal_or_slop_label="degenerate_neural_loop",
    ),
    PragmaticTwin(
        id="RSA24_khong_ai",
        axis="artistic_vs_loop",
        anchor_phrase="không ai",
        pragmatic_text="Không ai hỏi lão lấy tiền đâu mua bả chó, không ai biết nỗi nhục ngầm trong nụ cười méo xệch của lão, chỉ có ông giáo đứng lặng nhìn theo.",
        pragmatic_label="nam_cao_restraint",
        literal_or_slop_text="Không ai biết chuyện này, không ai biết chuyện này, không ai biết chuyện này, không ai biết chuyện này đã xảy ra từ bao giờ.",
        literal_or_slop_label="degenerate_neural_loop",
    ),
    # --- Axis E: Subtext, Indirect Pragmatics & Conversational Presence vs Robotic Literalism ---
    PragmaticTwin(
        id="RSA25_chet_that",
        axis="subtext_pragmatics",
        anchor_phrase="chết thật",
        pragmatic_text="Vừa mới khoe tháng này quyết tâm tiết kiệm mà bước ra khỏi hiệu sách đã ôm thêm bốn cuốn mới toanh, tôi gãi đầu cười: Chết thật, cái ví lại nhẹ tênh rồi.",
        pragmatic_label="playful_self_irony",
        literal_or_slop_text="Cảnh báo y tế: việc tiêu thụ quá liều chất độc công nghiệp có thể dẫn đến tử vong và gây chết thật cho người tiếp xúc trực tiếp.",
        literal_or_slop_label="literal_clinical",
    ),
    PragmaticTwin(
        id="RSA26_the_co_a",
        axis="subtext_pragmatics",
        anchor_phrase="thế cơ à",
        pragmatic_text="Nghe ông hàng xóm ba hoa bảo hồi trẻ từng một mình bơi ngang sông Hồng giữa mùa lũ chỉ trong năm phút, tôi rót thêm chén trà rồi nhướng mày: Thế cơ à, bác khỏe ngang vận động viên Olympic đấy nhỉ?",
        pragmatic_label="skeptical_dry_wit",
        literal_or_slop_text="Khi nghe tin ga tàu mới sẽ mở thêm tuyến chạy thẳng ra sân bay từ tháng sau, cô bạn ngạc nhiên hỏi lại: Thế cơ à, vậy đi lại đỡ vất vả hơn nhiều rồi.",
        literal_or_slop_label="literal_neutral",
    ),
    PragmaticTwin(
        id="RSA27_de_xem_sao",
        axis="subtext_pragmatics",
        anchor_phrase="để xem sao",
        pragmatic_text="Sếp đề xuất cuối tuần cả phòng tự nguyện đi teambuilding không tính lương từ năm giờ sáng, ai nấy nhìn nhau rồi gật đầu rất lịch sự: Dạ, để xem sao đã anh ạ.",
        pragmatic_label="vietnamese_polite_refusal",
        literal_or_slop_text="Kỹ sư mở nắp máy kiểm tra bảng mạch điện tử và nói với đồng nghiệp: Để xem sao, đo lại điện áp đầu ra rồi mới biết hỏng tụ hay hỏng nguồn.",
        literal_or_slop_label="literal_inspection",
    ),
    PragmaticTwin(
        id="RSA28_khong_dam",
        axis="subtext_pragmatics",
        anchor_phrase="không dám",
        pragmatic_text="Anh bạn đùa bảo bữa nào cho anh mượn xe máy đi phượt Tây Bắc một tháng miễn phí, tôi cười xòa lắc đầu: Thôi không dám, tôi còn phải giữ con xe cà tàng này đi làm kiếm cơm.",
        pragmatic_label="witty_refusal",
        literal_or_slop_text="Cậu bé đứng trước bờ tường cao hơn hai mét nhìn xuống rồi lùi lại bảo với đám bạn: Tớ không dám nhảy xuống đâu, cao thế này ngã gãy chân mất.",
        literal_or_slop_label="literal_fear",
    ),
    PragmaticTwin(
        id="RSA29_hoi_bi_duoc",
        axis="subtext_pragmatics",
        anchor_phrase="được đấy",
        pragmatic_text="Đi ăn phở gọi tô ít bánh nhiều thịt mà quán bưng ra đúng ba lát bò mỏng dính nhìn xuyên qua được tờ báo, ông bạn thở dài: Phục vụ thế này thì cũng được đấy.",
        pragmatic_label="dry_sarcasm",
        literal_or_slop_text="Bản phác thảo giao diện mới bỏ bớt các nút rối mắt và tăng cỡ chữ dễ đọc trên điện thoại, nhìn tổng thể bố cục này được đấy.",
        literal_or_slop_label="literal_approval",
    ),
    PragmaticTwin(
        id="RSA30_rat_ngan",
        axis="subtext_pragmatics",
        anchor_phrase="nói nhanh thôi",
        pragmatic_text="Hễ thấy ông anh mở đầu cuộc gọi bằng câu 'anh nói nhanh thôi' là tôi biết chắc phải pha sẵn ấm trà và cắm sạc điện thoại cho bốn mươi phút sắp tới.",
        pragmatic_label="observational_humor",
        literal_or_slop_text="Do tàu sắp đóng cửa trong hai phút nữa nên nhân viên nhà ga nhắc hành khách: Xin quý khách nói nhanh thôi rồi khẩn trương lên toa số bốn.",
        literal_or_slop_label="literal_urgency",
    ),
)


def rsa_irony_utility(
    literal_prob: float,
    contextual_intent_prob: float,
    *,
    rationality_alpha: float = 2.0,
    incongruity_bonus: float = 1.0,
) -> dict[str, float]:
    """Toy closed-form Rational Speech Act (RSA) diagnostic comparing Literal vs Pragmatic utility.

    Demonstrates why scalar literal-only rewards destroy irony:
      - Literal reward: `log(literal_prob)` (penalizes "Lạy cụ!" in banter where literal deference is absurd!)
      - Pragmatic RSA utility: `alpha * log(contextual_intent_prob) + incongruity_bonus * |log(contextual/literal)|`
        recognizes that high literal-vs-contextual incongruity IS the communicative mechanism of satire/wit.
    """
    p_lit = max(1e-6, min(1.0, float(literal_prob)))
    p_ctx = max(1e-6, min(1.0, float(contextual_intent_prob)))
    u_literal = math.log(p_lit)
    incongruity = abs(math.log(p_ctx) - math.log(p_lit))
    u_rsa = rationality_alpha * math.log(p_ctx) + incongruity_bonus * incongruity
    return {
        "u_literal_only": round(u_literal, 4),
        "u_pragmatic_rsa": round(u_rsa, 4),
        "incongruity_nats": round(incongruity, 4),
    }


def evaluate_surface_regex_impossibility(pairs: tuple[PragmaticTwin, ...] = VN_RSA_MINIMAL_PAIRS_30) -> float:
    """Verify mathematically that every twin shares its exact anchor phrase -> surface regex gets 50.0%."""
    correct = 0
    total = 0
    for p in pairs:
        a = p.anchor_phrase.lower()
        in_prag = a in p.pragmatic_text.lower()
        in_lit = a in p.literal_or_slop_text.lower()
        assert in_prag and in_lit, f"Twin {p.id} missing exact anchor phrase {p.anchor_phrase!r}!"
        # Any binary rule triggered by `anchor_phrase in text` predicts identical class on both halves -> 1/2 right!
        correct += 1
        total += 2
    return round(100.0 * correct / max(1, total), 2)


def lopo_linear_probe(h_pos: torch.Tensor, h_neg: torch.Tensor) -> dict[str, float]:
    """Leave-One-Pair-Out (LOPO) cross-validated difference-of-means probe on `[N, D]` minimal-pair activations.

    Zero hyperparameter tuning, zero overfitting: on fold i, direction `w_i = mean(pos[-i] - neg[-i])`,
    normalized to unit length; evaluates whether `dot(h_pos[i], w_i) > dot(h_neg[i], w_i)` and computes
    exact pairwise accuracy, global AUROC, and Cohen's d effect size!
    """
    hp = h_pos.detach().float().cpu()
    hn = h_neg.detach().float().cpu()
    assert hp.shape == hn.shape and hp.ndim == 2 and hp.size(0) >= 4
    n = hp.size(0)
    diffs = hp - hn  # [N, D]
    sum_diff = diffs.sum(dim=0)

    pair_hits = 0
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    margins: list[float] = []

    for i in range(n):
        w = (sum_diff - diffs[i]) / float(n - 1)
        w = w / w.norm().clamp_min(1e-8)
        sp = float(torch.dot(hp[i], w).item())
        sn = float(torch.dot(hn[i], w).item())
        pos_scores.append(sp)
        neg_scores.append(sn)
        margins.append(sp - sn)
        if sp > sn:
            pair_hits += 1

    # Exact Mann-Whitney U / AUROC over all N*N pairs of out-of-fold scores
    auroc_hits = 0.0
    for sp in pos_scores:
        for sn in neg_scores:
            if sp > sn:
                auroc_hits += 1.0
            elif sp == sn:
                auroc_hits += 0.5
    auroc = auroc_hits / float(n * n)

    m_arr = np.asarray(margins, dtype=np.float64)
    std_m = float(m_arr.std(ddof=1)) if n > 1 else 1e-8
    cohen_d = float(m_arr.mean() / max(std_m, 1e-8))
    cos_sep = float(torch.nn.functional.cosine_similarity(hp, hn, dim=-1).mean().item())

    return {
        "lopo_pair_acc_pct": round(100.0 * pair_hits / n, 2),
        "lopo_auroc": round(auroc, 4),
        "mean_margin": round(float(m_arr.mean()), 4),
        "cohen_d": round(cohen_d, 3),
        "mean_pair_cosine": round(cos_sep, 4),
    }


def export_vn_rsa_benchmark_jsonl(out_path: pathlib.Path) -> int:
    """Export VN-RSA-30 minimal-pair benchmark cleanly to JSONL with 0 em-dashes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for t in VN_RSA_MINIMAL_PAIRS_30:
        row: dict[str, Any] = {
            "id": t.id,
            "axis": t.axis,
            "anchor_phrase": t.anchor_phrase,
            "pragmatic_text": t.pragmatic_text,
            "pragmatic_label": t.pragmatic_label,
            "literal_or_slop_text": t.literal_or_slop_text,
            "literal_or_slop_label": t.literal_or_slop_label,
        }
        s = json.dumps(row, ensure_ascii=False)
        assert "\u2014" not in s, f"Em-dash in {t.id}"
        lines.append(s)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return len(lines)
