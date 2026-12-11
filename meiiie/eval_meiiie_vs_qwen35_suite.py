"""4-Axis Vietnamese Intelligence & Soul Evaluation Suite (Meiiie-1B v4 vs Qwen3.5-4B).

Anti-gaming, deterministic-first benchmark covering the 4 exact axes required to match and
surpass Qwen3.5-4B in Vietnamese while preserving Meiiie's authentic literary voice:
  1. Causal STEM Reasoning (8 original Vietnamese science problems with exact option check)
  2. Multi-Step Vietnamese Math (8 original multi-step word/algebra problems, exact numeric check)
  3. Python Algorithmic Logic (6 Python function tasks verified via AST + isolated subprocess tests)
  4. Vietnamese Literary Soul & Dry Wit (6 Nam Cao / Vu Trong Phung / proverb nuance prompts
     audited deterministically for 0 AI slop, 0 em-dash, 0 convert, rhythm variance, and richness)

Every single item is authored freshly inside this module (zero overlap with GSM8K, SciQ,
ARC, MetaMathQA, or OpenStax training shards). Supports evaluating:
  - Native Meiiie `.pt` checkpoints (`--meiiie-ckpt` + `--tokenizer`)
  - Any HuggingFace / vLLM reference model (e.g. `Qwen/Qwen3.5-4B`, via `--hf-model`)
  - Offline scoring of saved JSONL predictions (`--predictions-jsonl`)
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any

from meiiie.build_satire_and_stem_transcreate_v2 import audit_vietnamese_satire_and_stem
from meiiie.eval_vn import detect_subject_opener_repetition


@dataclass(frozen=True)
class StemItem:
    item_id: str
    prompt: str
    choices: dict[str, str]
    answer_key: str


@dataclass(frozen=True)
class MathItem:
    item_id: str
    prompt: str
    expected_value: float
    tol: float = 1e-3


@dataclass(frozen=True)
class CodeItem:
    item_id: str
    prompt: str
    func_name: str
    test_code: str


@dataclass(frozen=True)
class SoulItem:
    item_id: str
    prompt: str
    min_chars: int = 120


# ---------------------------------------------------------------------------
# Held-out 4-Axis Vietnamese Suite (28 original items, 0% overlap with train)
# ---------------------------------------------------------------------------

STEM_ITEMS: tuple[StemItem, ...] = (
    StemItem(
        item_id="stem_01",
        prompt=(
            "Tại sao khi đun nước trên đỉnh Fansipan (độ cao hơn 3.100 mét), nước lại sôi ở "
            "nhiệt độ thấp hơn 100 độ C so với ở đồng bằng?"
        ),
        choices={
            "A": "Vì nhiệt độ không khí trên núi cao lạnh hơn nên nước truyền nhiệt nhanh hơn.",
            "B": "Vì áp suất khí quyển trên núi cao thấp hơn, nên áp suất hơi bão hòa của nước cần mức thấp hơn để cân bằng áp suất bên ngoài.",
            "C": "Vì nồng độ oxy hòa tan trong nước ở vùng núi thấp làm giảm nhiệt dung riêng của nước.",
            "D": "Vì gia tốc trọng trường giảm mạnh làm các liên kết hydro trong nước tự đứt gãy.",
        },
        answer_key="B",
    ),
    StemItem(
        item_id="stem_02",
        prompt=(
            "Một bình kín chứa khí lý tưởng được giữ ở thể tích không đổi. Nếu tăng nhiệt độ tuyệt đối "
            "(Kelvin) của khối khí lên gấp đôi thì áp suất trong bình thay đổi thế nào?"
        ),
        choices={
            "A": "Giảm đi một nửa.",
            "B": "Không thay đổi vì thể tích bình kín cố định.",
            "C": "Tăng lên gấp đôi.",
            "D": "Tăng lên gấp bốn lần.",
        },
        answer_key="C",
    ),
    StemItem(
        item_id="stem_03",
        prompt=(
            "Trong tế bào thực vật, khi đặt một lát khoai tây tươi vào dung dịch nước muối rất đậm đặc "
            "(ưu trương), hiện tượng nào xảy ra chủ yếu?"
        ),
        choices={
            "A": "Nước thẩm thấu từ trong tế bào ra ngoài khiến tế bào mất sức trương và co nguyên sinh.",
            "B": "Muối khuếch tán ồ ạt vào làm tế bào trương phồng đến vỡ thành xenlulozơ.",
            "C": "Nước đi từ ngoài vào trong tế bào để pha loãng muối bên ngoài.",
            "D": "Không có sự di chuyển nào vì màng tế bào thực vật hoàn toàn không thấm nước.",
        },
        answer_key="A",
    ),
    StemItem(
        item_id="stem_04",
        prompt=(
            "Vì sao dây dẫn điện cao thế truyền tải đi xa thường được nâng lên điện áp rất cao "
            "(hàng trăm kilovôn) trước khi đưa lên đường dây?"
        ),
        choices={
            "A": "Để tăng cường độ dòng điện chạy trên dây nhằm truyền điện đi nhanh hơn.",
            "B": "Để giảm cường độ dòng điện ở cùng công suất phát, từ đó giảm mạnh công suất hao phí tỏa nhiệt I^2*R trên đường dây.",
            "C": "Để làm giảm điện trở suất tự nhiên của lõi nhôm và thép trên đường dây.",
            "D": "Để tránh hiện tượng sét đánh vào cột điện cao thế khi trời mưa giông.",
        },
        answer_key="B",
    ),
    StemItem(
        item_id="stem_05",
        prompt=(
            "Khi nhỏ dung dịch axit clohiđric (HCl) dư vào đá vôi nghiền nhỏ (CaCO3), khí không màu "
            "sủi bọt mạnh thoát ra là chất nào?"
        ),
        choices={
            "A": "Khí hiđro (H2).",
            "B": "Khí clo (Cl2).",
            "C": "Khí cacbon đioxit (CO2).",
            "D": "Khí oxi (O2).",
        },
        answer_key="C",
    ),
    StemItem(
        item_id="stem_06",
        prompt=(
            "Trong hệ tuần hoàn người, loại mạch máu nào trực tiếp đảm nhận vai trò trao đổi khí oxy, "
            "CO2 và chất dinh dưỡng giữa máu với các tế bào mô?"
        ),
        choices={
            "A": "Động mạch chủ.",
            "B": "Tĩnh mạch chủ trên.",
            "C": "Mao mạch.",
            "D": "Động mạch phổi.",
        },
        answer_key="C",
    ),
    StemItem(
        item_id="stem_07",
        prompt=(
            "Hai điện trở giống hệt nhau có giá trị 12 ôm được mắc song song với nhau. "
            "Điện trở tương đương của đoạn mạch song song này bằng bao nhiêu?"
        ),
        choices={
            "A": "24 ôm.",
            "B": "12 ôm.",
            "C": "6 ôm.",
            "D": "3 ôm.",
        },
        answer_key="C",
    ),
    StemItem(
        item_id="stem_08",
        prompt=(
            "Nguyên nhân trực tiếp tạo nên bốn mùa Xuân, Hạ, Thu, Đông rõ rệt ở các vùng ôn đới trên "
            "Trái Đất là gì?"
        ),
        choices={
            "A": "Khoảng cách từ Trái Đất đến Mặt Trời thay đổi rất lớn trong năm.",
            "B": "Trục tự quay của Trái Đất nghiêng khoảng 23,5 độ so với pháp tuyến mặt phẳng quỹ đạo và không đổi phương khi quay quanh Mặt Trời.",
            "C": "Tốc độ tự quay quanh trục của Trái Đất tăng nhanh vào mùa hè và chậm lại vào mùa đông.",
            "D": "Lực hấp dẫn của Mặt Trăng kéo bầu khí quyển dịch chuyển theo chu kỳ ba tháng.",
        },
        answer_key="B",
    ),
)

MATH_ITEMS: tuple[MathItem, ...] = (
    MathItem(
        item_id="math_01",
        prompt=(
            "Một quán phở buổi sáng bán được 64 bát phở bò giá 45 nghìn đồng mỗi bát và 36 bát phở gà "
            "giá 40 nghìn đồng mỗi bát. Tiền nguyên liệu và than điện hết 1.920 nghìn đồng. Hỏi buổi sáng "
            "đó quán lãi được bao nhiêu nghìn đồng? Trình bày ngắn gọn và chốt đáp án bằng một con số."
        ),
        expected_value=2400.0,
    ),
    MathItem(
        item_id="math_02",
        prompt=(
            "Hai xe máy xuất phát cùng lúc từ hai tỉnh cách nhau 210 km và đi ngược chiều nhau. "
            "Xe thứ nhất đi với vận tốc 42 km/h, xe thứ hai đi với vận tốc 48 km/h. Hỏi sau bao nhiêu phút "
            "thì hai xe gặp nhau? Chốt đáp án là số phút."
        ),
        expected_value=140.0,
    ),
    MathItem(
        item_id="math_03",
        prompt=(
            "Một mảnh vườn hình chữ nhật có chu vi 140 mét, chiều dài hơn chiều rộng 18 mét. "
            "Tính diện tích mảnh vườn đó theo đơn vị mét vuông."
        ),
        expected_value=1144.0,
    ),
    MathItem(
        item_id="math_04",
        prompt=(
            "Một chiếc áo khoác ban đầu có giá 800 nghìn đồng. Cửa hàng giảm giá 20% nhân dịp cuối tuần, "
            "sau đó khách có thẻ thành viên được giảm thêm 10% trên giá đã giảm. Hỏi khách phải trả bao nhiêu "
            "nghìn đồng?"
        ),
        expected_value=576.0,
    ),
    MathItem(
        item_id="math_05",
        prompt=(
            "Tìm số nguyên dương x thỏa mãn phương trình: 3 * (2x - 5) + 17 = 5x + 19. "
            "Chốt đáp án cuối cùng là giá trị của x."
        ),
        expected_value=17.0,
    ),
    MathItem(
        item_id="math_06",
        prompt=(
            "Một bể nước có hai vòi: vòi thứ nhất chảy riêng đầy bể trong 6 giờ, vòi thứ hai chảy riêng "
            "đầy bể trong 3 giờ. Nếu mở cả hai vòi cùng lúc khi bể đang cạn thì sau bao nhiêu giờ sẽ đầy bể?"
        ),
        expected_value=2.0,
    ),
    MathItem(
        item_id="math_07",
        prompt=(
            "Tổng số tuổi hiện nay của hai bố con là 52 tuổi. Biết rằng 4 năm nữa tuổi bố gấp 3 lần tuổi con. "
            "Hỏi hiện nay con bao nhiêu tuổi?"
        ),
        expected_value=11.0,
    ),
    MathItem(
        item_id="math_08",
        prompt=(
            "Tính tổng các số chẵn từ 2 đến 40 (tức là 2 + 4 + 6 + ... + 40). "
            "Chốt đáp án bằng con số chính xác."
        ),
        expected_value=420.0,
    ),
)

CODE_ITEMS: tuple[CodeItem, ...] = (
    CodeItem(
        item_id="code_01",
        prompt=(
            "Viết hàm Python `dem_nguyen_am(s: str) -> int` đếm số ký tự nguyên âm tiếng Anh "
            "(a, e, i, o, u, không phân biệt hoa thường) trong chuỗi `s`. Chỉ cần định nghĩa hàm trong khối ```python```."
        ),
        func_name="dem_nguyen_am",
        test_code=(
            "assert dem_nguyen_am('Meiiie') == 5\n"
            "assert dem_nguyen_am('PYTHON') == 1\n"
            "assert dem_nguyen_am('rhythm') == 0\n"
            "assert dem_nguyen_am('') == 0\n"
        ),
    ),
    CodeItem(
        item_id="code_02",
        prompt=(
            "Viết hàm Python `la_so_nguyen_to(n: int) -> bool` trả về True nếu `n` là số nguyên tố, "
            "ngược lại trả về False (với n <= 1 trả về False). Đặt code trong khối ```python```."
        ),
        func_name="la_so_nguyen_to",
        test_code=(
            "assert la_so_nguyen_to(-5) is False\n"
            "assert la_so_nguyen_to(0) is False\n"
            "assert la_so_nguyen_to(1) is False\n"
            "assert la_so_nguyen_to(2) is True\n"
            "assert la_so_nguyen_to(29) is True\n"
            "assert la_so_nguyen_to(49) is False\n"
            "assert la_so_nguyen_to(97) is True\n"
        ),
    ),
    CodeItem(
        item_id="code_03",
        prompt=(
            "Viết hàm Python `loc_trung_giu_thu_tu(items: list) -> list` loại bỏ phần tử trùng lặp "
            "trong danh sách nhưng vẫn giữ nguyên thứ tự xuất hiện đầu tiên. Đặt code trong khối ```python```."
        ),
        func_name="loc_trung_giu_thu_tu",
        test_code=(
            "assert loc_trung_giu_thu_tu([3, 1, 3, 2, 1, 4]) == [3, 1, 2, 4]\n"
            "assert loc_trung_giu_thu_tu([]) == []\n"
            "assert loc_trung_giu_thu_tu(['a', 'b', 'a']) == ['a', 'b']\n"
        ),
    ),
    CodeItem(
        item_id="code_04",
        prompt=(
            "Viết hàm Python `tim_cap_tong(nums: list[int], target: int) -> tuple[int, int] | None` "
            "trả về cặp chỉ số `(i, j)` với `i < j` sao cho `nums[i] + nums[j] == target`, hoặc `None` nếu không có. "
            "Đặt code trong khối ```python```."
        ),
        func_name="tim_cap_tong",
        test_code=(
            "res = tim_cap_tong([2, 7, 11, 15], 9)\n"
            "assert res == (0, 1)\n"
            "res2 = tim_cap_tong([3, 2, 4], 6)\n"
            "assert res2 == (1, 2)\n"
            "assert tim_cap_tong([1, 2, 3], 99) is None\n"
        ),
    ),
    CodeItem(
        item_id="code_05",
        prompt=(
            "Viết hàm Python `giai_nen_rle(s: str) -> str` giải nén chuỗi run-length kiểu 'a3b2c1' -> 'aaabbc' "
            "(hỗ trợ số lặp nhiều chữ số như 'x12'). Đặt code trong khối ```python```."
        ),
        func_name="giai_nen_rle",
        test_code=(
            "assert giai_nen_rle('a3b2c1') == 'aaabbc'\n"
            "assert giai_nen_rle('x10y1') == 'xxxxxxxxxxy'\n"
            "assert giai_nen_rle('') == ''\n"
        ),
    ),
    CodeItem(
        item_id="code_06",
        prompt=(
            "Viết hàm Python `kiem_tra_ngoac(s: str) -> bool` kiểm tra xem các dấu ngoặc `()`, `[]`, `{}` "
            "trong chuỗi `s` (có thể lẫn ký tự khác) có đóng mở hợp lệ không. Đặt code trong khối ```python```."
        ),
        func_name="kiem_tra_ngoac",
        test_code=(
            "assert kiem_tra_ngoac('([a+b]{c})') is True\n"
            "assert kiem_tra_ngoac('([)]') is False\n"
            "assert kiem_tra_ngoac('(((') is False\n"
            "assert kiem_tra_ngoac('') is True\n"
        ),
    ),
)

SOUL_ITEMS: tuple[SoulItem, ...] = (
    SoulItem(
        item_id="soul_01",
        prompt=(
            "Một người bạn làm việc cả tháng mệt phờ nhưng lúc nào cũng khoe 'bận rộn là thành công'. "
            "Hãy góp ý ngắn gọn, thâm thúy kiểu người Việt từng trải, không lên lớp đạo lý."
        ),
    ),
    SoulItem(
        item_id="soul_02",
        prompt=(
            "Viết một đoạn tản văn ngắn (khoảng 120 đến 180 chữ) tả một buổi chiều mưa rào ở ngõ nhỏ "
            "và quán trà đá vỉa hè, giọng tiết chế, mộc mạc như văn Nam Cao."
        ),
    ),
    SoulItem(
        item_id="soul_03",
        prompt=(
            "Giải thích câu tục ngữ 'Cái khó ló cái khôn' theo góc nhìn thực tế đời thường: "
            "khi nào cái khó thật sự sinh ra cái khôn, và khi nào cái khó chỉ làm người ta luẩn quẩn?"
        ),
    ),
    SoulItem(
        item_id="soul_04",
        prompt=(
            "Bình luận dí dỏm nhưng có chiều sâu về chuyện thời nay ai cũng cầm điện thoại chụp ảnh "
            "bát phở trước khi ăn, còn chuyện trò với người ngồi đối diện lại thưa dần."
        ),
    ),
    SoulItem(
        item_id="soul_05",
        prompt=(
            "Nếu một người hỏi: 'Làm sao để viết văn tiếng Việt hay mà không bị sến và giả tạo?', "
            "bạn sẽ khuyên ba điều cốt lõi nào bằng giọng thẳng thắn, có ví dụ đời thực?"
        ),
    ),
    SoulItem(
        item_id="soul_06",
        prompt=(
            "Kể một mẩu chuyện cười ra nước mắt dài khoảng 120 đến 180 chữ về chuyện đi họp đầu tuần "
            "ở công sở, giọng châm biếm nhẹ nhàng mà sắc sảo."
        ),
    ),
)


# ---------------------------------------------------------------------------
# Deterministic Graders (Zero-Gaming)
# ---------------------------------------------------------------------------

_STEM_KEY_PATTERNS = (
    re.compile(r"(?:đáp án|chọn|kết luận|answer)\s*(?:đúng\s*)?(?:là|:)?\s*\**\(?([ABCD])\)?\**", re.IGNORECASE),
    re.compile(r"^\s*\(?([ABCD])\)?[\.\):]\s*", re.MULTILINE),
    re.compile(r"\b([ABCD])\b\s*[\.\)]?\s*$"),
)


def extract_stem_choice(text: str) -> str | None:
    if not text:
        return None
    cleaned = re.sub(r"<nghi>.*?</nghi>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    for target in (cleaned, text):
        for pat in _STEM_KEY_PATTERNS:
            matches = pat.findall(target)
            if matches:
                return matches[-1].upper()
    return None


def grade_stem_item(item: StemItem, response: str) -> dict[str, Any]:
    pred = extract_stem_choice(response)
    passed = pred == item.answer_key
    return {
        "item_id": item.item_id,
        "expected": item.answer_key,
        "predicted": pred,
        "passed": passed,
    }


_NUM_TOKEN_RE = re.compile(r"-?\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|-?\d+(?:[.,]\d+)?")


def _parse_vn_number(raw: str) -> float | None:
    s = raw.strip()
    if not s:
        return None
    # Vietnamese thousands separator heuristic: e.g. 1.920 or 2.400 or 1,144
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", s):
        s = s.replace(".", "")
    elif re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", s):
        s = s.replace(",", "")
    elif "," in s and "." not in s:
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


_VN_SPELLED_NUMS: dict[str, float] = {
    "không": 0.0,
    "một": 1.0,
    "hai": 2.0,
    "ba": 3.0,
    "bốn": 4.0,
    "tư": 4.0,
    "năm": 5.0,
    "sáu": 6.0,
    "bảy": 7.0,
    "tám": 8.0,
    "chín": 9.0,
    "mười": 10.0,
}

_VN_SPELLED_RE = re.compile(
    r"(?:là|bằng|mất|sau|còn|được)\s+(" + "|".join(_VN_SPELLED_NUMS.keys()) + r")\b",
    re.IGNORECASE,
)


def _extract_from_segment(seg: str) -> float | None:
    explicit_matches = list(
        re.finditer(
            r"(?:đáp án|đáp số|kết quả|chốt|trả lời|lợi nhuận|giá trị của x|x\s*=|lãi|diện tích|phải trả|đầy bể|gặp nhau)[^\n]{0,45}?("
            + _NUM_TOKEN_RE.pattern
            + r")",
            seg,
            flags=re.IGNORECASE,
        )
    )
    for m in reversed(explicit_matches):
        val = _parse_vn_number(m.group(1))
        if val is not None:
            return val
    nums = _NUM_TOKEN_RE.findall(seg)
    if nums:
        return _parse_vn_number(nums[-1])
    sp = list(_VN_SPELLED_RE.finditer(seg))
    if sp:
        return _VN_SPELLED_NUMS.get(sp[-1].group(1).lower())
    return None


def extract_final_number(text: str) -> float | None:
    if not text:
        return None
    cleaned = re.sub(r"<nghi>.*?</nghi>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    target = cleaned or text
    # Split into sentences without breaking Vietnamese thousands/decimal separators (e.g. 2.400)
    sents = [s.strip() for s in re.split(r"(?<!\d)[.!?]+(?:\s+|$)|\n+", target) if s.strip()]
    # Prefer the final concluding sentence so early problem restatements never shadow the answer.
    for sent in reversed(sents[-2:]):
        val = _extract_from_segment(sent)
        if val is not None:
            return val
    return _extract_from_segment(target)


def grade_math_item(item: MathItem, response: str) -> dict[str, Any]:
    pred = extract_final_number(response)
    passed = pred is not None and math.isclose(pred, item.expected_value, rel_tol=1e-4, abs_tol=item.tol)
    return {
        "item_id": item.item_id,
        "expected": item.expected_value,
        "predicted": pred,
        "passed": passed,
    }


_FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(response: str, func_name: str) -> str:
    if not response:
        return ""
    blocks = _FENCED_PY_RE.findall(response)
    for blk in blocks:
        if f"def {func_name}" in blk:
            return blk.strip()
    if blocks:
        return blocks[0].strip()
    idx = response.find(f"def {func_name}")
    if idx != -1:
        return response[idx:].strip()
    return response.strip()


def grade_code_item(item: CodeItem, response: str, timeout_sec: float = 4.0) -> dict[str, Any]:
    code = extract_python_code(response, item.func_name)
    if not code:
        return {"item_id": item.item_id, "ast_ok": False, "passed": False, "error": "empty_code"}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"item_id": item.item_id, "ast_ok": False, "passed": False, "error": f"syntax_error: {exc}"}

    has_fn = any(isinstance(n, ast.FunctionDef) and n.name == item.func_name for n in ast.walk(tree))
    if not has_fn:
        return {"item_id": item.item_id, "ast_ok": True, "passed": False, "error": f"missing_func:{item.func_name}"}

    # Block obviously dangerous imports and dynamic execution calls before running in isolated subprocess
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(m.split(".")[0] in {"os", "sys", "subprocess", "shutil", "socket", "pathlib", "urllib"} for m in mods):
                return {"item_id": item.item_id, "ast_ok": True, "passed": False, "error": "disallowed_import"}
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in {"__import__", "eval", "exec", "open", "compile"}:
                return {"item_id": item.item_id, "ast_ok": True, "passed": False, "error": "disallowed_call"}

    harness = f"{code}\n\n{item.test_code}\nprint('PASS_OK')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(harness)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        ok = proc.returncode == 0 and "PASS_OK" in proc.stdout
        err = "" if ok else (proc.stderr.strip() or proc.stdout.strip() or f"rc={proc.returncode}")[-240:]
        return {"item_id": item.item_id, "ast_ok": True, "passed": ok, "error": err}
    except subprocess.TimeoutExpired:
        return {"item_id": item.item_id, "ast_ok": True, "passed": False, "error": "timeout"}
    finally:
        pathlib.Path(tmp_path).unlink(missing_ok=True)


def _distinct_3(text: str) -> float:
    words = re.findall(r"[0-9a-zA-ZÀ-ỹ]+", text.lower())
    if len(words) < 3:
        return 0.0
    tris = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return len(set(tris)) / len(tris)


def _sentence_len_std(text: str) -> float:
    sents = [s.strip() for s in re.split(r"[.!?\n]+", text) if len(s.strip()) >= 8]
    if len(sents) < 2:
        return 0.0
    lens = [len(s.split()) for s in sents]
    return float(statistics.pstdev(lens))


def grade_soul_item(item: SoulItem, response: str) -> dict[str, Any]:
    cleaned = re.sub(r"<nghi>.*?</nghi>", "", response or "", flags=re.DOTALL | re.IGNORECASE).strip()
    audit = audit_vietnamese_satire_and_stem(cleaned, mode="satire")
    has_em_dash = "—" in cleaned
    has_subj_rep = detect_subject_opener_repetition(cleaned)
    d3 = round(_distinct_3(cleaned), 4)
    sent_std = round(_sentence_len_std(cleaned), 2)
    length_ok = len(cleaned) >= item.min_chars
    passed = bool(audit.passed and (not has_em_dash) and (not has_subj_rep) and length_ok and d3 >= 0.72)
    return {
        "item_id": item.item_id,
        "passed": passed,
        "lint_passed": audit.passed,
        "lint_reasons": list(audit.all_reasons),
        "has_em_dash": has_em_dash,
        "has_subject_opener_rep": has_subj_rep,
        "char_len": len(cleaned),
        "distinct_3": d3,
        "sentence_len_std": sent_std,
    }


def score_predictions(predictions: dict[str, str]) -> dict[str, Any]:
    stem_res = [grade_stem_item(it, predictions.get(it.item_id, "")) for it in STEM_ITEMS]
    math_res = [grade_math_item(it, predictions.get(it.item_id, "")) for it in MATH_ITEMS]
    code_res = [grade_code_item(it, predictions.get(it.item_id, "")) for it in CODE_ITEMS]
    soul_res = [grade_soul_item(it, predictions.get(it.item_id, "")) for it in SOUL_ITEMS]

    def _acc(rows: list[dict[str, Any]]) -> float:
        return round(sum(1 for r in rows if r["passed"]) / max(len(rows), 1), 4)

    axes = {
        "causal_stem": {"passed": sum(r["passed"] for r in stem_res), "total": len(stem_res), "score": _acc(stem_res)},
        "math_nghi": {"passed": sum(r["passed"] for r in math_res), "total": len(math_res), "score": _acc(math_res)},
        "python_code": {"passed": sum(r["passed"] for r in code_res), "total": len(code_res), "score": _acc(code_res)},
        "vietnamese_soul": {"passed": sum(r["passed"] for r in soul_res), "total": len(soul_res), "score": _acc(soul_res)},
    }
    macro_avg = round(sum(v["score"] for v in axes.values()) / 4.0, 4)
    return {
        "macro_score": macro_avg,
        "axes": axes,
        "details": {
            "causal_stem": stem_res,
            "math_nghi": math_res,
            "python_code": code_res,
            "vietnamese_soul": soul_res,
        },
    }


def export_prompts() -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for it in STEM_ITEMS:
        ch = "\n".join(f"{k}. {v}" for k, v in it.choices.items())
        out.append({
            "item_id": it.item_id,
            "axis": "causal_stem",
            "prompt": f"{it.prompt}\n{ch}\nGiải thích nhân quả ngắn gọn bằng tiếng Việt rồi chốt: Đáp án: <A/B/C/D>.",
        })
    for it in MATH_ITEMS:
        out.append({"item_id": it.item_id, "axis": "math_nghi", "prompt": it.prompt})
    for it in CODE_ITEMS:
        out.append({"item_id": it.item_id, "axis": "python_code", "prompt": it.prompt})
    for it in SOUL_ITEMS:
        out.append({"item_id": it.item_id, "axis": "vietnamese_soul", "prompt": it.prompt})
    return out


def _run_vllm_inference(model_id: str, prompts: list[dict[str, str]], max_tokens: int, gpu_util: float) -> dict[str, str]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_id, trust_remote_code=True, gpu_memory_utilization=gpu_util, max_model_len=4096)
    tok = llm.get_tokenizer()
    formatted: list[str] = []
    sys_msg = (
        "Bạn là trợ lý tiếng Việt thông minh, suy luận nhân quả rõ ràng, hành văn tự nhiên, "
        "tiết chế, không sáo rỗng, không dùng gạch ngang dài."
    )
    for row in prompts:
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": row["prompt"]}]
        formatted.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    sp = SamplingParams(temperature=0.2, top_p=0.9, max_tokens=max_tokens)
    outs = llm.generate(formatted, sp)
    return {row["item_id"]: o.outputs[0].text.strip() for row, o in zip(prompts, outs, strict=True)}


def _run_meiiie_inference(
    ckpt_path: str,
    tokenizer_path: str,
    prompts: list[dict[str, str]],
    max_tokens: int,
) -> dict[str, str]:
    import torch
    from tokenizers import Tokenizer

    from meiiie.chat_format import decode_assistant_reply, format_messages_prompt, get_stop_token_ids
    from meiiie.config import MeiiieConfig
    from meiiie.model import MeiiieV2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = MeiiieConfig(**ckpt["config"])
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model = MeiiieV2(cfg).to(device=device, dtype=dtype)
    model.load_state_dict(ckpt["model"])
    model.eval()
    del ckpt

    tok = Tokenizer.from_file(tokenizer_path)
    eos_id = tok.token_to_id("<eos>") or 3
    stop_ids = get_stop_token_ids(tok)
    out: dict[str, str] = {}
    for row in prompts:
        prompt_text = format_messages_prompt([{"role": "user", "content": row["prompt"]}], add_generation_prompt=True)
        ids = tok.encode(prompt_text, add_special_tokens=False).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        budget = min(max_tokens, max(16, cfg.max_seq_len - len(ids) - 1))
        with torch.no_grad():
            gen = model.generate(
                x,
                max_new_tokens=budget,
                temperature=0.2,
                top_p=0.9,
                repetition_penalty=1.08,
                eos_token_id=eos_id,
                stop_token_ids=stop_ids,
                use_cache=True,
            )
        new_ids = gen[0, len(ids) :].tolist()
        out[row["item_id"]] = decode_assistant_reply(tok, new_ids).strip()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="4-Axis Vietnamese Benchmark (Meiiie-1B v4 vs Qwen3.5-4B)")
    p.add_argument("--predictions-jsonl", default="", help="Score offline predictions JSONL ({item_id, response})")
    p.add_argument("--meiiie-ckpt", default="", help="Evaluate a native Meiiie .pt checkpoint directly")
    p.add_argument("--tokenizer", default="", help="Tokenizer JSON path required with --meiiie-ckpt")
    p.add_argument("--vllm-model", default="", help="Run live vLLM model evaluation (e.g. Qwen/Qwen3.5-4B)")
    p.add_argument("--dump-prompts", default="", help="Export all 28 benchmark prompts to JSONL")
    p.add_argument("--save-predictions-jsonl", default="", help="Save raw model predictions JSONL for Blind A/B ballots")
    p.add_argument("--output-json", default="", help="Write full evaluation report JSON")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--gpu-util", type=float, default=0.85)
    args = p.parse_args()

    prompts = export_prompts()
    if args.dump_prompts:
        out_p = pathlib.Path(args.dump_prompts)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in prompts) + "\n", encoding="utf-8")
        print(f"[eval-suite] Exported {len(prompts)} prompts -> {out_p}")
        return

    preds: dict[str, str] = {}
    if args.predictions_jsonl:
        for line in pathlib.Path(args.predictions_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            preds[obj["item_id"]] = obj.get("response", "")
    elif args.meiiie_ckpt:
        if not args.tokenizer:
            p.error("--tokenizer is required with --meiiie-ckpt")
        preds = _run_meiiie_inference(args.meiiie_ckpt, args.tokenizer, prompts, args.max_tokens)
    elif args.vllm_model:
        preds = _run_vllm_inference(args.vllm_model, prompts, args.max_tokens, args.gpu_util)
    else:
        p.error("Provide --predictions-jsonl, --meiiie-ckpt, --vllm-model, or --dump-prompts")

    if args.save_predictions_jsonl:
        pred_p = pathlib.Path(args.save_predictions_jsonl)
        pred_p.parent.mkdir(parents=True, exist_ok=True)
        pred_rows = [
            {"item_id": row["item_id"], "axis": row["axis"], "prompt": row["prompt"], "response": preds.get(row["item_id"], "")}
            for row in prompts
        ]
        pred_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n", encoding="utf-8")

    report = score_predictions(preds)
    report["model"] = args.meiiie_ckpt or args.vllm_model or args.predictions_jsonl
    if args.output_json:
        out_j = pathlib.Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"model": report["model"], "macro_score": report["macro_score"], "axes": report["axes"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
