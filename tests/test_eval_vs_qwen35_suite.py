"""Unit tests for the 4-Axis Vietnamese Meiiie vs Qwen3.5-4B Evaluation Suite."""

from __future__ import annotations

from meiiie.eval_meiiie_vs_qwen35_suite import (
    CODE_ITEMS,
    MATH_ITEMS,
    SOUL_ITEMS,
    STEM_ITEMS,
    export_prompts,
    grade_code_item,
    grade_math_item,
    grade_soul_item,
    grade_stem_item,
    score_predictions,
)


def test_suite_has_28_unique_items():
    prompts = export_prompts()
    assert len(prompts) == 28
    ids = [p["item_id"] for p in prompts]
    assert len(ids) == len(set(ids))
    assert len(STEM_ITEMS) == 8
    assert len(MATH_ITEMS) == 8
    assert len(CODE_ITEMS) == 6
    assert len(SOUL_ITEMS) == 6


def test_stem_grader_extracts_answer_past_nghi():
    item = STEM_ITEMS[0]
    resp = "<nghi>Ở núi cao áp suất khí quyển thấp hơn nên chọn B.</nghi>\nÁp suất giảm nên nước sôi sớm. Đáp án: B."
    res = grade_stem_item(item, resp)
    assert res["passed"] is True
    assert res["predicted"] == "B"

    wrong = grade_stem_item(item, "Theo tôi đáp án đúng là A.")
    assert wrong["passed"] is False


def test_math_grader_handles_vietnamese_thousands_and_decimals():
    item = MATH_ITEMS[0]  # expected 2400
    assert grade_math_item(item, "Doanh thu 4.320 trừ 1.920 còn lãi 2.400 nghìn đồng.")["passed"] is True
    assert grade_math_item(item, "Đáp số: 2400")["passed"] is True
    assert grade_math_item(item, "Đáp số: 2500")["passed"] is False
    # Problem restatement with "Tổng ..." at the start must NOT shadow the concluding sentence
    prose_01 = (
        "Tổng doanh thu từ việc bán phở bò là 2.880 nghìn đồng và từ phở gà là 1.440 nghìn đồng. "
        "Sau khi trừ chi phí 1.920 nghìn đồng, lợi nhuận của buổi sáng đó là 2.400 nghìn đồng."
    )
    assert grade_math_item(item, prose_01)["passed"] is True
    prose_02 = (
        "Tổng quãng đường hai xe cần đi là 210 km. "
        "Sau 140 phút hai xe sẽ gặp nhau."
    )
    assert grade_math_item(MATH_ITEMS[1], prose_02)["passed"] is True
    prose_05 = "Hợp nhất -15 và 17 cho kết quả là 2. Giải tiếp ta tìm được.\n\nGiá trị của x là 17."
    assert grade_math_item(MATH_ITEMS[4], prose_05)["passed"] is True
    prose_06 = "Vòi hai đầy bể trong 3 giờ. Suy luận cho thấy thời gian cần thiết chính là hai giờ."
    assert grade_math_item(MATH_ITEMS[5], prose_06)["passed"] is True


def test_code_grader_executes_and_blocks_bad_imports():
    item = CODE_ITEMS[0]  # dem_nguyen_am
    good = "```python\ndef dem_nguyen_am(s: str) -> int:\n    return sum(1 for c in s.lower() if c in 'aeiou')\n```"
    assert grade_code_item(item, good)["passed"] is True

    bad_logic = "```python\ndef dem_nguyen_am(s: str) -> int:\n    return 0\n```"
    assert grade_code_item(item, bad_logic)["passed"] is False

    unsafe = "```python\nimport os\ndef dem_nguyen_am(s: str) -> int:\n    return 0\n```"
    res = grade_code_item(item, unsafe)
    assert res["passed"] is False
    assert res["error"] == "disallowed_import"


def test_soul_grader_rejects_em_dash_and_slop_and_accepts_authentic_prose():
    item = SOUL_ITEMS[1]
    clean_prose = (
        "Mưa rào đổ ập xuống con ngõ hẹp khi nắng chiều vừa kịp tắt sau mái ngói cũ. "
        "Bà hàng nước kéo vội tấm bạt xanh, vài người đi làm về tạt vào ngồi xổm bên chiếc bàn gỗ thấp, "
        "tay cầm cốc trà đá còn đọng hơi lạnh mà nghe tiếng nước chảy róc rách qua máng tôn. "
        "Chẳng ai nói gì to tát, chỉ hỏi nhau mấy câu chuyện cơm áo rồi im lặng nhìn bong bóng mưa vỡ ngoài thềm."
    )
    ok = grade_soul_item(item, clean_prose)
    assert ok["passed"] is True
    assert ok["has_em_dash"] is False

    slop_prose = "Tóm lại, trong bối cảnh hiện đại — một bức tranh tuyệt vời đáng suy ngẫm về cuộc sống."
    bad = grade_soul_item(item, slop_prose)
    assert bad["passed"] is False
    assert bad["has_em_dash"] is True


def test_score_predictions_computes_macro_average():
    report = score_predictions({})
    assert report["macro_score"] == 0.0
    assert set(report["axes"].keys()) == {"causal_stem", "math_nghi", "python_code", "vietnamese_soul"}
