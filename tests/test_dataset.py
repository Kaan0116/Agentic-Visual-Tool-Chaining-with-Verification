import pytest

from common.config import REPO_ROOT
from common.dataset import format_question, load_items, parse_toolchain

TSV = "index\tid\tcategory\timage\tquestion\tanswer\tA\tB\tC\tD\n" \
      "1\tocr_1\tocr\timages/ocr/ocr_1.jpg\tRead it.\tABC\t\t\t\t\n" \
      "2\tchart_1\tchart\timages/chart/chart_1.jpg\tProportion?\tC\t9.1\t14.9\t12.8\t10.5\n" \
      "3\tmath_1\tmath\timages/math/math_1.jpg\tx?\t1\t\t\t\t\n"


def test_load_items_from_tsv(tmp_path):
    p = tmp_path / "b.tsv"
    p.write_text(TSV, encoding="utf-8")
    items = load_items(p, gt_toolchain_path=None)
    assert [i.id for i in items] == ["ocr_1", "chart_1"]
    ocr, chart = items
    assert ocr.category == "ocr" and "options" not in ocr.meta
    assert chart.meta["options"] == {"A": "9.1", "B": "14.9", "C": "12.8", "D": "10.5"} and chart.answer == "C"
    assert chart.image_path.endswith("chart_1.jpg")
    assert "C. 12.8" in format_question(chart) and "option letter" in format_question(chart)
    assert format_question(ocr) == "Read it."


def test_parse_toolchain_smart_quotes():
    assert parse_toolchain('["Crop", “Zoom in”, ""Rotate""]') == ["Crop", "Zoom in", "Rotate"]


@pytest.mark.skipif(not (REPO_ROOT / "data" / "VTC-Bench.tsv").exists(), reason="veri yok")
def test_real_dataset_counts():
    items = load_items()
    by = {}
    for it in items:
        by[it.category] = by.get(it.category, 0) + 1
    assert by == {"ocr": 50, "counting": 85, "chart": 100}
    assert all("gt_toolchain" in it.meta for it in items)
