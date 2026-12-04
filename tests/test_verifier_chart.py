"""Chart verifier ve olgu çıkarımı testleri: sentetik grafikler, sahte (mock) LLM. API çağrısı yok."""
import json

import cv2
import numpy as np
import pytest

from common.types import Item
from tests.mocks import mock_llm
from tools.ocr import available_engines
from verifiers.chart import ChartVerifier, best_unit_scale, literals_grounded
from verifiers.chart_extract import color_name, extract, find_axes, numeric_value
from verifiers.registry import get_verifier

needs_ocr = pytest.mark.skipif(not available_engines(), reason="OCR motoru kurulu değil")
FONT = cv2.FONT_HERSHEY_SIMPLEX


def bar_chart(values=(10, 25, 40), cats=("ALPHA", "BRAVO", "DELTA"), colors=((200, 120, 40),) * 3):
    """Beyaz zemin, solda 0-50 ekseni (y: 450 -> 50), dikey çubuklar."""
    img = np.full((520, 760, 3), 255, np.uint8)
    y0, y1, vmax = 450, 50, 50

    def ypix(v):
        return int(round(y0 - (y0 - y1) * v / vmax))

    cv2.line(img, (110, y1), (110, y0), (0, 0, 0), 2)
    for v in range(0, vmax + 1, 10):
        cv2.putText(img, str(v), (40 if v < 10 else 28, ypix(v) + 8), FONT, 0.8, (60, 60, 60), 2, cv2.LINE_AA)
    for i, (v, c, col) in enumerate(zip(values, cats, colors)):
        x = 170 + i * 190
        cv2.rectangle(img, (x, ypix(v)), (x + 90, y0), col, -1)
        cv2.putText(img, c, (x - 5, 490), FONT, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    return img


def pie_chart(shares=(0.6, 0.4), colors=((220, 80, 40), (40, 40, 220))):
    img = np.full((500, 500, 3), 255, np.uint8)
    start = 0.0
    for s, col in zip(shares, colors):
        cv2.ellipse(img, (250, 250), (180, 180), 0, start, start + 360 * s, col, -1)
        start += 360 * s
    return img


def item(question, options=None):
    return Item(id="chart_t", image_path="x.jpg", question=question, answer="", category="chart",
                meta={"options": options} if options else {})


# ---------- saf fonksiyonlar

def test_numeric_value():
    assert numeric_value("2,000") == 2000 and numeric_value("-200") == -200 and numeric_value("45%") == 45
    assert numeric_value("$1.5") == 1.5 and numeric_value("(30)") == -30
    assert numeric_value("Jan") is None and numeric_value("2013 Q1") is None


def test_find_axes_vertical():
    nums = [{"text": str(v), "value": v, "bbox": [40, y - 10, 70, y + 10]} for v, y in ((0, 450), (25, 250), (50, 50))]
    axes = find_axes(nums, 800, 500)
    assert len(axes) == 1 and axes[0].orient == "y"
    assert axes[0].value(350) == pytest.approx(12.5)


def test_color_name():
    assert color_name((40, 40, 220)) == "red" and color_name((220, 80, 40)) == "blue"
    assert color_name((60, 180, 60)) == "green" and color_name((128, 128, 128)) == "gray"


def test_literals_grounded():
    facts = "bar 1: base 0, end 24.97; bar 2: end 39.88"
    assert literals_grounded("24.97 / 39.88 * 100", facts, 2)[0]
    assert literals_grounded("25 + 40", facts, 2)[0]  # 25 ~ 24.97 ve 40 ~ 39.88: %1 yuvarlama payı içinde
    assert not literals_grounded("26 + 40", facts, 2)[0]  # 26, 24.97'den %4 uzak
    ok, bad = literals_grounded("24.97 + 777", facts, 2)
    assert not ok and bad == [777]
    assert literals_grounded("7", facts, 10)[0]  # sayım


def test_best_unit_scale():
    assert best_unit_scale(0.128, {"A": 9.1, "B": 12.8}) == 100
    assert best_unit_scale(12.8, {"A": 9.1, "B": 12.8}) == 1


def test_registry_finds_chart_verifier():
    assert isinstance(get_verifier("chart"), ChartVerifier)


# ---------- olgu çıkarımı (OCR'lı)

@needs_ocr
def test_extract_bar_chart_values():
    f = extract(bar_chart())
    assert len(f.axes) == 1 and f.axes[0].orient == "y"
    bars = [m for m in f.marks if m.kind == "bar" and m.hi is not None]
    assert len(bars) == 3
    for m, v in zip(sorted(bars, key=lambda m: m.cx), (10, 25, 40)):
        assert m.hi == pytest.approx(v, abs=1.5) and m.lo == pytest.approx(0, abs=1.5)
    assert [m.category for m in sorted(bars, key=lambda m: m.cx)] == ["ALPHA", "BRAVO", "DELTA"]
    assert "Axis 1" in f.to_text() and f.supported


def test_extract_pie_shares():
    f = extract(pie_chart())
    assert len(f.pies) == 1
    shares = sorted((s.share for s in f.pies[0].sectors), reverse=True)
    assert shares[0] == pytest.approx(0.6, abs=0.03) and shares[1] == pytest.approx(0.4, abs=0.03)
    assert {s.color for s in f.pies[0].sectors} == {"blue", "red"}


def test_extract_blank_is_unsupported():
    assert not extract(np.full((300, 400, 3), 255, np.uint8)).supported


# ---------- karar mantığı (mock LLM)

def _verifier(tmp_path, response: dict):
    llm, resp = mock_llm([json.dumps(response)], tmp_path)
    return ChartVerifier(llm=llm), resp


def _bravo_value():
    f = extract(bar_chart())
    m = sorted([m for m in f.marks if m.kind == "bar" and m.hi is not None], key=lambda m: m.cx)[1]
    from verifiers.chart_extract import _fmt
    return _fmt(m.hi)


OPTS = {"A": "20", "B": "25", "C": "30", "D": "35"}


@needs_ocr
def test_accepts_matching_option(tmp_path):
    v, resp = _verifier(tmp_path, {"kind": "number", "expression": _bravo_value()})
    r = v.verify(item("What is the value of BRAVO?", OPTS), bar_chart(), "B", [])
    assert r.ok, r.reason
    system, prompt, n_images = resp.prompts[0]
    assert n_images == 0 and "BRAVO" in prompt  # LLM görseli görmez, olguları görür
    assert "your option" not in prompt


@needs_ocr
def test_rejects_other_option_with_suggestion(tmp_path):
    v, _ = _verifier(tmp_path, {"kind": "number", "expression": _bravo_value()})
    r = v.verify(item("What is the value of BRAVO?", OPTS), bar_chart(), "C", [])
    assert not r.ok and not r.evidence.get("unverifiable") and r.suggested_answer == "B"


@needs_ocr
def test_close_options_are_unverifiable(tmp_path):
    v, _ = _verifier(tmp_path, {"kind": "number", "expression": _bravo_value()})
    close = {"A": "24.5", "B": "25", "C": "25.5", "D": "35"}
    r = v.verify(item("What is the value of BRAVO?", close), bar_chart(), "B", [])
    assert not r.ok and r.evidence.get("unverifiable") and "too close" in r.reason


@needs_ocr
def test_hallucinated_numbers_are_refused(tmp_path):
    v, _ = _verifier(tmp_path, {"kind": "number", "expression": "123456"})
    r = v.verify(item("How many plants in Russia?", OPTS), bar_chart(), "B", [])
    assert not r.ok and r.evidence.get("unverifiable") and "not in the extracted facts" in r.reason


@needs_ocr
def test_insufficient_is_unverifiable(tmp_path):
    v, _ = _verifier(tmp_path, {"kind": "insufficient", "explanation": "no such series"})
    r = v.verify(item("What was the growth of series X?", OPTS), bar_chart(), "B", [])
    assert not r.ok and r.evidence.get("unverifiable")


@needs_ocr
def test_label_answer(tmp_path):
    v, _ = _verifier(tmp_path, {"kind": "label", "label": "DELTA"})
    opts = {"A": "ALPHA", "B": "BRAVO", "C": "DELTA"}
    assert v.verify(item("Which category is highest?", opts), bar_chart(), "C", []).ok
    r = v.verify(item("Which category is highest?", opts), bar_chart(), "A", [])
    assert not r.ok and r.suggested_answer == "C"


def test_pie_ratio_with_percent_units(tmp_path):
    f = extract(pie_chart())
    s = sorted(f.pies[0].sectors, key=lambda s: -s.share)
    expr = f"{100 * s[0].share:.1f} / {100 * s[1].share:.1f}"
    v, _ = _verifier(tmp_path, {"kind": "number", "expression": expr})
    opts = {"A": "1.5", "B": "1.2", "C": "2.0", "D": "0.8"}
    r = v.verify(item("What is the ratio of the blue sector to the red sector?", opts), pie_chart(), "A", [])
    assert r.ok, r.reason


def test_unsupported_chart_skips_llm(tmp_path):
    v, resp = _verifier(tmp_path, {"kind": "number", "expression": "1"})
    r = v.verify(item("q", OPTS), np.full((300, 400, 3), 255, np.uint8), "A", [])
    assert r.evidence.get("unverifiable") and resp.prompts == []  # maliyet yok


@needs_ocr
def test_several_options_in_band_reject_without_single_suggestion(tmp_path):
    v, _ = _verifier(tmp_path, {"kind": "number", "expression": _bravo_value()})
    opts = {"A": "24.2", "B": "25.6", "C": "30", "D": "35"}  # A ve B ikisi de %5 içinde
    r = v.verify(item("What is the value of BRAVO?", opts), bar_chart(), "C", [])
    assert not r.ok and not r.evidence.get("unverifiable")
    assert r.suggested_answer is None and "A (24.2)" in r.reason and "B (25.6)" in r.reason
