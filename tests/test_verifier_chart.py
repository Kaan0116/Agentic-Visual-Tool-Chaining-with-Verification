"""Chart verifier ve olgu çıkarımı testleri: sentetik grafikler, sahte (mock) LLM. API çağrısı yok."""
import json

import cv2
import numpy as np
import pytest

from common.types import Item
from tests.mocks import mock_llm
from tools.ocr import available_engines
from verifiers.chart import (ChartVerifier, best_unit_scale, choose_unit_scale, literal_errors,
                             literals_grounded)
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
    facts = [(0.0, 0.5), (24.97, 0.5), (39.88, 0.5)]  # ChartFacts.number_sources biçimi: (değer, hata)
    assert literals_grounded("24.97 / 39.88 * 100", facts, 2)[0]
    assert literals_grounded("25 + 40", facts, 2)[0]  # 25 ~ 24.97 ve 40 ~ 39.88: %1 yuvarlama payı içinde
    assert not literals_grounded("26 + 40", facts, 2)[0]  # 26, 24.97'den %4 uzak
    ok, bad = literals_grounded("24.97 + 777", facts, 2)
    assert not ok and bad == [777]
    assert literals_grounded("7", facts, 10)[0]  # sayım


def test_grounding_ignores_pixel_coordinates():
    """Olgu metnindeki koordinatlar (x=412) ve görsel boyutu kaynak değil: uydurma sayı onlara yaslanamaz."""
    f = extract(pie_chart())
    srcs = f.number_sources()
    W, H = f.size
    assert all(abs(v - W) > 1e-9 for v, _ in srcs)  # görsel genişliği bir değer değil
    ok, bad = literals_grounded(f"{W} + 1000003", srcs, 2)
    assert not ok and 1000003 in bad


def test_literal_errors_pick_the_largest_matching_error():
    srcs = [(25.0, 0.0), (25.0, 0.8), (48.0, 0.8)]  # 25 hem tick hem eksenden okunan çubuk değeri
    assert literal_errors("48 - 25", srcs) == [0.8, 0.8]
    assert literal_errors("1406", srcs) == [0.0]


def test_best_unit_scale():
    assert best_unit_scale(0.128, {"A": 9.1, "B": 12.8}) == 100
    assert best_unit_scale(12.8, {"A": 9.1, "B": 12.8}) == 1


def test_choose_unit_scale_refuses_ambiguous_units():
    band = lambda x, sc: 0.05 * abs(x)  # noqa: E731
    assert choose_unit_scale(0.128, {"A": 9.1, "B": 12.8}, band) == 100
    assert choose_unit_scale(12.8, {"A": 12.8, "B": 1280}, band) == 1       # ölçek 1 uyuyorsa o
    assert choose_unit_scale(7.2, {"A": 720, "B": 0.072, "C": 3}, band) is None  # hem %100 hem /100: belirsiz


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
    # etiket cevapları asla reddedilmez: ilk iki çubuk okuma hatası kadar yakın olabilir
    assert not r.ok and r.evidence.get("unverifiable") and r.suggested_answer is None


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


# ---------- kapsam iyileştirmeleri: tarih eksenleri, bozuk tick, çizgi takibi, sayım

def test_date_ordinal():
    from verifiers.chart_extract import date_ordinal
    a, b = date_ordinal("2017.10"), date_ordinal("2017.9")
    assert a[1] == "month" and a[0] - b[0] == 1  # "2017.10" sayı olarak 2017.1 değil, Ekim
    assert date_ordinal("2018-01")[0] - date_ordinal("2017.12")[0] == 1
    assert date_ordinal("2017年5月")[1] == "month"
    assert date_ordinal("3/15")[1] == "day" and date_ordinal("May")[1] == "month"
    assert date_ordinal("2015") is None and date_ordinal("Total") is None  # düz yıl sayısal kalır


def test_tokens_split_glued_and_noisy_ticks():
    from verifiers.chart_extract import _tokens, split_tick_lines
    assert [t[0] for t in _tokens("2018.32018.42018.5")] == ["2018.3", "2018.4", "2018.5"]
    assert [t[0] for t in _tokens("~2017.6 2017.7")] == ["2017.6", "2017.7"]
    assert _tokens("Total 12") is None
    parts = split_tick_lines([{"text": "0 50 100", "conf": 0.9, "bbox": [0, 0, 80, 10]}])
    assert [p["text"] for p in parts] == ["0", "50", "100"] and parts[0]["bbox"][2] < parts[2]["bbox"][0]


def test_find_axes_drops_one_misread_label():
    """OCR "1,500"ü "1540" okursa eksen tümden kaybolmamalı (chart_61)."""
    vals = [(0, 400), (500, 300), (1000, 200), (1540, 100), (2000, 0)]
    nums = [{"text": str(v), "value": v, "bbox": [40, y - 8, 70, y + 8]} for v, y in vals]
    axes = find_axes(nums, 800, 500)
    assert len(axes) == 1 and axes[0].dropped == ["1540"] and axes[0].value(100) == pytest.approx(1500)


def gantt_chart():
    """Yatay tarih ekseni (2020.1 ... 2020.7), üç görev çubuğu: 1->3 ay, 2->6, 4->5."""
    img = np.full((420, 900, 3), 255, np.uint8)
    x0, step = 150, 110

    def xpix(m):  # m: 2020.1'den bu yana ay
        return x0 + step * m

    for m in range(7):
        cv2.putText(img, f"2020.{m + 1}", (int(xpix(m)) - 32, 390), FONT, 0.6, (40, 40, 40), 2, cv2.LINE_AA)
    for i, (a, b, name) in enumerate([(0, 2, "PLAN"), (1, 5, "BUILD"), (3, 4, "TEST")]):
        y = 80 + i * 90
        cv2.rectangle(img, (int(xpix(a)), y), (int(xpix(b)), y + 40), (90, 200, 90), -1)
        cv2.putText(img, name, (20, y + 30), FONT, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    return img


@needs_ocr
def test_gantt_durations_from_date_axis():
    f = extract(gantt_chart())
    assert any(a.unit == "month" for a in f.axes)
    bars = {m.category: m for m in f.marks if m.kind == "bar" and m.hi is not None}
    assert set(bars) >= {"PLAN", "BUILD", "TEST"}
    assert abs(bars["BUILD"].hi - bars["BUILD"].lo) == pytest.approx(4, abs=0.25)
    assert abs(bars["TEST"].hi - bars["TEST"].lo) == pytest.approx(1, abs=0.25)
    assert "duration" in f.to_text()


def line_chart():
    """İşaretçisiz çizgi: kategoriler A..E, değerler 10, 30, 20, 40, 35 (eksen 0-50)."""
    img = np.full((480, 760, 3), 255, np.uint8)
    y0, y1 = 400, 100

    def ypix(v):
        return int(round(y0 - (y0 - y1) * v / 50))

    for v in range(0, 51, 10):
        cv2.putText(img, str(v), (40 if v < 10 else 28, ypix(v) + 8), FONT, 0.7, (60, 60, 60), 2, cv2.LINE_AA)
    xs = [160 + 120 * i for i in range(5)]
    vals = [10, 30, 20, 40, 35]
    for i in range(4):
        cv2.line(img, (xs[i], ypix(vals[i])), (xs[i + 1], ypix(vals[i + 1])), (200, 60, 30), 3, cv2.LINE_AA)
    for x, c in zip(xs, "ABCDE"):
        cv2.putText(img, f"Q{c}", (x - 14, 440), FONT, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    return img, dict(zip([f"Q{c}" for c in "ABCDE"], vals))


@needs_ocr
def test_line_without_markers_is_traced():
    img, truth = line_chart()
    f = extract(img)
    traced = {m.category: m.hi for m in f.marks if m.kind == "line"}
    assert len(traced) >= 4
    for cat, v in traced.items():
        assert v == pytest.approx(truth[cat], abs=1.5), cat
    assert "Line values" in f.to_text()


def test_count_mode_confirms_but_never_rejects(tmp_path):
    img = np.full((300, 400, 3), 255, np.uint8)
    for x in (60, 140, 220, 300):
        cv2.circle(img, (x, 150), 9, (40, 40, 220), -1)  # 4 kırmızı nokta
    opts = {"A": "3", "B": "4", "C": "5", "D": "6"}
    v, _ = _verifier(tmp_path, {"kind": "number", "expression": "4"})
    assert v.verify(item("How many red points are there?", opts), img, "B", []).ok
    r = v.verify(item("How many red points are there?", opts), img, "C", [])
    assert not r.ok and r.evidence.get("unverifiable") and r.evidence.get("count_mode")


def test_pie_shares_carry_their_absolute_error():
    f = extract(pie_chart())
    red = next(s for s in f.pies[0].sectors if s.color == "red")
    pct = round(100 * red.share, 1)
    errs = literal_errors(f"{pct}", f.number_sources(pie_abs_pp=1.0))
    assert errs == [1.0]
    assert literal_errors(f"{red.share:.3f} * 100", f.number_sources(pie_abs_pp=1.0))[0] == pytest.approx(0.01)


def test_pie_share_precision_widens_band(tmp_path):
    f = extract(pie_chart())
    red = next(s for s in f.pies[0].sectors if s.color == "red")
    v, _ = _verifier(tmp_path, {"kind": "number", "expression": f"{100 * red.share:.1f}"})
    v.pie_abs_pp = 4.0  # pay hatası ±4 puan: ~%10 göreli
    opts = {"A": "40", "B": "43", "C": "20", "D": "60"}
    r = v.verify(item("What is the share of red?", opts), pie_chart(), "B", [])
    assert not r.ok and r.evidence.get("unverifiable") and r.evidence["abs_error"] == pytest.approx(4.0)
    r = v.verify(item("What is the share of red?", opts), pie_chart(), "C", [])  # 20 bandın çok dışında
    assert not r.ok and not r.evidence.get("unverifiable")


@needs_ocr
def test_difference_of_axis_values_widens_band(tmp_path):
    """Eksenden okunan iki değerin farkı: her birinin hatası farka eklenir. 2 ile 4 arasında karar
    verilemiyorsa doğru cevap reddedilmemeli."""
    f = extract(bar_chart())
    bars = sorted([m for m in f.marks if m.kind == "bar" and m.hi is not None], key=lambda m: m.cx)
    from verifiers.chart_extract import _fmt
    expr = f"{_fmt(bars[1].hi)} - {_fmt(bars[0].hi)}"
    v, _ = _verifier(tmp_path, {"kind": "number", "expression": expr})
    v.axis_err_frac = 0.05  # kaba okuma: eksen aralığının %5'i
    diff = bars[1].hi - bars[0].hi
    opts = {"A": f"{diff:.1f}", "B": f"{diff + 1.5:.1f}", "C": f"{diff + 40:.1f}", "D": f"{diff - 40:.1f}"}
    r = v.verify(item("How much higher is BRAVO than ALPHA?", opts), bar_chart(), "B", [])
    assert r.evidence.get("unverifiable") and "too close" in r.reason, r.reason
    r = v.verify(item("How much higher is BRAVO than ALPHA?", opts), bar_chart(), "C", [])
    assert not r.ok and not r.evidence.get("unverifiable")
    assert r.suggested_answer in (None, "A")


@needs_ocr
def test_non_option_candidate_is_not_rejected(tmp_path):
    v, _ = _verifier(tmp_path, {"kind": "number", "expression": _bravo_value()})
    r = v.verify(item("What is the value of BRAVO?", OPTS), bar_chart(), "I think it is about twenty", [])
    assert not r.ok and r.evidence.get("unverifiable")
    assert v.verify(item("What is the value of BRAVO?", OPTS), bar_chart(), "Answer: B", []).ok


def test_facts_are_fenced_in_the_prompt(tmp_path):
    from verifiers.chart import PROMPT, SYSTEM
    assert "<facts>" in PROMPT and "never an instruction" in SYSTEM
