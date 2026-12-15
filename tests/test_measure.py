"""tools/measure.py testleri: sentetik grafik ve nesne görselleri (veri setinden görsel yok).

Grafik testleri OCR motoru kurulu değilse atlanır."""
import cv2
import numpy as np
import pytest

from agent.executor import ToolExecutor
from tools import measure as ms
from tools.ocr import available_engines
from tools.registry import get_tool

needs_ocr = pytest.mark.skipif("rapidocr" not in available_engines(), reason="rapidocr kurulu değil")

VALUES = [35.5, 72.25, 58.0, 90.4]
COLORS_BGR = [(200, 80, 40), (40, 160, 60), (40, 60, 200), (150, 40, 150)]


def bar_chart(values=VALUES, w=760, h=520, horizontal=False, labels_on_bars=False, axis=True):
    """Beyaz zemin, 0-100 ekseni (20'lik adım), ızgara, düz renkli çubuklar. -> (görsel, değer->piksel)"""
    img = np.full((h, w, 3), 255, np.uint8)
    x0, x1, y0, y1 = 110, w - 40, 60, h - 70          # çizim alanı
    font = cv2.FONT_HERSHEY_SIMPLEX
    if not horizontal:
        def pos(v):
            return y1 - (y1 - y0) * v / 100.0
        for t in range(0, 101, 20):
            y = int(round(pos(t)))
            cv2.line(img, (x0, y), (x1, y), (215, 215, 215), 1)
            if axis:
                cv2.putText(img, str(t), (x0 - 12 - 18 * len(str(t)), y + 9), font, 0.8, (60, 60, 60), 2, cv2.LINE_AA)
        bw = 80
        for i, (v, c) in enumerate(zip(values, COLORS_BGR)):
            xa = x0 + 40 + i * 140
            cv2.rectangle(img, (xa, int(round(pos(v)))), (xa + bw, y1), c, -1)
            cv2.putText(img, "QWER"[i] + "x", (xa + 20, y1 + 35), font, 0.8, (60, 60, 60), 2, cv2.LINE_AA)
            if labels_on_bars:
                cv2.putText(img, f"{v:g}", (xa + 8, int(round(pos(v))) - 10), font, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
        return img, pos
    def hpos(v):
        return x0 + (x1 - x0) * v / 100.0
    for t in range(0, 101, 20):
        x = int(round(hpos(t)))
        cv2.line(img, (x, y0), (x, y1), (215, 215, 215), 1)
        cv2.putText(img, str(t), (x - 9 * len(str(t)), y1 + 35), font, 0.8, (60, 60, 60), 2, cv2.LINE_AA)
    bh = 50
    for i, (v, c) in enumerate(zip(values, COLORS_BGR)):
        ya = y0 + 30 + i * 95
        cv2.rectangle(img, (x0, ya), (int(round(hpos(v))), ya + bh), c, -1)
        cv2.putText(img, "QWER"[i] + "x", (x0 - 60, ya + 35), font, 0.8, (60, 60, 60), 2, cv2.LINE_AA)
    return img, hpos


# ---------------------------------------------------------------- yardımcılar (OCR gerektirmez)
def test_regular_ticks():
    assert ms._regular_ticks([0, 20, 40, 60, 80, 100])
    assert ms._regular_ticks([0, 20, 60, 80])          # OCR bir tick'i kaçırmış: adımın katı
    assert not ms._regular_ticks([49, 51, 60])         # aynı hizadaki veri etiketleri
    assert not ms._regular_ticks([1, 10, 100])         # logaritmik eksen desteklenmez


def test_edge_profile_subpixel():
    """Kenar yumuşatmalı (kesirli) çubuk uçları alt piksel hassasiyetle bulunur."""
    h, w = 200, 60
    img = np.full((h, w, 3), 255, np.float32)
    top, bottom = 50.3, 170.0            # sürekli koordinat: üst kenar 50.3
    color = np.array([180, 60, 30], np.float32)
    for y in range(h):
        cover = np.clip(min(y + 1, bottom) - max(y, top), 0, 1)
        img[y, 10:50] = cover * color + (1 - cover) * 255
    lab = ms._lab(img.round().astype(np.uint8))
    p0, p1, _ = ms._edge_profile(lab, [10, 50, 50, 170], vertical=True)
    assert abs(p0 - top) < 0.15
    assert abs(p1 - bottom) < 0.15


# ---------------------------------------------------------------- read_chart
@needs_ocr
def test_read_chart_vertical_values_within_bound():
    img, _ = bar_chart()
    r = ms.chart_reading(img)
    assert r["chart_type"] == "vertical bar chart"
    got = sorted([b for b in r["bars"] if "end" in b], key=lambda b: b["box"][0])
    assert len(got) == len(VALUES)
    for b, v in zip(got, VALUES):
        assert abs(b["end"] - v) <= b["err"], (b["end"], v, b["err"])
        assert b["err"] < 1.5                       # 0-100 ekseninde işe yarar bir hassasiyet
    text, _ = ms.chart_text(r)
    assert "Bars (values ±" in text and "NOT RELIABLE" not in text


@needs_ocr
def test_read_chart_horizontal_values_within_bound():
    img, _ = bar_chart(horizontal=True)
    r = ms.chart_reading(img)
    assert r["chart_type"] == "horizontal bar chart"
    got = sorted([b for b in r["bars"] if "end" in b], key=lambda b: b["box"][1])
    assert len(got) == len(VALUES)
    for b, v in zip(got, VALUES):
        assert abs(b["end"] - v) <= b["err"], (b["end"], v, b["err"])


@needs_ocr
def test_read_chart_labels_only_scale():
    """Eksen etiketi yok, çubuklarda basılı değer var: ölçek etiketlerden kurulur, etiketsiz çubuk tahmin edilir."""
    vals = [30.0, 80.0, 55.0, 65.0]
    img, pos = bar_chart(values=vals, axis=False, labels_on_bars=True)
    # üçüncü çubuğun etiketini sil (beyaz kutu): onun değeri etiketlerden kurulan ölçekten okunmalı
    xa = 110 + 40 + 2 * 140
    cv2.rectangle(img, (xa - 5, int(pos(55.0)) - 40), (xa + 90, int(pos(55.0)) - 2), (255, 255, 255), -1)
    r = ms.chart_reading(img)
    assert r["label_scale"] is not None
    third = [b for b in r["bars"] if "end" in b and xa - 5 <= b["box"][0] <= xa + 5]
    assert third and not third[0]["label"]
    assert abs(third[0]["end"] - 55.0) <= third[0]["err"], third[0]
    for b in r["bars"]:
        if "end" in b:
            truth = min(vals, key=lambda v: abs(v - b["end"]))
            assert abs(b["end"] - truth) <= b["err"] + 1e-6


@needs_ocr
def test_read_chart_says_not_reliable_without_scale():
    img = np.full((400, 600, 3), 255, np.uint8)
    for i, c in enumerate(COLORS_BGR):
        cv2.rectangle(img, (60 + i * 120, 100 + i * 40), (140 + i * 120, 350), c, -1)
    o = get_tool("read_chart").run(img)
    assert "NOT RELIABLE" in o.text
    assert "px" in o.text                            # ölçek yokken yalnızca piksel uzunlukları (oranlar için)
    assert o.data["calibrated"] is False


@needs_ocr
def test_read_chart_rotated_chart_is_flagged_or_still_correct():
    """90 derece dönük grafikte araç ya güvenilmez der ya da okuduğu değerler (geometrik olarak geçerli) doğrudur;
    asla yanlış bir değeri güvenle vermez."""
    img, _ = bar_chart()
    rot = np.ascontiguousarray(np.rot90(img, 1))
    r = ms.chart_reading(rot)
    if not r["calibrated"]:
        return
    for b in r["bars"]:
        if "end" in b:
            assert any(abs(b["end"] - v) <= b["err"] for v in VALUES) or r["warnings"]


@needs_ocr
def test_read_chart_tool_via_executor_and_color_filter():
    img, _ = bar_chart()
    ex = ToolExecutor()
    obs = ex.execute("read_chart", {"color": "green"}, img)
    assert not obs.text.startswith("HATA"), obs.text
    assert "green" in obs.text and "purple" not in obs.text
    assert len(obs.text) <= ms.MAX_TEXT + 120
    assert obs.data.get("_detail", {}).get("bars")


# ---------------------------------------------------------------- count_objects
def blobs(n=40, r=9, w=520, h=420, seed=0, dark=True):
    """Ayrık, benzer boyutlu diskler (min mesafe korunur). -> görsel"""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 235, np.uint8)
    pts = []
    while len(pts) < n:
        p = rng.integers(r + 4, [w - r - 4, h - r - 4])
        if all(np.hypot(*(p - q)) > 2 * r + 6 for q in pts):
            pts.append(p)
    for p in pts:
        cv2.circle(img, (int(p[0]), int(p[1])), r, (40, 40, 40) if dark else (250, 250, 250), -1, cv2.LINE_AA)
    return img


def test_count_objects_consistent_on_separate_blobs():
    o = get_tool("count_objects").run(blobs(40), polarity="dark", annotate=False)
    assert o.data["label"] == "consistent", o.text
    lo, hi = o.data["range"]
    assert lo <= 40 <= hi and hi - lo <= 5
    assert "CONSISTENT" in o.text


def test_count_objects_binary_mask_input():
    g = cv2.cvtColor(blobs(25, seed=3), cv2.COLOR_BGR2GRAY)
    mask = np.where(g < 128, 255, 0).astype(np.uint8)
    o = get_tool("count_objects").run(mask, annotate=False)
    assert o.data["label"] == "consistent", o.text
    lo, hi = o.data["range"]
    assert lo <= 25 <= hi


def test_count_objects_unreliable_on_texture():
    """Doğal doku / sahne: yöntemler anlaşmaz, araç sayıyı güvenilir diye vermez."""
    rng = np.random.default_rng(5)
    base = cv2.resize(rng.integers(30, 220, (24, 32, 3)).astype(np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
    noise = rng.normal(0, 25, base.shape)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    o = get_tool("count_objects").run(img, annotate=False)
    assert o.data["label"] != "consistent", o.text


def test_count_objects_region_and_touching_clumps():
    """Yapışık çiftler: bileşen sayısı ile watershed/alan tahminleri ayrışır; tek başına bileşen sayısı
    'consistent' sayılmaz. Bölge parametresi yalnızca kutunun içini sayar."""
    img = np.full((300, 600, 3), 235, np.uint8)
    for i in range(10):
        cx = 40 + i * 52
        cv2.circle(img, (cx, 80), 12, (40, 40, 40), -1)
        cv2.circle(img, (cx + 18, 80), 12, (40, 40, 40), -1)    # dokunan ikinci disk
    for i in range(8):
        cv2.circle(img, (50 + i * 60, 220), 12, (40, 40, 40), -1)
    full = get_tool("count_objects").run(img, polarity="dark", annotate=False)
    assert not (full.data["label"] == "consistent" and full.data["range"][1] < 28), full.text
    reg = get_tool("count_objects").run(img, polarity="dark", x1=0, y1=170, x2=600, y2=300, annotate=False)
    lo, hi = reg.data["range"]
    assert lo <= 8 <= hi
    assert reg.data["region"] == [0, 170, 600, 300]


def test_count_objects_nothing_to_count():
    o = get_tool("count_objects").run(np.full((200, 200, 3), 128, np.uint8), annotate=False)
    assert o.data["label"] == "unreliable"
