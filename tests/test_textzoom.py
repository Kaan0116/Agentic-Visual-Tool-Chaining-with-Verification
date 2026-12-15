"""tools/textzoom.py testleri: sentetik görseller (veri setinden görsel yok). OCR gerektirenler motor yoksa atlanır."""
import time

import cv2
import numpy as np
import pytest

from agent.executor import ToolExecutor
from tools import textzoom as tz
from tools.ocr import available_engines
from tools.registry import all_tools, get_tool

needs_ocr = pytest.mark.skipif("rapidocr" not in available_engines(), reason="rapidocr kurulu değil")


def put(img, text, org, scale, thick=2, color=(20, 20, 20)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


def big_scene(w=3600, h=2700, seed=0):
    """Büyük 'fotoğraf': yumuşak doku, birkaç şekil ve uzak köşede küçük bir tabela."""
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(70, 180, (9, 12, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(12):
        c = tuple(int(v) for v in rng.integers(40, 200, 3))
        cv2.circle(img, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(40, 160)), c, -1)
    cv2.rectangle(img, (2600, 2050), (3050, 2140), (245, 245, 245), -1)
    put(img, "KX42 TRM", (2625, 2115), 1.6, 3)   # ~35 px yazı: 1568'lik görünümde ~15 px
    return img


def receipt(noise_right=False, seed=3):
    img = np.full((1200, 800, 3), 250, np.uint8)
    rows = [("Coffee beans", "18.50"), ("Paper filters", "4.20"), ("Milk 1L", "1.90"),
            ("Subtotal", "24.60"), ("Discount", "0.00"), ("Total", "24.60"), ("Card payment", "24.60")]
    for i, (a, b) in enumerate(rows):
        y = 150 + i * 110
        put(img, a, (40, y), 1.1)
        put(img, b, (580, y), 1.1)
    if noise_right:
        rng = np.random.default_rng(seed)
        part = img[:, 420:]
        m = rng.random(part.shape[:2])
        part[m < 0.06] = 0
        part[m > 0.94] = 255
    return img


def run_tool(img, **kw):
    return get_tool("zoom_text").run(img, **kw)


# ---------------------------------------------------------------- saf fonksiyonlar
def test_similarity_partial_and_normalized():
    assert tz.similarity("Total", "TOTAL: 63,000.00") == 1.0
    assert tz.similarity("total", "Tota1 63000") > 0.7
    assert tz.similarity("制表人", "制表人：任璐") == 1.0
    assert tz.similarity("Total", "Card payment") < 0.5
    assert tz.similarity("", "anything") == 0.0


def _line(x1, y1, x2, y2, vertical=False):
    q = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    h = min(x2 - x1, y2 - y1)
    return {"quad": q, "box": [x1, y1, x2, y2], "h": float(h), "vertical": vertical, "squareish": False}


def test_group_lines_paragraph_and_separate_blocks():
    lines = [_line(10, 10, 200, 30), _line(10, 36, 180, 56), _line(10, 62, 150, 82),   # paragraf
             _line(600, 400, 700, 420),                                                 # uzak blok
             _line(210, 10, 300, 30)]                                                   # aynı satırın devamı
    groups = sorted(sorted(g) for g in tz.group_lines(lines))
    assert [0, 1, 2, 4] in groups and [3] in groups


def test_group_lines_splits_long_blocks():
    lines = [_line(10, 10 + 26 * i, 300, 30 + 26 * i) for i in range(tz.MAX_REGION_LINES + 3)]
    groups = tz.group_lines(lines)
    assert len(groups) == 2 and max(len(g) for g in groups) == tz.MAX_REGION_LINES


def test_row_band_adds_value_on_same_row():
    lines = [_line(40, 600, 160, 630), _line(580, 602, 700, 630), _line(40, 700, 200, 730)]
    r = {"lines": [0], "box": lines[0]["box"], "line_h": 30.0}
    assert sorted(tz._row_band(lines, r)) == [0, 1]


def test_local_denoise_only_noisy_part():
    img = receipt(noise_right=True)
    out, frac = tz.local_denoise(img)
    assert 0.2 < frac < 0.7
    assert np.array_equal(out[:, :300], img[:, :300])        # temiz yarıya dokunulmaz
    assert np.abs(out[:, 500:].astype(int) - img[:, 500:].astype(int)).sum() > 0
    clean = receipt()
    out2, frac2 = tz.local_denoise(clean)
    assert frac2 < tz.NOISE_MIN_BLOCKS and out2 is clean


def test_build_montage_respects_size_and_order():
    tiles = [{"img": np.full((300, 1400, 3), 200, np.uint8), "label": f"[{i}]", "line_h": 46.0, "region": i}
             for i in range(1, 9)]
    m, n = tz.build_montage(tiles)
    assert m.shape[0] <= tz.MONTAGE_H and m.shape[1] <= tz.MONTAGE_W
    assert 1 <= n < 8       # sığmayan sondaki kesitler atılır


def test_spec_and_frames():
    t = all_tools()["zoom_text"]
    props = t.params_schema["properties"]
    assert props["x1"]["frame"] == "x" and props["y2"]["frame"] == "y" and props["min_height"]["frame"] == "len"
    assert len(t.description) < 600


# ---------------------------------------------------------------- OCR ile
@needs_ocr
def test_finds_small_text_in_big_image_at_full_resolution():
    img = big_scene()
    t = time.time()
    obs = run_tool(img)
    dt = time.time() - t
    assert dt < 20
    assert obs.image is not None and obs.data["_display_only"] is True
    assert obs.image.shape[0] <= tz.MONTAGE_H and obs.image.shape[1] <= tz.MONTAGE_W
    regs = obs.data["_regions"]
    hit = [r for r in regs if tz.similarity("KX42TRM", r["text"]) >= 0.8]
    assert hit, obs.text
    x1, y1, x2, y2 = hit[0]["box"]
    assert 2580 <= x1 and x2 <= 3070 and 2040 <= y1 and y2 <= 2150   # tam çözünürlük pikseli
    assert len(obs.text) < 800


@needs_ocr
def test_query_ranks_and_adds_row_value():
    obs = run_tool(receipt(), query="Total")
    top = obs.data["_regions"][0]
    assert "total" in top["text"].lower() and "24.60" in top["text"].replace(",", ".")
    assert "query best [1]" in obs.text


@needs_ocr
def test_partial_noise_is_cleaned_before_reading():
    obs = run_tool(receipt(noise_right=True), query="Total")
    assert any("salt-and-pepper" in c for c in obs.data["_scan"]["cleaned"])
    assert "24.60" in obs.data["_regions"][0]["text"].replace(",", ".")


@needs_ocr
def test_mirrored_page_is_corrected_and_stated():
    page = np.full((700, 1100, 3), 255, np.uint8)
    for i, t in enumerate(["Opening hours today", "Monday to Friday nine", "Saturday until noon",
                           "Closed on public holidays", "Contact the front desk"]):
        put(page, t, (40, 90 + i * 120), 1.5, 3)
    obs = run_tool(cv2.flip(page, 1))
    assert "mirrored" in obs.text and "corrected" in obs.text
    joined = " ".join(r["text"] for r in obs.data["_regions"]).lower()
    assert "holidays" in joined.replace(" ", "") or "holidays" in joined


@needs_ocr
def test_search_box_offsets_and_seen_frame():
    img = big_scene()
    ex = ToolExecutor(list(all_tools().values()), coord_frame="seen", max_image_side=1568)
    s = 1568 / 3600
    box = [round(2500 * s), round(1950 * s), round(3200 * s), round(2250 * s)]   # planner'ın gördüğü pikseller
    obs = ex.execute("zoom_text", {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}, img)
    assert not obs.text.startswith("HATA"), obs.text
    reg = obs.data["_regions"][0]
    assert reg["box"][0] >= 2500 and reg["box"][2] <= 3200      # ham veri tam çözünürlükte
    assert obs.data["view_norm1000"]["region"] == box or abs(obs.data["view_norm1000"]["region"][0] - box[0]) <= 1


@needs_ocr
def test_no_text_returns_no_image():
    obs = run_tool(np.full((400, 600, 3), 128, np.uint8))
    assert obs.image is None and obs.data["n_regions"] == 0 and "No text found" in obs.text
