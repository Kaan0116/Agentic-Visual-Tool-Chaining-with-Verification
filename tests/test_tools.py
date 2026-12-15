"""tools/ araçlarının birim testleri (küçük sentetik görseller)."""
import cv2
import numpy as np
import pytest

from common.types import Observation
from tools.registry import get_tool
from tools.ocr import available_engines


def blobs_image(n_rows=3, n_cols=4, r=8, gap=30, color=(255, 255, 255), bg=0):
    h, w = n_rows * gap + gap, n_cols * gap + gap
    img = np.full((h, w, 3), bg, np.uint8)
    for i in range(n_rows):
        for j in range(n_cols):
            cv2.circle(img, (gap + j * gap, gap + i * gap), r, color, -1)
    return img


def run(name, img, **params):
    obs = get_tool(name).run(img.copy(), **params)
    assert isinstance(obs, Observation)
    assert obs.text
    return obs


# ---------- geometry ----------

def test_crop_and_clamp():
    img = np.zeros((100, 200, 3), np.uint8)
    obs = run("crop", img, x1=10, y1=20, x2=60, y2=50)
    assert obs.image.shape == (30, 50, 3)
    assert obs.data["bbox"] == [10, 20, 60, 50]
    obs = run("crop", img, x1=-30, y1=-5, x2=500, y2=40)
    assert obs.image.shape == (40, 200, 3)
    assert "clamped" in obs.text


def test_crop_swapped_and_padding():
    img = np.zeros((100, 100), np.uint8)
    obs = run("crop", img, x1=60, y1=60, x2=40, y2=40, padding=5)
    assert obs.data["bbox"] == [35, 35, 65, 65]


def test_crop_empty_raises():
    with pytest.raises(ValueError):
        get_tool("crop").run(np.zeros((50, 50, 3), np.uint8), x1=200, y1=200, x2=300, y2=300)


def test_crop_does_not_alias_input():
    img = np.zeros((20, 20), np.uint8)
    obs = get_tool("crop").run(img, x1=0, y1=0, x2=10, y2=10)
    obs.image[:] = 255
    assert img.max() == 0


def test_resize():
    img = np.zeros((10, 20, 3), np.uint8)
    obs = run("resize", img, scale=3)
    assert obs.image.shape == (30, 60, 3)
    obs = run("resize", img, scale=0.5)
    assert obs.image.shape == (5, 10, 3)


def test_resize_caps_huge():
    img = np.zeros((4000, 10), np.uint8)
    obs = run("resize", img, scale=8)
    assert max(obs.image.shape) <= 8000
    assert "reduced" in obs.text


def test_rotate_flip_and_90():
    img = np.zeros((10, 20), np.uint8)
    img[0, 0] = 255  # sol üst
    obs = run("rotate", img, flip="horizontal")
    assert obs.image[0, 19] == 255
    obs = run("rotate", img, angle=90)  # saat yönü tersi: sol üst -> sol alt
    assert obs.image.shape == (20, 10)
    assert obs.image[19, 0] == 255


def test_rotate_arbitrary_expands():
    img = np.zeros((100, 100, 3), np.uint8)
    obs = run("rotate", img, angle=45)
    assert obs.image.shape[0] > 100


def test_rotate_noop_raises():
    with pytest.raises(ValueError):
        get_tool("rotate").run(np.zeros((5, 5), np.uint8))


# ---------- enhance ----------

def test_convert_color_modes():
    img = np.zeros((10, 10, 3), np.uint8)
    img[:, :5] = (0, 0, 255)  # kırmızı
    assert run("convert_color", img, mode="gray").image.ndim == 2
    assert run("convert_color", img, mode="invert").image[0, 9].tolist() == [255, 255, 255]
    s = run("convert_color", img, mode="hsv_s").image
    assert s[0, 0] == 255 and s[0, 9] == 0
    # gri girdi de kabul edilir
    assert run("convert_color", np.zeros((5, 5), np.uint8), mode="lab_l").image.shape == (5, 5)


@pytest.mark.parametrize("method", ["linear", "gamma", "equalize", "clahe"])
def test_enhance_methods(method):
    rng = np.random.default_rng(0)
    img = rng.integers(100, 140, (40, 40, 3), dtype=np.uint8)
    obs = run("enhance", img, method=method)
    assert obs.image.shape == img.shape
    if method in ("linear", "equalize", "clahe"):
        assert obs.data["std"] >= float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std())


@pytest.mark.parametrize("method", ["gaussian", "median", "bilateral", "nlmeans", "sharpen"])
def test_filter_methods(method):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (30, 30, 3), dtype=np.uint8)
    obs = run("filter", img, method=method, ksize=4)  # çift ksize tek'e çevrilir
    assert obs.image.shape == img.shape
    assert obs.data["ksize"] == 5


def test_median_removes_salt_noise():
    img = np.zeros((50, 50), np.uint8)
    img[::7, ::5] = 255
    obs = run("filter", img, method="median", ksize=3)
    assert obs.image.max() == 0


# ---------- segment ----------

def test_threshold_otsu_and_invert():
    img = np.zeros((20, 20), np.uint8)
    img[5:10, 5:10] = 200
    obs = run("threshold", img, method="otsu")
    assert set(np.unique(obs.image)) == {0, 255}
    assert obs.data["foreground_fraction"] == pytest.approx(25 / 400)
    inv = run("threshold", img, method="fixed", value=100, invert=True)
    assert inv.image[0, 0] == 255 and inv.image[7, 7] == 0


def test_threshold_adaptive():
    img = np.tile(np.linspace(50, 200, 60, dtype=np.uint8), (60, 1))
    img[20:40, 20:40] = 0
    obs = run("threshold", img, method="adaptive", invert=True)
    assert obs.image[30, 30] == 255


def test_color_mask_named_and_custom():
    img = np.zeros((20, 40, 3), np.uint8)
    img[:, :10] = (0, 0, 255)  # kırmızı
    img[:, 10:20] = (255, 0, 0)  # mavi
    red = run("color_mask", img, color="red")
    assert red.data["fraction"] == pytest.approx(0.25)
    blue = run("color_mask", img, color="blue")
    assert blue.image[0, 15] == 255 and blue.image[0, 5] == 0
    wrap = run("color_mask", img, h_min=170, h_max=10, s_min=100, v_min=100)  # kırmızı çevresinde sarmal
    assert wrap.data["fraction"] == pytest.approx(0.25)
    masked = run("color_mask", img, color="red", output="masked")
    assert masked.image.ndim == 3 and masked.image[0, 15].tolist() == [0, 0, 0]


@pytest.mark.parametrize("op", ["open", "close", "erode", "dilate", "gradient", "tophat", "blackhat"])
def test_morphology_ops(op):
    img = np.zeros((30, 30), np.uint8)
    img[10:20, 10:20] = 255
    obs = run("morphology", img, op=op, ksize=3)
    assert obs.image.shape == img.shape


def test_morphology_open_removes_specks():
    img = np.zeros((30, 30), np.uint8)
    img[10:20, 10:20] = 255
    img[2, 2] = 255
    obs = run("morphology", img, op="open", ksize=3)
    assert obs.image[2, 2] == 0 and obs.image[15, 15] == 255


def test_edge_detect():
    img = np.zeros((40, 40), np.uint8)
    img[10:30, 10:30] = 255
    obs = run("edge_detect", img, low=150, high=50)  # ters verilen eşikler düzeltilir
    assert obs.data["edge_fraction"] > 0
    assert obs.image[20, 20] == 0


# ---------- analysis ----------

def test_count_components_counts_blobs():
    obs = run("count_components", blobs_image())
    assert obs.data["count"] == 12
    assert len(obs.data["objects"]) == 12
    assert obs.image is not None and obs.image.ndim == 3
    assert "auto-thresholded" in obs.text


def test_count_components_area_filter():
    img = cv2.cvtColor(blobs_image(), cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    mask[2, 2] = 255  # tek piksellik gürültü
    obs = run("count_components", mask, min_area=20, annotate=False)
    assert obs.data["count"] == 12 and obs.data["ignored_small"] == 1
    assert obs.image is None
    assert run("count_components", mask, min_area=0, max_area=100).data["count"] == 1


def test_count_components_dark_objects_on_light_background():
    img = blobs_image(color=(0, 0, 0), bg=255)
    assert run("count_components", img).data["count"] == 12


def test_count_components_split_touching():
    mask = np.zeros((60, 100), np.uint8)
    cv2.circle(mask, (35, 30), 15, 255, -1)
    cv2.circle(mask, (62, 30), 15, 255, -1)  # ilk daireye değiyor
    assert run("count_components", mask).data["count"] == 1
    assert run("count_components", mask, split_touching=True).data["count"] == 2


def test_find_contours_measures_and_polygons():
    mask = np.zeros((100, 200), np.uint8)
    cv2.rectangle(mask, (10, 10), (50, 50), 255, -1)
    tri = np.array([[120, 80], [160, 80], [140, 20]], np.int32)
    cv2.fillPoly(mask, [tri], 255)
    obs = run("find_contours", mask, approx_epsilon=0.02)
    assert obs.data["count"] == 2
    verts = sorted(o["vertices"] for o in obs.data["objects"])
    assert verts == [3, 4]
    shares = [o["share"] for o in obs.data["objects"]]
    assert sum(shares) == pytest.approx(1.0, abs=1e-3)
    assert obs.data["objects"][0]["area"] >= obs.data["objects"][1]["area"]  # büyükten küçüğe


def test_find_contours_pie_ratio():
    """Pasta dilimi alan oranı (chart sorularının tipik kullanımı)."""
    img = np.full((200, 200, 3), 255, np.uint8)
    cv2.ellipse(img, (100, 100), (80, 80), 0, 0, 216, (255, 0, 0), -1)  # %60 mavi
    cv2.ellipse(img, (100, 100), (80, 80), 0, 216, 360, (0, 0, 255), -1)  # %40 kırmızı
    blue = run("find_contours", run("color_mask", img, color="blue").image).data["total_area"]
    red = run("find_contours", run("color_mask", img, color="red").image).data["total_area"]
    assert blue / red == pytest.approx(1.5, rel=0.05)


def test_detect_circles():
    img = np.full((200, 300), 255, np.uint8)
    for x in (60, 150, 240):
        cv2.circle(img, (x, 100), 30, 0, 3)
    obs = run("detect_shapes", img, shape="circle", min_radius=20, max_radius=40)
    assert obs.data["count"] == 3


def test_detect_lines_orientation():
    img = np.zeros((200, 200), np.uint8)
    cv2.line(img, (10, 150), (190, 150), 255, 2)  # yatay
    cv2.line(img, (100, 10), (100, 190), 255, 2)  # dikey
    h = run("detect_shapes", img, shape="line", orientation="horizontal").data["lines"]
    v = run("detect_shapes", img, shape="line", orientation="vertical").data["lines"]
    assert h and all(min(l["angle"], 180 - l["angle"]) <= 5 for l in h)
    assert v and all(abs(l["angle"] - 90) <= 5 for l in v)


# ---------- draw ----------

def test_draw_guides_and_shapes():
    img = np.zeros((100, 100), np.uint8)
    obs = run("draw", img, shape="hline", positions=[20, 70.4], color="green")
    assert obs.image.ndim == 3 and obs.data["y"] == [20, 70]
    assert obs.image[20, 50].tolist() == [0, 200, 0]
    assert img.max() == 0  # girdi değişmedi
    assert run("draw", img, shape="vline", x1=30).data["x"] == [30]
    assert run("draw", img, shape="rect", x1=10, y1=10, x2=40, y2=40, label="A").image is not None
    d = run("draw", img, shape="circle", x1=50, y1=50, radius=20).data
    assert d["center"] == [50, 50] and d["radius"] == 20


def test_draw_missing_params_raises():
    with pytest.raises(ValueError):
        get_tool("draw").run(np.zeros((10, 10), np.uint8), shape="line", x1=1, y1=1)
    with pytest.raises(ValueError):
        get_tool("draw").run(np.zeros((10, 10), np.uint8), shape="hline")


# ---------- ocr ----------

needs_ocr = pytest.mark.skipif(not available_engines(), reason="OCR motoru kurulu değil")


def text_image(text="AGENT 2024", scale=2.0):  # O/0 gibi karışan karakterlerden kaçın
    img = np.full((120, 600, 3), 255, np.uint8)  # kenarlarda boşluk: dedektör kenara yapışık yazıyı böler
    cv2.putText(img, text, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    return img


@needs_ocr
def test_ocr_reads_text():
    obs = run("ocr", text_image())
    assert obs.image is None  # çalışma görselini değiştirmez
    assert "\n" not in obs.data["full_text"]  # tek satır
    joined = obs.data["full_text"].replace(" ", "").upper()
    assert "AGENT" in joined and "2024" in joined
    line = obs.data["lines"][0]
    assert 0 <= line["conf"] <= 1 and len(line["bbox"]) == 4


@needs_ocr
def test_ocr_region_offsets_bbox():
    img = np.full((300, 800, 3), 255, np.uint8)
    img[150:270, 100:700] = text_image()
    obs = run("ocr", img, x1=90, y1=140, x2=710, y2=280)
    assert obs.data["region"] == [90, 140, 710, 280]
    assert obs.data["lines"] and obs.data["lines"][0]["bbox"][0] >= 100  # orijinal görsel koordinatı


def test_drop_overlaps_keeps_confident_box():
    from tools.ocr import _drop_overlaps
    lines = [{"text": "2024", "conf": 0.8, "bbox": [236, 6, 387, 73]},
             {"text": "4", "conf": 0.5, "bbox": [354, 9, 417, 79]},
             {"text": "AGENT", "conf": 0.8, "bbox": [0, 0, 236, 83]}]
    assert [l["text"] for l in _drop_overlaps(lines)] == ["2024", "AGENT"]


@needs_ocr
def test_ocr_mirrored_needs_flip():
    mirrored = cv2.flip(text_image("MIRROR"), 1)
    restored = run("rotate", mirrored, flip="horizontal").image
    assert "MIRROR" in run("ocr", restored).data["full_text"].replace(" ", "").upper()


@needs_ocr
def test_ocr_blank_image():
    obs = run("ocr", np.full((100, 100, 3), 255, np.uint8))
    assert obs.data["n_lines"] == 0 and "No text" in obs.text


# ---------- gözden geçirmede bulunanlar (regresyon)

def _dots_on_white(gray=True):
    img = np.full((400, 600, 3), 255, np.uint8)
    for i in range(5):
        cv2.circle(img, (60 + 100 * i, 200), 15, (0, 0, 0), -1)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if gray else img


def test_gray_black_on_white_counts_objects_not_background():
    for img in (_dots_on_white(gray=True), _dots_on_white(gray=False)):
        obs = get_tool("count_components").run(img)
        assert obs.data["count"] == 5, obs.text
    obs = get_tool("find_contours").run(_dots_on_white(gray=True))
    assert obs.data["count"] == 5, obs.text


def test_binary_mask_with_large_central_object_is_not_inverted():
    m = np.zeros((200, 200), np.uint8)
    m[20:180, 20:180] = 255  # beyaz çoğunlukta ama kenarlar siyah: tek nesne
    assert get_tool("count_components").run(m).data["count"] == 1


def test_lines_on_white_background_are_not_hundreds():
    img = np.full((400, 600), 255, np.uint8)
    cv2.line(img, (20, 380), (580, 380), 0, 2)
    cv2.line(img, (20, 20), (20, 380), 0, 2)
    obs = get_tool("detect_shapes").run(img, shape="line")
    assert 1 <= obs.data["count"] <= 8, obs.text


def test_split_touching_is_fast_on_many_blobs():
    import time
    m = np.zeros((2000, 2000), np.uint8)
    rng = np.random.default_rng(0)
    for _ in range(300):
        cv2.circle(m, (int(rng.integers(20, 1980)), int(rng.integers(20, 1980))), 10, 255, -1)
    t = time.perf_counter()
    get_tool("count_components").run(m, split_touching=True, min_area=1)
    assert time.perf_counter() - t < 5


def test_label_stats_match_per_label_scan():
    from tools.analysis import _label_stats
    labels = np.zeros((50, 60), np.int32)
    labels[5:10, 5:20] = 3
    labels[30:45, 40:42] = 7
    st = _label_stats(labels)
    assert st[0][:5] == (5, 5, 15, 5, 75) and st[1][:5] == (40, 30, 2, 15, 30)


def test_put_label_handles_non_ascii():
    from tools._cv import put_label
    img = np.zeros((50, 200, 3), np.uint8)
    put_label(img, "Çay 北京", (5, 30))  # hata vermemeli; "?" yerine aksansız/yıldızlı yazar
    assert img.any()


def test_ocr_upscale_is_capped(monkeypatch):
    import tools.ocr as ocr
    seen = {}
    monkeypatch.setattr(ocr, "available_engines", lambda: ["rapidocr"])
    monkeypatch.setattr(ocr, "_ocr_rapid", lambda img: seen.setdefault("shape", img.shape) and [])
    ocr.run_ocr(np.zeros((2, 5000, 3), np.uint8), upscale=4)
    h, w = seen["shape"][:2]
    assert max(h, w) <= ocr.MAX_OCR_SIDE and h * w <= ocr.MAX_OCR_PIXELS * 1.01


def test_rapid_engine_pool_gives_each_thread_its_own_engine(monkeypatch):
    """Paralel çağrılar aynı motoru aynı anda kullanmamalı; havuz POOL_SIZE'ı aşmamalı."""
    import queue
    import sys
    import time
    import types
    from concurrent.futures import ThreadPoolExecutor

    import tools.ocr as ocr
    made, in_use, clash = [], set(), []

    class FakeEngine:
        def __init__(self):
            made.append(self)

    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", types.SimpleNamespace(RapidOCR=FakeEngine))
    monkeypatch.setattr(ocr, "_pool", queue.LifoQueue())
    monkeypatch.setattr(ocr, "_pool_made", 0)
    monkeypatch.setattr(ocr, "POOL_SIZE", 3)

    def use(_):
        with ocr._rapid_engine() as eng:
            if id(eng) in in_use:
                clash.append(eng)
            in_use.add(id(eng))
            time.sleep(0.02)
            in_use.discard(id(eng))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(use, range(24)))
    assert not clash and 1 <= len(made) <= 3
