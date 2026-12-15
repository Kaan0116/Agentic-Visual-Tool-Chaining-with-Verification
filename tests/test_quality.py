"""tools/quality.py testleri: sentetik görsellere bilinen bozulmalar uygulanır, teşhis denetlenir.

Veri setinden görsel kullanılmaz. Yön testleri OCR motoru kurulu değilse atlanır."""
import cv2
import numpy as np
import pytest

from agent.executor import ToolExecutor
from common.types import Observation
from tools import quality as q
from tools.ocr import available_engines
from tools.registry import get_tool

needs_ocr = pytest.mark.skipif("rapidocr" not in available_engines(), reason="rapidocr kurulu değil")


def chart_image(w=640, h=420):
    """Beyaz zeminli basit çubuk grafik: düz renkler, 1 px ızgara, yazı."""
    img = np.full((h, w, 3), 255, np.uint8)
    for y in range(80, h - 40, 40):
        cv2.line(img, (60, y), (w - 20, y), (210, 210, 210), 1)
    for i, c in enumerate([(200, 80, 40), (40, 160, 60), (40, 60, 200), (150, 40, 150)]):
        cv2.rectangle(img, (100 + i * 120, 120 + i * 40), (180 + i * 120, h - 40), c, -1)
    cv2.line(img, (60, h - 40), (w - 20, h - 40), (0, 0, 0), 1)
    cv2.putText(img, "Quarterly revenue", (150, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def photo_image(w=640, h=480, seed=0):
    """Fotoğraf benzeri: yumuşak doku + birkaç keskin nesne (tam beyaz/siyah alan yok)."""
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(60, 190, (12, 16, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(25):
        c = tuple(int(v) for v in rng.integers(30, 220, 3))
        cv2.circle(base, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(8, 30)), c, -1)
    return base


def text_page(lines=None, w=900, h=520):
    lines = lines or ["Annual sales report 2023", "Revenue by product category", "Northern region customers",
                      "Average monthly growth rate", "Source: internal finance data", "Prepared by the planning team"]
    img = np.full((h, w, 3), 255, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (40, 70 + i * 75), cv2.FONT_HERSHEY_DUPLEX, 1.3, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def salt_pepper(img, density, seed=1):
    rng = np.random.default_rng(seed)
    out = img.copy()
    m = rng.random(img.shape[:2])
    out[m < density / 2] = 0
    out[m > 1 - density / 2] = 255
    return out


def degrade(upright, flip, angle):
    """Düzeltmesi (flip, angle) olan görseli üret: düzeltmenin tersi."""
    x = np.rot90(upright, (-angle // 90) % 4)
    if flip == "horizontal":
        x = cv2.flip(x, 1)
    return np.ascontiguousarray(x)


def kinds(img):
    return {p["kind"] for p in q.find_problems(q.photometry(img))}


def diagnose(img, **kw):
    obs = get_tool("diagnose").run(img.copy(), **kw)
    assert isinstance(obs, Observation) and obs.text and obs.image is None
    return obs


# ---------- fotometri ----------

@pytest.mark.parametrize("make", [chart_image, photo_image], ids=["chart", "photo"])
def test_clean_image_has_no_problems(make):
    obs = diagnose(make(), orientation=False)
    assert obs.data["n_problems"] == 0 and obs.data["fixes"] == []
    assert "no quality problem" in obs.text


@pytest.mark.parametrize("make", [chart_image, photo_image], ids=["chart", "photo"])
def test_dark_detected_with_linear_fix(make):
    for alpha in (0.05, 0.3):
        obs = diagnose(cv2.convertScaleAbs(make(), alpha=alpha), orientation=False)
        assert obs.data["problems"] == ["dark"]
        assert obs.data["fixes"][0].startswith("enhance method=linear alpha=")
    # çok karanlık: tek çağrı (alpha <= 5) yetmez, iki adım önerilir
    assert len(diagnose(cv2.convertScaleAbs(make(), alpha=0.03), orientation=False).data["fixes"]) == 2


def test_dark_background_with_bright_content_is_not_dark():
    img = np.zeros((400, 600, 3), np.uint8)   # koyu tema: siyah zemin, parlak yazı ve çubuklar
    cv2.putText(img, "Night mode dashboard", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    cv2.rectangle(img, (60, 150), (300, 350), (230, 230, 230), -1)
    assert "dark" not in kinds(img)


@pytest.mark.parametrize("make", [chart_image, photo_image], ids=["chart", "photo"])
def test_low_contrast_detected(make):
    assert "low_contrast" in kinds(cv2.convertScaleAbs(make(), alpha=0.15, beta=110))
    washed = diagnose(cv2.convertScaleAbs(make(), alpha=0.25, beta=185), orientation=False)
    assert "low_contrast" in washed.data["problems"]
    assert any(f.startswith("enhance method=gamma gamma=") for f in washed.data["fixes"])


@pytest.mark.parametrize("make", [chart_image, photo_image], ids=["chart", "photo"])
def test_salt_and_pepper_detected(make):
    for d in (0.02, 0.05):
        obs = diagnose(salt_pepper(make(), d), orientation=False)
        assert "impulse_noise" in obs.data["problems"]
        assert "filter method=median ksize=3" in obs.data["fixes"]
    heavy = diagnose(salt_pepper(make(), 0.35), orientation=False)
    assert heavy.data["fixes"][:2] == ["filter method=median ksize=5", "filter method=gaussian ksize=5"]


def test_thin_lines_and_dot_pattern_are_not_noise():
    img = chart_image()
    for x in range(60, 620, 9):       # noktalı çizgi ve yerel tarama deseni: gürültü değil
        cv2.circle(img, (x, 100), 0, (0, 0, 0), -1)
    for y in range(200, 300, 4):
        for x in range(100, 180, 4):
            img[y, x] = 0
    assert "impulse_noise" not in kinds(img)


@pytest.mark.parametrize("make", [chart_image, photo_image], ids=["chart", "photo"])
def test_grain_detected(make):
    rng = np.random.default_rng(3)
    noisy = np.clip(make().astype(np.float32) + rng.normal(0, 25, make().shape), 0, 255).astype(np.uint8)
    obs = diagnose(noisy, orientation=False)
    assert "grain" in obs.data["problems"] and "impulse_noise" not in obs.data["problems"]
    assert any(f.startswith("filter method=nlmeans") for f in obs.data["fixes"])


@pytest.mark.parametrize("make", [chart_image, photo_image], ids=["chart", "photo"])
def test_blur_detected(make):
    assert "blur" not in kinds(make())
    obs = diagnose(cv2.GaussianBlur(make(), (0, 0), 3), orientation=False)
    assert "blur" in obs.data["problems"]
    assert obs.data["metrics"]["sharpness"] < q.BLUR_MAX_SHARPNESS


def test_glare_on_photo_but_not_white_chart_background():
    img = photo_image()
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.clip(1.25 * np.exp(-((xx - w * 0.45) ** 2 + (yy - h * 0.4) ** 2) / (2 * (0.25 * h) ** 2)), 0, 1)[..., None]
    glared = (img * (1 - a) + 255 * a).astype(np.uint8)
    obs = diagnose(glared, orientation=False)
    assert "overexposed" in obs.data["problems"]
    assert "overexposed" not in kinds(chart_image())   # %80 beyaz zemin parlama değildir


def test_small_image_and_flat_image():
    obs = diagnose(cv2.resize(chart_image(), (160, 105)), orientation=False)
    assert "small" in obs.data["problems"] and any(f.startswith("resize scale=") for f in obs.data["fixes"])
    flat = diagnose(np.full((300, 300, 3), 128, np.uint8))   # kenarsız görsel: hata yok, keskinlik ölçülemez
    assert flat.data["metrics"]["sharpness"] is None
    assert diagnose(np.full((40, 40), 7, np.uint8), orientation=False).data["size"] == [40, 40]


def test_gray_and_large_inputs_are_fast_and_unchanged():
    import time
    big = cv2.resize(photo_image(), (4000, 3000), interpolation=cv2.INTER_CUBIC)
    keep = big.copy()
    t = time.time()
    diagnose(big, orientation=False)
    assert time.time() - t < 8
    assert np.array_equal(big, keep)
    assert diagnose(cv2.cvtColor(chart_image(), cv2.COLOR_BGR2GRAY), orientation=False).data["n_problems"] == 0


def test_despeckle_removes_dots_keeps_thin_strokes():
    img = np.full((120, 200), 255, np.uint8)
    cv2.line(img, (10, 60), (190, 60), 0, 1)          # 1 px çizgi
    cv2.putText(img, "abc", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 120, 1)
    noisy = img.copy()
    for (y, x) in [(10, 10), (100, 150), (80, 30), (20, 180)]:
        noisy[y, x] = 0
    out = q.despeckle(noisy)
    assert np.array_equal(out, img)                    # noktalar gitti, çizgi ve yazı aynı
    assert not np.array_equal(cv2.medianBlur(noisy, 3), img)   # düz medyan çizgiyi siler


def test_every_recommended_fix_is_a_valid_tool_call():
    ex = ToolExecutor()
    base, rng = chart_image(), np.random.default_rng(5)
    cases = [cv2.convertScaleAbs(base, alpha=0.03), cv2.convertScaleAbs(base, alpha=0.4),
             cv2.convertScaleAbs(base, alpha=0.15, beta=110), cv2.convertScaleAbs(base, alpha=0.06, beta=100),
             cv2.convertScaleAbs(base, alpha=0.25, beta=185), salt_pepper(base, 0.05), salt_pepper(base, 0.35),
             np.clip(base + rng.normal(0, 25, base.shape), 0, 255).astype(np.uint8),
             cv2.GaussianBlur(base, (0, 0), 3), cv2.resize(base, (160, 105))]
    seen = set()
    for img in cases:
        for call in diagnose(img, orientation=False).data["fixes"]:
            name, *kv = call.split()
            params = {}
            for item in kv:
                k, v = item.split("=")
                try:
                    params[k] = float(v) if "." in v or "-" in v else int(v)
                except ValueError:
                    params[k] = v
            errs, p = ex.validate(name, params)
            assert not errs, (call, errs)
            assert not ex.execute(name, p, img).text.startswith("HATA")
            seen.add(name)
    assert {"enhance", "filter", "resize"} <= seen
    for flip, angle in q.FIXES[1:]:                     # yön düzeltme çağrıları da geçerli rotate çağrısı
        name, *kv = q.fix_call(flip, angle).split()
        params = {k: (int(v) if v.isdigit() else v) for k, v in (i.split("=") for i in kv)}
        errs, _ = ex.validate(name, params)
        assert name == "rotate" and not errs


def test_fix_call_matches_rotate_tool():
    """fix_call'ın yazdığı rotate çağrısı, apply_fix ile aynı görseli üretmeli."""
    img = np.arange(6 * 9 * 3, dtype=np.uint8).reshape(6, 9, 3)
    rot = get_tool("rotate")
    for flip, angle in q.FIXES[1:]:
        kv = dict(i.split("=") for i in q.fix_call(flip, angle).split()[1:])
        out = rot.run(img, angle=float(kv.get("angle", 0)), flip=kv.get("flip", "none")).image
        assert np.array_equal(out, q.apply_fix(img, flip, angle)), (flip, angle)
        assert np.array_equal(q.apply_fix(degrade(img, flip, angle), flip, angle), img)


# ---------- auto_fix ----------

def test_auto_fix_leaves_clean_image_alone():
    img = chart_image()
    obs = get_tool("auto_fix").run(img, orientation=False)
    assert obs.data["changed"] is False and np.array_equal(obs.image, img)
    obs.image[:] = 0
    assert img.max() == 255                              # girdi ile aynı tampon değil


def test_auto_fix_dark_and_noisy():
    clean = chart_image()
    bad = salt_pepper(cv2.convertScaleAbs(clean, alpha=0.2), 0.04)
    keep = bad.copy()
    obs = get_tool("auto_fix").run(bad, orientation=False)
    assert np.array_equal(bad, keep)
    assert obs.data["n_steps"] == 2 and obs.image.shape == clean.shape
    err_before = np.abs(bad.astype(int) - clean).mean()
    err_after = np.abs(obs.image.astype(int) - clean).mean()
    assert err_after < 0.15 * err_before
    assert kinds(obs.image) == set()                     # düzeltilmiş görselde sorun kalmadı


def test_auto_fix_reports_but_does_not_sharpen_or_resize():
    obs = get_tool("auto_fix").run(cv2.GaussianBlur(chart_image(), (0, 0), 3), orientation=False)
    assert obs.data["changed"] is False and obs.data["not_fixed"] == ["blur"]
    assert "filter method=sharpen" in obs.text


# ---------- yön ----------

@needs_ocr
@pytest.mark.parametrize("flip,angle", q.FIXES, ids=[q.fix_call(*f) or "upright" for f in q.FIXES])
def test_orientation_all_eight_states(flip, angle):
    obs = get_tool("check_orientation").run(degrade(text_page(), flip, angle))
    assert (obs.data["flip"], obs.data["angle"]) == (flip, angle), obs.text
    assert obs.data["confidence"] == "high"
    if (flip, angle) == ("none", 0):
        assert obs.data["verdict"] == "upright" and "fix" not in obs.data
    else:
        assert obs.data["verdict"] == "fix" and obs.data["fix"] == q.fix_call(flip, angle)
        assert obs.data["fix"] in obs.text


@needs_ocr
def test_orientation_uncertain_without_text_or_with_symmetric_text():
    for img in (photo_image(), np.full((300, 400, 3), 255, np.uint8)):
        obs = get_tool("check_orientation").run(img)
        assert obs.data["verdict"] in ("no_text", "uncertain") and "uncertain" in obs.text
    # ters çevrildiğinde de geçerli okunan yazı: yanlış iddia yerine "belirsiz" ya da "dik"
    sym = text_page(["0 0 0 0 0", "8 8 8 8", "1 0 0 1", "O O O O"])
    for flip, angle in (("none", 0), ("none", 180), ("horizontal", 0)):
        d = get_tool("check_orientation").run(degrade(sym, flip, angle)).data
        assert d["verdict"] in ("no_text", "uncertain", "upright")


@needs_ocr
def test_orientation_single_line_is_not_enough():
    one = np.full((300, 700, 3), 255, np.uint8)
    cv2.putText(one, "Total", (250, 160), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 0), 2, cv2.LINE_AA)
    d = get_tool("check_orientation").run(cv2.flip(one, 1)).data
    assert d["verdict"] == "uncertain"                   # tek satır: ipucu verilir, karar verilmez


@needs_ocr
def test_diagnose_orientation_through_darkness_and_noise():
    bad = salt_pepper(cv2.convertScaleAbs(degrade(text_page(), "horizontal", 0), alpha=0.08), 0.03)
    obs = diagnose(bad)
    assert obs.data["problems"][0] == "orientation" and {"dark", "impulse_noise"} <= set(obs.data["problems"])
    assert obs.data["fixes"][0] == "rotate flip=horizontal"
    fixed = get_tool("auto_fix").run(bad)
    assert "rotate flip=horizontal" in fixed.data["steps"]
    after = get_tool("check_orientation").run(fixed.image).data
    assert after["verdict"] == "upright"


@needs_ocr
def test_tilt_reported_with_signed_angle():
    tilted = get_tool("rotate").run(text_page(), angle=12).image     # 12 derece saat yönü tersine eğik
    d = get_tool("check_orientation").run(tilted).data
    assert d["verdict"] == "upright" and abs(d["skew_deg"] - 12) < 2
    kv = dict(i.split("=") for i in d["fix"].split()[1:])
    assert abs(float(kv["angle"]) + 12) < 2                           # düzeltme: -12


# ---------- executor ----------

@pytest.mark.parametrize("name,params", [("diagnose", {"orientation": False}), ("diagnose", {}),
                                         ("check_orientation", {}), ("auto_fix", {})])
def test_tools_run_through_executor(name, params):
    img = chart_image()
    keep = img.copy()
    ex = ToolExecutor()
    errs, p = ex.validate(name, params)
    assert not errs
    obs = ex.execute(name, p, img)
    assert not obs.text.startswith("HATA"), obs.text
    assert np.array_equal(img, keep)
    spec = get_tool(name).spec()
    assert len(spec["description"]) < 600
