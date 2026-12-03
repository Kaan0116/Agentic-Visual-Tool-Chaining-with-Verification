"""experiments/coord_frames/run.py yardımcılarının testleri (API çağrısı yok)."""
import numpy as np
import pytest

from experiments.coord_frames.run import box_metrics, fit, to_original


def test_fit_respects_side_and_area():
    img = np.zeros((3000, 4000, 3), np.uint8)
    out = fit(img, 2576, 3.75e6)
    h, w = out.shape[:2]
    assert max(h, w) <= 2576 and h * w <= 3.75e6
    assert abs(w / h - 4 / 3) < 0.01
    assert fit(np.zeros((100, 200), np.uint8), 1568, float("inf")).shape == (100, 200)  # büyütme yok


def test_to_original_per_arm():
    W, H, w, h = 4000, 3000, 1568, 1176
    box = {"x1": 100, "y1": 50, "x2": 300, "y2": 150}
    assert to_original("A", box, W, H, w, h) == [100, 50, 300, 150]  # zaten orijinal
    assert to_original("D", box, W, H, w, h) == [100, 50, 300, 150]
    b = to_original("B", {"x1": 250, "y1": 500, "x2": 500, "y2": 1000}, W, H, w, h)
    assert b == [1000, 1500, 2000, 3000]
    c = to_original("C", box, W, H, w, h)
    assert c[0] == pytest.approx(100 * W / w) and c[3] == pytest.approx(150 * H / h)
    assert to_original("A", {"x1": 300, "y1": 150, "x2": 100, "y2": 50}, W, H, w, h) == [100, 50, 300, 150]


def test_box_metrics():
    m = box_metrics([0, 0, 10, 10], [0, 0, 10, 10], 100, 100)
    assert m["iou"] == 1 and m["cover"] == 1 and m["center"] == 0
    m = box_metrics([0, 0, 20, 10], [0, 0, 10, 10], 100, 100)
    assert m["iou"] == pytest.approx(0.5) and m["cover"] == 1 and m["area_ratio"] == 2
    m = box_metrics([50, 50, 60, 60], [0, 0, 10, 10], 100, 100)
    assert m["iou"] == 0 and m["cover"] == 0 and m["center"] == pytest.approx(50.0)


def test_crop_ok_needs_cover_and_tightness():
    from experiments.coord_frames.run import crop_ok
    assert crop_ok({"cover": 0.95, "area_ratio": 3})
    assert not crop_ok({"cover": 0.5, "area_ratio": 1})
    assert not crop_ok({"cover": 1.0, "area_ratio": 50})  # tüm görseli kapsayan kutu sayılmaz
