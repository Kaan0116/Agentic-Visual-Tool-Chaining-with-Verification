"""Segmentasyon: threshold, color_mask, morphology, edge_detect."""
from __future__ import annotations

import cv2
import numpy as np

from common.types import Observation, Tool
from tools._cv import HSV_RANGES, as_bgr, as_gray, boolean, enum, fg_fraction, num, odd


class Threshold(Tool):
    name = "threshold"
    description = ("Binarize to a black/white mask (foreground = white 255). 'otsu' picks the level automatically; "
                   "'fixed' uses value; 'adaptive' handles uneven lighting (good for text). Set invert=true when "
                   "the objects/text are darker than the background, so they become white for counting/contours.")
    params_schema = {
        "type": "object",
        "properties": {
            "method": enum("thresholding method", ["otsu", "fixed", "adaptive"], "otsu"),
            "value": num("fixed: gray level 0-255", 0, 255, 127, integer=True),
            "block_size": num("adaptive: neighbourhood size in pixels (odd)", 3, 255, 31, integer=True),
            "c": num("adaptive: constant subtracted from the local mean", -50, 50, 5),
            "invert": boolean("make dark regions white instead of bright ones", False),
        },
        "required": ["method"],
    }

    def run(self, image: np.ndarray, method: str = "otsu", value: int = 127, block_size: int = 31,
            c: float = 5, invert: bool = False) -> Observation:
        gray = as_gray(image)
        typ = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        if method == "otsu":
            t, out = cv2.threshold(gray, 0, 255, typ + cv2.THRESH_OTSU)
            desc = f"Otsu level={t:.0f}"
        elif method == "fixed":
            t, out = cv2.threshold(gray, value, 255, typ)
            desc = f"fixed level={value}"
        else:
            b = max(3, odd(block_size))
            out = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, typ, b, c)
            t, desc = None, f"adaptive block={b}, c={c:g}"
        fg = fg_fraction(out)
        hint = ""
        if fg > 0.6:
            hint = " Foreground covers most of the image; if the objects are dark, retry with invert=true."
        return Observation(text=f"Binarized ({desc}{', inverted' if invert else ''}): white = {fg:.1%} of pixels.{hint}",
                           image=out, data={"level": None if t is None else round(float(t), 1),
                                            "foreground_fraction": round(fg, 4)})


class ColorMask(Tool):
    name = "color_mask"
    description = ("Select pixels of one color (HSV range). Give a named color, or custom HSV bounds "
                   "(OpenCV scale: H 0-179, S 0-255, V 0-255; custom bounds override the name). "
                   "output='mask' gives a white-on-black mask for counting/contours; 'masked' keeps the original "
                   "colors only inside the mask, to check visually what was selected.")
    params_schema = {
        "type": "object",
        "properties": {
            "color": enum("named color", list(HSV_RANGES), "red"),
            "h_min": num("custom hue lower bound", 0, 179, integer=True),
            "h_max": num("custom hue upper bound (if h_min > h_max the range wraps around red)", 0, 179, integer=True),
            "s_min": num("custom saturation lower bound", 0, 255, integer=True),
            "s_max": num("custom saturation upper bound", 0, 255, integer=True),
            "v_min": num("custom value lower bound", 0, 255, integer=True),
            "v_max": num("custom value upper bound", 0, 255, integer=True),
            "output": enum("what to return", ["mask", "masked"], "mask"),
        },
    }

    def run(self, image: np.ndarray, color: str = "red", h_min=None, h_max=None, s_min=None, s_max=None,
            v_min=None, v_max=None, output: str = "mask") -> Observation:
        bgr = as_bgr(image)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        custom = any(v is not None for v in (h_min, h_max, s_min, s_max, v_min, v_max))
        if custom:
            lo = (h_min if h_min is not None else 0, s_min if s_min is not None else 0,
                  v_min if v_min is not None else 0)
            hi = (h_max if h_max is not None else 179, s_max if s_max is not None else 255,
                  v_max if v_max is not None else 255)
            if lo[0] > hi[0]:  # kırmızı gibi H'de sarmal aralık
                ranges = [((lo[0], lo[1], lo[2]), (179, hi[1], hi[2])), ((0, lo[1], lo[2]), (hi[0], hi[1], hi[2]))]
            else:
                ranges = [(lo, hi)]
            label = f"custom HSV {lo}-{hi}"
        else:
            ranges = HSV_RANGES[color]
            label = color
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        fg = fg_fraction(mask)
        out = mask if output == "mask" else cv2.bitwise_and(bgr, bgr, mask=mask)
        hint = " Nothing selected; try another color or custom HSV bounds." if fg == 0 else ""
        return Observation(text=f"Color mask for {label}: {fg:.1%} of pixels selected.{hint}", image=out,
                           data={"color": label, "fraction": round(fg, 4),
                                 "ranges": [[list(map(int, lo)), list(map(int, hi))] for lo, hi in ranges]})


_MORPH = {"open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE, "erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE,
          "gradient": cv2.MORPH_GRADIENT, "tophat": cv2.MORPH_TOPHAT, "blackhat": cv2.MORPH_BLACKHAT}
_SHAPES = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}


class Morphology(Tool):
    name = "morphology"
    description = ("Morphological operation, usually on a binary mask. 'open' removes small specks, 'close' fills "
                   "small holes/gaps, 'erode' shrinks and separates touching objects, 'dilate' grows and joins them, "
                   "'gradient' outlines, 'tophat'/'blackhat' extract small bright/dark details.")
    params_schema = {
        "type": "object",
        "properties": {
            "op": enum("operation", list(_MORPH), "open"),
            "ksize": num("kernel size in pixels", 1, 101, 3, integer=True),
            "iterations": num("how many times to apply", 1, 20, 1, integer=True),
            "shape": enum("kernel shape", list(_SHAPES), "ellipse"),
        },
        "required": ["op"],
    }

    def run(self, image: np.ndarray, op: str = "open", ksize: int = 3, iterations: int = 1,
            shape: str = "ellipse") -> Observation:
        k = cv2.getStructuringElement(_SHAPES.get(shape, cv2.MORPH_ELLIPSE), (int(ksize), int(ksize)))
        out = cv2.morphologyEx(image, _MORPH[op], k, iterations=int(iterations))
        text = f"Applied {op} (kernel {shape} {ksize}x{ksize}, x{iterations})."
        data = {"op": op}
        if out.ndim == 2:
            before, after = fg_fraction(image if image.ndim == 2 else as_gray(image)), fg_fraction(out)
            text += f" Non-zero pixels {before:.1%} -> {after:.1%}."
            data["foreground_fraction"] = round(after, 4)
        return Observation(text=text, image=out, data=data)


class EdgeDetect(Tool):
    name = "edge_detect"
    description = ("Canny edge detection -> white edge map. Lower thresholds find more (weaker) edges. Useful for "
                   "object outlines, chart axes/bars, and as input to find_contours or detect_shapes.")
    params_schema = {
        "type": "object",
        "properties": {
            "low": num("lower hysteresis threshold", 0, 1000, 50),
            "high": num("upper hysteresis threshold", 0, 1000, 150),
            "blur": num("Gaussian pre-blur kernel size (0 = none)", 0, 31, 3, integer=True),
        },
    }

    def run(self, image: np.ndarray, low: float = 50, high: float = 150, blur: int = 3) -> Observation:
        gray = as_gray(image)
        if blur and blur > 1:
            k = odd(blur)
            gray = cv2.GaussianBlur(gray, (k, k), 0)
        if low > high:
            low, high = high, low
        out = cv2.Canny(gray, low, high)
        fg = fg_fraction(out)
        return Observation(text=f"Canny edges (low={low:g}, high={high:g}): edge pixels {fg:.2%}.", image=out,
                           data={"edge_fraction": round(fg, 5)})
