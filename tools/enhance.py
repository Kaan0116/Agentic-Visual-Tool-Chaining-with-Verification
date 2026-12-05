"""Renk dönüşümü ve görüntü iyileştirme: convert_color, enhance, filter."""
from __future__ import annotations

import cv2
import numpy as np

from common.types import Observation, Tool
from tools._cv import as_bgr, as_gray, enum, num, odd, size_str

_CHANNELS = {
    "hsv_h": (cv2.COLOR_BGR2HSV, 0), "hsv_s": (cv2.COLOR_BGR2HSV, 1), "hsv_v": (cv2.COLOR_BGR2HSV, 2),
    "lab_l": (cv2.COLOR_BGR2LAB, 0), "lab_a": (cv2.COLOR_BGR2LAB, 1), "lab_b": (cv2.COLOR_BGR2LAB, 2),
}


class ConvertColor(Tool):
    name = "convert_color"
    description = ("Convert color space. 'gray' = grayscale; 'invert' = negative (dark text on light <-> light on dark); "
                   "'hsv_h'/'hsv_s'/'hsv_v' = hue/saturation/brightness channel; 'lab_l'/'lab_a'/'lab_b' = "
                   "lightness / green-red / blue-yellow channel. Saturation or a/b channels separate colored "
                   "objects from gray background before thresholding.")
    params_schema = {
        "type": "object",
        "properties": {"mode": enum("target representation", ["gray", "invert", *_CHANNELS], "gray")},
        "required": ["mode"],
    }

    def run(self, image: np.ndarray, mode: str = "gray") -> Observation:
        if mode == "gray":
            out = as_gray(image)
        elif mode == "invert":
            out = cv2.bitwise_not(image)
        else:
            code, ch = _CHANNELS[mode]
            out = cv2.cvtColor(as_bgr(image), code)[:, :, ch]
            out = np.ascontiguousarray(out)
        return Observation(text=f"Converted to {mode} ({size_str(out)}; values {int(out.min())}-{int(out.max())}, "
                                f"mean {float(out.mean()):.0f}).",
                           image=out, data={"mode": mode, "mean": round(float(out.mean()), 1)})


def _apply_on_lightness(image: np.ndarray, fn) -> np.ndarray:
    """Renkli görselde işlemi yalnızca LAB L kanalına uygula (renkler bozulmasın)."""
    if image.ndim == 2:
        return fn(image)
    lab = cv2.cvtColor(as_bgr(image), cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = fn(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


class Enhance(Tool):
    name = "enhance"
    description = ("Adjust brightness/contrast. 'linear': out = alpha*in + beta (alpha>1 more contrast, beta>0 brighter); "
                   "'gamma': gamma<1 brightens shadows, >1 darkens; 'equalize': global histogram equalization; "
                   "'clahe': local adaptive equalization (best for faint/low-contrast text or uneven lighting).")
    params_schema = {
        "type": "object",
        "properties": {
            "method": enum("enhancement method", ["linear", "gamma", "equalize", "clahe"], "clahe"),
            "alpha": num("linear: contrast gain", 0.1, 5, 1.5),
            "beta": num("linear: brightness offset", -255, 255, 0),
            "gamma": num("gamma: exponent", 0.1, 5, 0.7),
            "clip_limit": num("clahe: contrast limit", 0.5, 20, 2.0),
            "tile": num("clahe: grid size in tiles", 2, 32, 8, integer=True),
        },
        "required": ["method"],
    }

    def run(self, image: np.ndarray, method: str = "clahe", alpha: float = 1.5, beta: float = 0,
            gamma: float = 0.7, clip_limit: float = 2.0, tile: int = 8) -> Observation:
        if method == "linear":
            out = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
            desc = f"linear alpha={alpha:g}, beta={beta:g}"
        elif method == "gamma":
            lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255, 0, 255).astype(np.uint8)
            out = cv2.LUT(image, lut)
            desc = f"gamma={gamma:g}"
        elif method == "equalize":
            out = _apply_on_lightness(image, cv2.equalizeHist)
            desc = "histogram equalization"
        else:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(int(tile), int(tile)))
            out = _apply_on_lightness(image, clahe.apply)
            desc = f"CLAHE clip={clip_limit:g}, tile={tile}"
        g_in, g_out = as_gray(image), as_gray(out)
        return Observation(text=f"Enhanced ({desc}): mean {g_in.mean():.0f}->{g_out.mean():.0f}, "
                                f"std {g_in.std():.0f}->{g_out.std():.0f}.",
                           image=out, data={"method": method, "mean": round(float(g_out.mean()), 1),
                                            "std": round(float(g_out.std()), 1)})


class Filter(Tool):
    name = "filter"
    description = ("Smooth, denoise or sharpen. 'gaussian'/'median' blur (median removes salt-and-pepper noise, "
                   "e.g. snow); 'bilateral' smooths but keeps edges; 'nlmeans' strong denoising (slow on big images); "
                   "'sharpen' unsharp mask to crisp blurry text/edges (strength = amount).")
    params_schema = {
        "type": "object",
        "properties": {
            "method": enum("filter type", ["gaussian", "median", "bilateral", "nlmeans", "sharpen"], "gaussian"),
            "ksize": num("kernel size in pixels (odd; made odd automatically)", 1, 51, 5, integer=True),
            "strength": num("sharpen amount, or nlmeans/bilateral strength", 0.1, 30, 1.0),
        },
        "required": ["method"],
    }

    def run(self, image: np.ndarray, method: str = "gaussian", ksize: int = 5, strength: float = 1.0) -> Observation:
        k = odd(ksize)
        if method == "gaussian":
            out = cv2.GaussianBlur(image, (k, k), 0)
        elif method == "median":
            out = cv2.medianBlur(image, k)
        elif method == "bilateral":
            sigma = 25 * strength
            out = cv2.bilateralFilter(image, k, sigma, sigma)
        elif method == "nlmeans":
            h = 7 * strength
            if image.ndim == 2:
                out = cv2.fastNlMeansDenoising(image, None, h, 7, 21)
            else:
                out = cv2.fastNlMeansDenoisingColored(as_bgr(image), None, h, h, 7, 21)
        else:  # sharpen (unsharp mask)
            blur = cv2.GaussianBlur(image, (k, k), 0)
            out = cv2.addWeighted(image, 1 + strength, blur, -strength, 0)
        return Observation(text=f"Applied {method} filter (ksize={k}, strength={strength:g}) -> {size_str(out)}.",
                           image=out, data={"method": method, "ksize": k})
