"""Geometrik araçlar: crop, resize, rotate (+flip)."""
from __future__ import annotations

import cv2
import numpy as np

from common.types import Observation, Tool
from tools._cv import MAX_SIDE, box_props, boolean, clamp_box, enum, num, size_str
from tools._frame import coord_note, fbox


class Crop(Tool):
    name = "crop"
    description = ("Crop a rectangular region (pixel box x1,y1,x2,y2 of the image the tool runs on). "
                   "Use it to focus on small text, one chart panel, an axis/legend, or a sub-area to count.")
    description_norm1000 = ("Crop a rectangular region (box x1,y1,x2,y2 in 0-1000 coordinates relative to the image "
                            "the tool runs on). Use it to focus on small text, one chart panel, an axis/legend, or a "
                            "sub-area to count.")
    output_frames = {"bbox": "box"}
    params_schema = {
        "type": "object",
        "properties": {**box_props(),
                       "padding": num("extra margin added on every side, pixels", 0, 2000, 0, integer=True,
                                      frame="len")},
        "required": ["x1", "y1", "x2", "y2"],
    }

    def run(self, image: np.ndarray, x1, y1, x2, y2, padding: int = 0) -> Observation:
        h, w = image.shape[:2]
        x1, x2 = min(x1, x2), max(x1, x2)  # padding'den önce sırala, yoksa ters kutu küçülür
        y1, y2 = min(y1, y2), max(y1, y2)
        (bx1, by1, bx2, by2), notes = clamp_box(x1 - padding, y1 - padding, x2 + padding, y2 + padding,
                                                 w, h, min_size=2)
        out = image[by1:by2, bx1:bx2].copy()
        text = f"Cropped box {fbox([bx1, by1, bx2, by2])}{coord_note()} of the {w}x{h} image -> {size_str(out)}."
        if notes:
            text += " Note: " + "; ".join(notes) + "."
        return Observation(text=text, image=out,
                           data={"bbox": [bx1, by1, bx2, by2], "input_size": [w, h],
                                 "size": [out.shape[1], out.shape[0]]})


_INTERP = {"cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST,
           "lanczos": cv2.INTER_LANCZOS4, "area": cv2.INTER_AREA}


class Resize(Tool):
    name = "resize"
    description = ("Scale the image by a factor (zoom). Upscale (2-4x) small or blurry text before OCR; "
                   "downscale (<1) very large images to speed up later steps.")
    params_schema = {
        "type": "object",
        "properties": {
            "scale": num("scale factor; >1 enlarges, <1 shrinks", 0.05, 8, 2),
            "interpolation": enum("resampling method (cubic is good for text upscaling)",
                                  list(_INTERP), "cubic"),
        },
        "required": ["scale"],
    }

    def run(self, image: np.ndarray, scale: float = 2.0, interpolation: str = "cubic") -> Observation:
        h, w = image.shape[:2]
        note = ""
        if max(h, w) * scale > MAX_SIDE:
            scale = MAX_SIDE / max(h, w)
            note = f" Note: scale reduced to {scale:.2f} (max side {MAX_SIDE}px)."
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        interp = _INTERP.get(interpolation, cv2.INTER_CUBIC)
        if scale < 1 and interpolation == "cubic":
            interp = cv2.INTER_AREA  # küçültmede cubic yerine area daha temiz
        out = cv2.resize(image, (nw, nh), interpolation=interp)
        return Observation(text=f"Resized {w}x{h} -> {nw}x{nh} (x{scale:.2f}).{note}", image=out,
                           data={"scale": round(scale, 4), "size": [nw, nh], "input_size": [w, h]})


class Rotate(Tool):
    name = "rotate"
    description = ("Rotate by an angle (degrees, counter-clockwise positive) and/or flip. "
                   "Use flip='horizontal' for left-right mirrored text, 'vertical' for upside-down mirroring; "
                   "angle 90/180/270 for sideways or upside-down images (e.g. rotated axis labels). "
                   "Flip is applied before rotation.")
    params_schema = {
        "type": "object",
        "properties": {
            "angle": num("rotation in degrees, counter-clockwise positive", -360, 360, 0),
            "flip": enum("mirror the image before rotating", ["none", "horizontal", "vertical", "both"], "none"),
            "expand": boolean("grow the canvas so nothing is cut off (arbitrary angles only)", True),
        },
    }

    def run(self, image: np.ndarray, angle: float = 0, flip: str = "none", expand: bool = True) -> Observation:
        out = image
        flip_code = {"horizontal": 1, "vertical": 0, "both": -1}.get(flip)
        if flip_code is not None:
            out = cv2.flip(out, flip_code)
        a = float(angle) % 360
        if a != 0:
            if abs(a - round(a / 90) * 90) < 1e-6:
                k = int(round(a / 90)) % 4
                out = np.ascontiguousarray(np.rot90(out, k))  # np.rot90 de saat yönü tersi
            else:
                h, w = out.shape[:2]
                m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
                nw, nh = w, h
                if expand:
                    cos, sin = abs(m[0, 0]), abs(m[0, 1])
                    nw, nh = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
                    m[0, 2] += nw / 2 - w / 2
                    m[1, 2] += nh / 2 - h / 2
                border = (255,) * (out.shape[2] if out.ndim == 3 else 1)
                out = cv2.warpAffine(out, m, (nw, nh), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)
        if flip_code is None and a == 0:
            raise ValueError("nothing to do: set a non-zero angle and/or flip")
        parts = []
        if flip_code is not None:
            parts.append(f"flipped {flip}")
        if a != 0:
            parts.append(f"rotated {angle:g} deg counter-clockwise")
        return Observation(text=f"{', '.join(parts).capitalize()} -> {size_str(out)}.", image=out,
                           data={"angle": float(angle), "flip": flip, "size": [out.shape[1], out.shape[0]]})
