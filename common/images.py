"""Görsel yükleme/kaydetme/kodlama.

Konvansiyon: boru hattındaki tüm görseller OpenCV gibi BGR (veya tek kanallı
gri) uint8 np.ndarray'dir.
"""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Union

import cv2
import numpy as np

ImageInput = Union[np.ndarray, str, Path]


def load_image(path: str | Path) -> np.ndarray:
    # cv2.imread Windows'ta ASCII olmayan yollarda çalışmıyor -> imdecode
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Görsel okunamadı: {path}")
    return img


def to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if img.dtype == bool:
        return img.astype(np.uint8) * 255
    arr = img.astype(np.float64)
    if arr.size and arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def save_image(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", to_uint8(img))
    if not ok:
        raise ValueError(f"Görsel kodlanamadı: {path}")
    buf.tofile(str(path))


def resize_max_side(img: np.ndarray, max_side: int | None) -> np.ndarray:
    if not max_side:
        return img
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    scale = max_side / s
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def encode_image(img: ImageInput, max_side: int | None = 1568, fmt: str = "png") -> tuple[str, str]:
    """-> (media_type, base64 string)."""
    if not isinstance(img, np.ndarray):
        img = load_image(img)
    img = resize_max_side(to_uint8(img), max_side)
    fmt = fmt.lower().lstrip(".")
    ext, media = (".jpg", "image/jpeg") if fmt in ("jpg", "jpeg") else (".png", "image/png")
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError("Görsel kodlanamadı")
    return media, base64.standard_b64encode(buf.tobytes()).decode("ascii")
