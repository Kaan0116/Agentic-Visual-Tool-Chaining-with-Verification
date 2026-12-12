"""Araçların ortak yardımcıları. `_` ile başladığı için registry bu modülü taramaz."""
from __future__ import annotations

import unicodedata
from typing import Optional

import cv2
import numpy as np

# Annotasyon renkleri (BGR)
COLORS = {
    "red": (0, 0, 255), "green": (0, 200, 0), "blue": (255, 0, 0), "yellow": (0, 255, 255),
    "cyan": (255, 255, 0), "magenta": (255, 0, 255), "white": (255, 255, 255), "black": (0, 0, 0),
    "orange": (0, 140, 255),
}

# İsimli renk -> HSV aralıkları (OpenCV: H 0-179, S/V 0-255). Kırmızı H'de iki uca yayılır.
HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 70, 50), (10, 255, 255)), ((170, 70, 50), (179, 255, 255))],
    "orange": [((11, 70, 50), (24, 255, 255))],
    "yellow": [((25, 70, 50), (34, 255, 255))],
    "green": [((35, 50, 40), (85, 255, 255))],
    "cyan": [((86, 50, 40), (99, 255, 255))],
    "blue": [((100, 70, 40), (130, 255, 255))],
    "purple": [((131, 50, 40), (155, 255, 255))],
    "pink": [((156, 40, 80), (169, 255, 255))],
    "brown": [((5, 80, 20), (20, 255, 160))],
    "white": [((0, 0, 200), (179, 40, 255))],
    "black": [((0, 0, 0), (179, 255, 50))],
    "gray": [((0, 0, 51), (179, 40, 199))],
}

MAX_SIDE = 8000  # resize çıktısı için üst sınır (bellek)


def as_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def as_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def is_binary(img: np.ndarray) -> bool:
    """Tek kanallı ve yalnızca 0/255 değerli mi? Tüm pikseller denetlenir (örnekleme kenar yumuşatmalı
    pikselleri kaçırıp gri bir görseli maske sanıyordu)."""
    if img.ndim != 2 or img.dtype != np.uint8:
        return False
    return int(np.count_nonzero((img != 0) & (img != 255))) == 0


def _border_white_fraction(mask: np.ndarray) -> float:
    b = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return float((b > 0).mean())


def ensure_binary(img: np.ndarray) -> tuple[np.ndarray, Optional[str]]:
    """İkili (0/255 tek kanal) görsel döndür; nesneler beyaz (ön plan). Gerekirse açıklama notu da döner.

    Zaten ikili bir görsel, beyaz çoğunluktaysa VE kenarları da çoğunlukla beyazsa (beyaz arka plan üzerinde
    siyah nesneler, ör. gri görsele çevrilmiş siyah-beyaz çizim) ters çevrilir. Kenar şartı, görüntünün
    ortasını kaplayan tek büyük nesneyi ters çevirmeyi önler."""
    if is_binary(img):
        if float((img > 0).mean()) > 0.5 and _border_white_fraction(img) > 0.5:
            return cv2.bitwise_not(img), ("input looked like dark objects on a white background, inverted so "
                                          "the objects are foreground")
        return img, None
    gray = as_gray(img)
    t, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = float((out > 0).mean())
    note = f"input was not binary, auto-thresholded with Otsu (t={t:.0f})"
    if fg > 0.5:  # nesneler genelde arka plandan azdır -> ters çevir
        out = cv2.bitwise_not(out)
        note += ", inverted so the minority region is foreground"
    return out, note


def odd(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int,
              min_size: int = 1) -> tuple[tuple[int, int, int, int], list[str]]:
    """Kutuyu görsel sınırlarına sıkıştır. -> ((x1,y1,x2,y2) int, notlar). Boşsa ValueError."""
    notes = []
    if x1 > x2:
        x1, x2 = x2, x1
        notes.append("swapped x1/x2")
    if y1 > y2:
        y1, y2 = y2, y1
        notes.append("swapped y1/y2")
    cx1, cy1 = int(round(max(0, min(x1, w)))), int(round(max(0, min(y1, h))))
    cx2, cy2 = int(round(max(0, min(x2, w)))), int(round(max(0, min(y2, h))))
    if (cx1, cy1, cx2, cy2) != (round(x1), round(y1), round(x2), round(y2)):
        notes.append(f"box clamped to image bounds {w}x{h}")
    if cx2 - cx1 < min_size or cy2 - cy1 < min_size:
        from tools._frame import current, fbox
        fr = current()
        where = ("use 0-1000 coordinates relative to the image the tool runs on" if fr is not None and fr.norm
                 else "use pixel coordinates of the image the tool runs on")
        raise ValueError(f"box {fbox([x1, y1, x2, y2])} is empty or outside the {w}x{h} image; {where}")
    return (cx1, cy1, cx2, cy2), notes


def size_str(img: np.ndarray) -> str:
    return f"{img.shape[1]}x{img.shape[0]}"


def bbox_of(x: int, y: int, w: int, h: int) -> list[int]:
    return [int(x), int(y), int(x + w), int(y + h)]


def area_summary(areas: list[float]) -> str:
    if not areas:
        return "no regions"
    a = np.asarray(areas, dtype=float)
    return f"area {a.min():.0f}-{a.max():.0f} px (median {np.median(a):.0f})"


def put_label(img: np.ndarray, text: str, org: tuple[int, int], color=(0, 0, 255)) -> None:
    scale = max(0.35, min(img.shape[:2]) / 900)
    thick = max(1, int(round(scale * 2)))
    x, y = int(org[0]), int(max(org[1], 10))
    # OpenCV'nin Hershey fontu yalnızca ASCII çizer; diğer karakterler "?" olurdu. Aksanları at, kalanı "*".
    text = "".join(ch if ch.isascii() else ("*" if not unicodedata.combining(ch) else "")
                   for ch in unicodedata.normalize("NFKD", str(text)))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def line_thickness(img: np.ndarray) -> int:
    return max(1, int(round(min(img.shape[:2]) / 400)))


def fg_fraction(mask: np.ndarray) -> float:
    return float((mask > 0).mean()) if mask.size else 0.0


# params_schema parçaları
def num(desc: str, minimum=None, maximum=None, default=None, integer: bool = False, frame=None) -> dict:
    """frame: koordinat ekseni ("x" | "y" | "len"; bkz. tools/_frame.py). norm1000 çerçevesinde bu parametre
    planner'dan 0-1000 göreli gelir ve araç çalışmadan önce piksele çevrilir."""
    d = {"type": "integer" if integer else "number", "description": desc}
    if frame is not None:
        d["frame"] = frame
    if minimum is not None:
        d["minimum"] = minimum
    if maximum is not None:
        d["maximum"] = maximum
    if default is not None:
        d["default"] = default
    return d


def enum(desc: str, values: list, default=None) -> dict:
    d = {"type": "string", "enum": list(values), "description": desc}
    if default is not None:
        d["default"] = default
    return d


def boolean(desc: str, default: bool) -> dict:
    return {"type": "boolean", "description": desc, "default": default}


def box_props(desc_prefix: str = "") -> dict:
    p = desc_prefix
    # minimum yok: sınır dışı değerler hata yerine araç içinde sıkıştırılır (clamp_box)
    return {
        "x1": num(f"{p}left edge, pixels", frame="x"),
        "y1": num(f"{p}top edge, pixels", frame="y"),
        "x2": num(f"{p}right edge (exclusive), pixels", frame="x"),
        "y2": num(f"{p}bottom edge (exclusive), pixels", frame="y"),
    }
