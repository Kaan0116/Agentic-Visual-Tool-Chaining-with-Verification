"""OCR aracı ve verifier'ların doğrudan kullanacağı run_ocr() fonksiyonu.

Motor: RapidOCR (rapidocr_onnxruntime; Çince + İngilizce, sistem kurulumu gerektirmez).
Yedek: pytesseract (Tesseract sistemde kuruluysa). Motorlar ilk kullanımda bir kez yüklenir.
"""
from __future__ import annotations

import contextlib
import functools
import math
import os
import queue
import threading
from typing import Iterator, Optional

import cv2
import numpy as np

from common.types import Observation, Tool
from tools._cv import as_bgr, as_gray, box_props, clamp_box, enum, num
from tools._frame import coord_note, fbox

_lock = threading.Lock()  # tesseract yolu
LOCK_TIMEOUT_S = 60      # zaman aşımına uğramış bir çağrı motoru tutuyorsa sonsuza dek bekleme
# RapidOCR örneği thread-safe değil (çağrı argümanları motor durumunu değiştiriyor). Tek motor + tek kilit,
# paralel koşuda (agent.run --workers; araç + verifier OCR'ları) 60 sn'yi aşan bekleme ve "OCR engine busy"
# hatası veriyordu. Havuz: her çağrı bir motoru tek başına kullanır, en fazla POOL_SIZE motor yaratılır.
POOL_SIZE = max(1, min(4, (os.cpu_count() or 2) // 2))
# Her motorun onnxruntime iş parçacığı sayısı. Varsayılan (tüm çekirdekler) havuzla çarpılınca işlemciyi boğuyordu:
# 2 süreç x 4 motor x 16 iş parçacığı, %100 CPU, ajan koşusu ~8 dk -> ~25 dk.
OCR_THREADS = max(1, (os.cpu_count() or 2) // (2 * POOL_SIZE))
_pool: "queue.LifoQueue" = queue.LifoQueue()
_pool_lock = threading.Lock()
_pool_made = 0
MAX_OCR_PIXELS = 12_000_000
MAX_OCR_SIDE = 8000


@functools.lru_cache(maxsize=1)
def available_engines() -> list[str]:
    """Kurulu motorlar (bir kez hesaplanır; tesseract denetimi alt süreç başlatır)."""
    out = []
    try:
        import rapidocr_onnxruntime  # noqa: F401
        out.append("rapidocr")
    except ImportError:
        pass
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        out.append("tesseract")
    except Exception:  # noqa: BLE001 - paket veya ikili dosya yok
        pass
    return out


_make_lock = threading.Lock()


def _new_rapid_engine():
    """RapidOCR'ı OCR_THREADS iş parçacıklı onnxruntime oturumlarıyla kur (kütüphane bunu ayar olarak sunmuyor:
    oturum seçenekleri sınıfı kurulum süresince sarılır)."""
    from rapidocr_onnxruntime import RapidOCR
    try:
        import rapidocr_onnxruntime.utils as rutils
        base = rutils.SessionOptions
    except (ImportError, AttributeError):
        return RapidOCR()

    def limited_options():
        o = base()
        o.intra_op_num_threads = OCR_THREADS
        o.inter_op_num_threads = 1
        return o

    with _make_lock:
        rutils.SessionOptions = limited_options
        try:
            return RapidOCR()
        finally:
            rutils.SessionOptions = base


@contextlib.contextmanager
def _rapid_engine() -> Iterator:
    """Havuzdan bir RapidOCR motoru (yoksa ve sınır dolmadıysa yaratır); çağrı bitince havuza döner."""
    global _pool_made
    try:
        eng = _pool.get_nowait()
    except queue.Empty:
        with _pool_lock:
            make = _pool_made < POOL_SIZE
            if make:
                _pool_made += 1
        if make:
            try:
                eng = _new_rapid_engine()
            except Exception:
                with _pool_lock:
                    _pool_made -= 1
                raise
        else:
            try:
                eng = _pool.get(timeout=LOCK_TIMEOUT_S)
            except queue.Empty:
                raise RuntimeError(f"OCR engines busy for more than {LOCK_TIMEOUT_S}s") from None
    try:
        yield eng
    finally:
        _pool.put(eng)


def _ocr_rapid(img: np.ndarray) -> list[dict]:
    with _rapid_engine() as eng:
        return _ocr_rapid_with(eng, img)


def _ocr_rapid_with(eng, img: np.ndarray) -> list[dict]:
    bgr = as_bgr(img)
    # text_score: RapidOCR varsayılanı 0.5'in altını sessizce atar; filtrelemeyi min_conf ile biz yapıyoruz.
    # kwargs verilince motor durumu değişir, bu yüzden üç değer de her çağrıda açıkça verilir.
    res, _ = eng(bgr, box_thresh=0.5, unclip_ratio=1.6, text_score=0.1)
    lines = []
    for box, text, conf in res or []:
        pts = np.asarray(box, dtype=float)
        lines.append({"text": str(text), "conf": round(float(conf), 3),
                      "bbox": [int(pts[:, 0].min()), int(pts[:, 1].min()),
                               int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max()))]})
    h, w = bgr.shape[:2]
    if not lines and min(h, w) <= 160:
        # küçük, tek satırlık kesitlerde tespit modeli kutu bulamayabilir: tüm görseli tanımaya ver
        rec, _ = eng.text_recognizer([bgr])
        for text, conf in rec or []:
            if str(text).strip():
                lines.append({"text": str(text), "conf": round(float(conf), 3), "bbox": [0, 0, w, h],
                              "rec_only": True})
    return lines


@functools.lru_cache(maxsize=1)
def _tesseract_lang() -> str:
    """Kurulu dil verilerinden eng(+chi_sim). chi_sim çoğu kurulumda yok; olmayan dili istemek hata verir."""
    import pytesseract
    try:
        have = set(pytesseract.get_languages(config=""))
    except Exception:  # noqa: BLE001
        return "eng"
    langs = [l for l in ("eng", "chi_sim") if l in have]
    return "+".join(langs) or "eng"


def _ocr_tesseract(img: np.ndarray, lang: Optional[str] = None) -> list[dict]:
    import pytesseract
    d = pytesseract.image_to_data(as_gray(img), lang=lang or _tesseract_lang(),
                                  output_type=pytesseract.Output.DICT)
    groups: dict[tuple, list[int]] = {}
    for i, word in enumerate(d["text"]):
        if word.strip() and float(d["conf"][i]) >= 0:
            groups.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(i)
    lines = []
    for idx in groups.values():
        x1 = min(d["left"][i] for i in idx)
        y1 = min(d["top"][i] for i in idx)
        x2 = max(d["left"][i] + d["width"][i] for i in idx)
        y2 = max(d["top"][i] + d["height"][i] for i in idx)
        lines.append({"text": " ".join(d["text"][i] for i in idx),
                      "conf": round(float(np.mean([float(d["conf"][i]) for i in idx])) / 100, 3),
                      "bbox": [x1, y1, x2, y2]})
    return lines


def _drop_overlaps(lines: list[dict], max_cover: float = 0.4) -> list[dict]:
    """Daha güvenli bir kutunun büyük kısmıyla örtüşen kutuyu at (dedektör bazen aynı metni
    parça parça iki kez bulur: '2024' + '4')."""
    kept: list[dict] = []
    for l in sorted(lines, key=lambda l: -l["conf"]):
        x1, y1, x2, y2 = l["bbox"]
        area = max(1, (x2 - x1) * (y2 - y1))
        covered = False
        for k in kept:
            ix = max(0, min(x2, k["bbox"][2]) - max(x1, k["bbox"][0]))
            iy = max(0, min(y2, k["bbox"][3]) - max(y1, k["bbox"][1]))
            if ix * iy / area > max_cover:
                covered = True
                break
        if not covered:
            kept.append(l)
    return kept


def _reading_order(lines: list[dict]) -> list[dict]:
    """Yukarıdan aşağı, aynı satırdakiler soldan sağa. Her kutuya satır numarası ("row") eklenir."""
    if not lines:
        return lines
    hs = [l["bbox"][3] - l["bbox"][1] for l in lines]
    tol = max(4.0, float(np.median(hs)) * 0.5)
    rows: list[list[dict]] = []
    for l in sorted(lines, key=lambda l: (l["bbox"][1] + l["bbox"][3]) / 2):
        cy = (l["bbox"][1] + l["bbox"][3]) / 2
        if rows and abs(cy - np.mean([(r["bbox"][1] + r["bbox"][3]) / 2 for r in rows[-1]])) <= tol:
            rows[-1].append(l)
        else:
            rows.append([l])
    out = []
    for i, row in enumerate(rows):
        for l in sorted(row, key=lambda l: l["bbox"][0]):
            l["row"] = i
            out.append(l)
    return out


def join_lines(lines: list[dict]) -> str:
    """Aynı satırdaki kutuları boşlukla, satırları yeni satırla birleştir."""
    rows: dict[int, list[str]] = {}
    for l in lines:
        rows.setdefault(l.get("row", len(rows)), []).append(l["text"])
    return "\n".join(" ".join(t) for _, t in sorted(rows.items()))


def run_ocr(image: np.ndarray, engine: str = "auto", upscale: float = 1.0,
            min_conf: float = 0.0) -> list[dict]:
    """Görseldeki metin satırları, okuma sırasında: [{"text", "conf" (0-1), "bbox": [x1,y1,x2,y2]}].

    bbox'lar verilen görselin piksel koordinatlarındadır (upscale geri alınır).
    Çok küçük görseller (kısa kenar < 48 px) otomatik büyütülür. Büyütme MAX_OCR_PIXELS / MAX_OCR_SIDE ile
    sınırlıdır (8000 px'lik kırpımda upscale=4 ya da 2x5000'lik ince şerit dakikalar sürmesin).
    """
    img = image
    h, w = img.shape[:2]
    scale = float(upscale)
    if min(h, w) * scale < 48:
        scale = 48 / min(h, w)
    scale = min(scale, math.sqrt(MAX_OCR_PIXELS / max(1, w * h)), MAX_OCR_SIDE / max(w, h))
    if scale != 1.0:
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                         interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    if engine == "auto":
        engs = available_engines()
        if not engs:
            raise RuntimeError("no OCR engine installed: pip install rapidocr_onnxruntime")
        engine = engs[0]
    if engine == "rapidocr":
        lines = _ocr_rapid(img)  # motor havuzu (her çağrı kendi motorunu kullanır)
    else:
        if not _lock.acquire(timeout=LOCK_TIMEOUT_S):
            raise RuntimeError(f"OCR engine busy for more than {LOCK_TIMEOUT_S}s (a previous call may have timed out)")
        try:
            lines = _ocr_tesseract(img)
        finally:
            _lock.release()
    if scale != 1.0:
        for l in lines:
            l["bbox"] = [int(round(v / scale)) for v in l["bbox"]]
    return _reading_order(_drop_overlaps([l for l in lines if l["conf"] >= min_conf]))


class OCR(Tool):
    name = "ocr"
    description = ("Read text (English and Chinese) with an OCR engine. Returns each text line with a confidence "
                   "0-1 and its pixel box, in reading order. Optionally restrict to a box x1,y1,x2,y2. Tips: crop + "
                   "resize (2-3x) small text first; flip mirrored text with rotate first; low confidence (<0.8) "
                   "means the reading is uncertain. Does not change the working image.")
    description_norm1000 = ("Read text (English and Chinese) with an OCR engine. Returns each text line with a "
                            "confidence 0-1 and its box (0-1000 coordinates relative to the image), in reading "
                            "order. Optionally restrict to a box x1,y1,x2,y2 (0-1000 relative). Tips: crop + resize "
                            "(2-3x) small text first; flip mirrored text with rotate first; low confidence (<0.8) "
                            "means the reading is uncertain. Does not change the working image.")
    output_frames = {"region": "box", "lines[].bbox": "box"}
    params_schema = {
        "type": "object",
        "properties": {
            **box_props("optional region: "),
            "upscale": num("enlarge the region by this factor before reading", 1, 4, 1),
            "min_conf": num("drop lines below this confidence", 0, 1, 0.3),
            "engine": enum("OCR engine", ["auto", "rapidocr", "tesseract"], "auto"),
        },
    }

    def run(self, image: np.ndarray, x1: Optional[float] = None, y1: Optional[float] = None,
            x2: Optional[float] = None, y2: Optional[float] = None, upscale: float = 1.0,
            min_conf: float = 0.3, engine: str = "auto") -> Observation:
        h, w = image.shape[:2]
        region, notes = None, []
        if any(v is not None for v in (x1, y1, x2, y2)):
            region, notes = clamp_box(x1 or 0, y1 or 0, w if x2 is None else x2, h if y2 is None else y2, w, h,
                                      min_size=2)
            img = image[region[1]:region[3], region[0]:region[2]]
        else:
            img = image
        lines = run_ocr(img, engine=engine, upscale=upscale, min_conf=min_conf)
        if region:
            for l in lines:
                l["bbox"] = [l["bbox"][0] + region[0], l["bbox"][1] + region[1],
                             l["bbox"][2] + region[0], l["bbox"][3] + region[1]]
        where = f" in region {fbox(region)}" if region else ""
        if not lines:
            text = (f"No text found{where} (min_conf={min_conf:g}). Try cropping closer, resize 2-3x, enhance "
                    f"contrast, or lower min_conf.")
        else:
            shown = "; ".join(f"{l['text']!r} ({l['conf']:.2f}) at {fbox(l['bbox'])}" for l in lines[:25])
            more = f"; ... +{len(lines) - 25} more lines" if len(lines) > 25 else ""
            text = f"OCR found {len(lines)} line(s){where}{coord_note()}: {shown}{more}."
        if notes:
            text += " Note: " + "; ".join(notes) + "."
        data = {"n_lines": len(lines), "full_text": join_lines(lines),
                "region": list(region) if region else None, "lines": lines}
        return Observation(text=text, image=None, data=data)
