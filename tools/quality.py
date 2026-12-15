"""Görsel kalite teşhisi: diagnose, check_orientation, auto_fix.

Planner bozulmayı gözle fark etmek zorunda kalmasın diye ölçülmüş olgular verir: parlaklık/pozlama, kontrast,
tuz-biber ve gren gürültüsü, bulanıklık, çözünürlük ve yön (dik / 90-180-270 dönük / aynalı). Her sorun için
mevcut araçlarla (enhance, filter, resize, rotate) uygulanacak çağrı da yazılır.

Yön kanıtı: metin dedektörü bir kez çalışır; bulunan satır kesitleri 8 dihedral düzeltme altında yeniden
TANINIR (aynı kutu, farklı yön). Bir satır yalnızca bir yönde belirgin biçimde daha iyi okunuyorsa oy verir.
Tüm görselin 8 kez OCR'lanıp güvenlerin toplanması grafiklerde ayırt edici değildi (simetrik rakamlar her
yönde yüksek güvenle okunuyor); satır içi karşılaştırma + marj bu yüzden.
"""
from __future__ import annotations

import math
import re
from typing import Optional

import cv2
import numpy as np

from common.types import Observation, Tool
from tools._cv import as_bgr, as_gray, boolean, odd, size_str

# ---------------------------------------------------------------- yön (orientation)

# Düzeltme = rotate aracının parametreleri: önce flip, sonra saat yönü tersine açı.
FIXES: list[tuple[str, int]] = [("none", 0), ("none", 90), ("none", 180), ("none", 270),
                                ("horizontal", 0), ("horizontal", 90), ("horizontal", 180), ("horizontal", 270)]

ORIENT_MAX_SIDE = 1280   # dedektör için küçültme sınırı
ORIENT_MIN_SIDE = 480    # küçük görseller büyütülür (dedektör küçük yazıyı kaçırır)
ORIENT_MAX_LINES = 24    # yeniden tanınacak en fazla satır
ORIENT_MAX_ASPECT = 10   # satır kesitinin en fazla en/boy oranı
SKEW_MIN_DEG = 4.0       # bundan küçük eğiklik bildirilmez
SKEW_MAX_SPREAD = 6.0    # satır açıları bu kadar tutarlıysa (çeyrekler arası, derece)
_WORD = re.compile(r"[A-Za-z]{3,}|[一-鿿]{2,}")
_ALNUM = re.compile(r"[A-Za-z0-9一-鿿]")


def apply_fix(img: np.ndarray, flip: str, angle: int) -> np.ndarray:
    """rotate aracıyla aynı sıra: önce çevir, sonra saat yönü tersine döndür."""
    out = img
    if flip == "horizontal":
        out = cv2.flip(out, 1)
    elif flip == "vertical":
        out = cv2.flip(out, 0)
    k = (int(angle) // 90) % 4
    if k:
        out = np.rot90(out, k)
    return np.ascontiguousarray(out)


def fix_call(flip: str, angle: int) -> str:
    """Düzeltmeyi planner'ın aynen kullanacağı rotate çağrısı olarak yaz."""
    # horizontal + 180 = vertical flip (daha okunur)
    if flip == "horizontal" and angle == 180:
        return "rotate flip=vertical"
    parts = []
    if flip != "none":
        parts.append(f"flip={flip}")
    if angle:
        parts.append(f"angle={angle}")
    return "rotate " + " ".join(parts) if parts else ""


def fix_label(flip: str, angle: int) -> str:
    if flip == "none":
        return "upright" if angle == 0 else f"rotated (needs {angle} deg counter-clockwise)"
    if angle == 0:
        return "mirrored left-right"
    if angle == 180:
        return "mirrored top-bottom (upside down and mirrored)"
    return f"mirrored and rotated (needs horizontal flip, then {angle} deg counter-clockwise)"


def _crop_quad(img: np.ndarray, pts: np.ndarray, pad: float = 0.08) -> Optional[np.ndarray]:
    """Dedektör dörtgenini düzleştirerek kes (hafif pay ile)."""
    pts = np.asarray(pts, dtype=np.float32)
    w = max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3]))
    h = max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2]))
    if w < 4 or h < 4:
        return None
    c = pts.mean(axis=0)
    p = float(min(w, h)) * pad
    ex = (pts[1] - pts[0]) / max(1e-6, np.linalg.norm(pts[1] - pts[0]))
    ey = (pts[3] - pts[0]) / max(1e-6, np.linalg.norm(pts[3] - pts[0]))
    src = np.float32([c - ex * (w / 2 + p) - ey * (h / 2 + p), c + ex * (w / 2 + p) - ey * (h / 2 + p),
                      c + ex * (w / 2 + p) + ey * (h / 2 + p), c - ex * (w / 2 + p) + ey * (h / 2 + p)])
    W, H = int(round(w + 2 * p)), int(round(h + 2 * p))
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _prep_for_orientation(img: np.ndarray, max_side: int = ORIENT_MAX_SIDE) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = 1.0
    if max(h, w) > max_side:
        s = max_side / max(h, w)
    elif min(h, w) < ORIENT_MIN_SIDE:
        s = min(4.0, ORIENT_MIN_SIDE / min(h, w), max_side / max(h, w))
    if abs(s - 1.0) > 1e-3:
        img = cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return img, s


def _box_dims(b: np.ndarray) -> tuple[float, float]:
    w = max(np.linalg.norm(b[0] - b[1]), np.linalg.norm(b[2] - b[3]))
    h = max(np.linalg.norm(b[0] - b[3]), np.linalg.norm(b[1] - b[2]))
    return float(w), float(h)


def _line_votes(eng, img: np.ndarray, max_lines: int = ORIENT_MAX_LINES) -> tuple[list[dict], dict]:
    """Her satır için 4 aday düzeltme altındaki tanıma sonuçları. -> (satırlar, dedektör özeti)"""
    det = eng.text_detector
    det.postprocess_op.box_thresh = 0.5   # ocr aracıyla aynı durum (motor paylaşılıyor)
    det.postprocess_op.unclip_ratio = 1.6
    boxes, _ = det(img)
    info = {"n_boxes": 0, "text_height": None, "skew": None}
    if boxes is None or len(boxes) == 0:
        return [], info
    info["n_boxes"] = len(boxes)
    cands, heights, skews = [], [], []
    for b in boxes:
        b = np.asarray(b, dtype=np.float32)
        w, h = _box_dims(b)
        short, long_ = min(w, h), max(w, h)
        heights.append(short)
        if long_ / max(short, 1e-6) >= 3:
            v = (b[1] - b[0]) if w >= h else (b[3] - b[0])
            a = math.degrees(math.atan2(-float(v[1]), float(v[0])))  # görsel açı, saat yönü tersi pozitif
            skews.append((a + 45) % 90 - 45)
        if short < 8 or long_ / short < 1.5:
            continue  # kare kutu: satır yönü belirsiz, tek karakter/kısa sayı zayıf kanıt
        cands.append((long_ * short, b, h > w))
    info["text_height"] = float(np.median(heights))
    if len(skews) >= 3:
        med = float(np.median(skews))
        spread = float(np.percentile(skews, 75) - np.percentile(skews, 25))
        info["skew"] = {"angle": med, "spread": spread, "n": len(skews)}
    cands.sort(key=lambda c: -c[0])
    cands = cands[:max_lines]
    patches, meta = [], []
    for _, b, vertical in cands:
        q = _crop_quad(img, b)
        if q is None:
            continue
        # çok uzun satırın ortasından bir parça yeter (tanıma süresi genişlikle artar)
        if vertical and q.shape[0] > ORIENT_MAX_ASPECT * q.shape[1]:
            n = int(ORIENT_MAX_ASPECT * q.shape[1])
            y0 = (q.shape[0] - n) // 2
            q = q[y0:y0 + n]
        elif not vertical and q.shape[1] > ORIENT_MAX_ASPECT * q.shape[0]:
            n = int(ORIENT_MAX_ASPECT * q.shape[0])
            x0 = (q.shape[1] - n) // 2
            q = q[:, x0:x0 + n]
        opts = []
        for i, (flip, angle) in enumerate(FIXES):
            if (angle in (90, 270)) != vertical:
                continue  # bu düzeltmede satır yatay olmaz
            opts.append(i)
            patches.append(apply_fix(q, flip, angle))
        meta.append({"box": b, "vertical": vertical, "opts": opts})
    if not patches:
        return [], info
    rec, _ = eng.text_recognizer(patches)
    lines, k = [], 0
    for m in meta:
        res = {}
        for i in m["opts"]:
            text, conf = rec[k]
            k += 1
            res[i] = (str(text), float(conf))
        lines.append({"vertical": m["vertical"], "res": res})
    return lines, info


def _n_chars(text: str) -> int:
    return len(_ALNUM.findall(text))


# Karar eşikleri (dev + sentetik ölçümle ayarlandı; bkz. tests/test_quality.py ve rapor)
VOTE_MIN_CONF = 0.55     # kazanan okumanın en düşük güveni
VOTE_MIN_MARGIN = 0.15   # kazanan ile ikinci yön arasındaki güven farkı
VOTE_MIN_CHARS = 2


def _tally(lines: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
    votes, counts, samples = np.zeros(len(FIXES)), np.zeros(len(FIXES), int), {}
    for ln in lines:
        ranked = sorted(ln["res"].items(), key=lambda kv: -kv[1][1])
        (bi, (btext, bconf)), (_, (_, sconf)) = ranked[0], ranked[1]
        n = _n_chars(btext)
        margin = bconf - sconf
        if bconf < VOTE_MIN_CONF or margin < VOTE_MIN_MARGIN or n < VOTE_MIN_CHARS:
            continue
        votes[bi] += margin * min(n, 12) * (1.5 if _WORD.search(btext) else 1.0)
        counts[bi] += 1
        samples.setdefault(bi, []).append(btext)
    return votes, counts, samples


def _decide(lines: list[dict], info: dict) -> dict:
    """Oyları karara çevir. verdict: upright | fix | uncertain | no_text."""
    votes, counts, samples = _tally(lines)
    out = {"n_text_boxes": info.get("n_boxes", 0), "n_lines": len(lines), "n_voting": int(counts.sum()),
           "votes": {(fix_call(*FIXES[i]) or "upright"): round(float(v), 1) for i, v in enumerate(votes) if v > 0}}
    total = float(votes.sum())
    if total <= 0:
        out.update(verdict="no_text" if not lines else "uncertain", confidence="none",
                   reason="no text lines found" if not lines else
                   "text found, but no line reads clearly better in one orientation")
        return out
    best = int(np.argmax(votes))
    share = float(votes[best] / total)
    out.update(flip=FIXES[best][0], angle=FIXES[best][1], share=round(share, 2), n_agree=int(counts[best]),
               weight=round(float(votes[best]), 1), sample=samples.get(best, [])[:3])
    out["confidence"] = _confidence(float(votes[best]), int(counts[best]), share)
    if out["confidence"] == "low":
        out["verdict"], out["reason"] = "uncertain", "too few text lines agree"
    else:
        out["verdict"] = "upright" if best == 0 else "fix"
    return out


def _confidence(weight: float, n_agree: int, share: float) -> str:
    if n_agree >= 3 and share >= 0.75 and weight >= 6:
        return "high"
    if n_agree >= 2 and share >= 0.7 and weight >= 3:
        return "medium"
    return "low"


def dominant_skew(gray: np.ndarray) -> Optional[float]:
    """Kenar yönlerinin (mod 90) baskın açısı, derece (saat yönü tersi pozitif). Çizgileri/eksenleri olan eğik
    grafiklerde belirgindir; baskın bir yön yoksa ya da eğiklik küçükse None."""
    h, w = gray.shape
    f = min(1.0, 800 / max(h, w))
    g = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
    if min(g.shape) < 32:
        return None
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    m = mag > max(1e-3, float(np.percentile(mag, 90)))
    if int(m.sum()) < 200:
        return None
    ang = (np.degrees(np.arctan2(-gy[m], gx[m])) + 45) % 90 - 45
    hist, edges = np.histogram(ang, bins=90, range=(-45, 45), weights=mag[m])
    k = int(np.argmax(hist))
    lo, hi = max(0, k - 1), min(90, k + 2)
    share = float(hist[lo:hi].sum() / max(1e-6, hist.sum()))
    centre = float((hist[lo:hi] * (edges[lo:hi] + 0.5)).sum() / max(1e-6, hist[lo:hi].sum()))
    if share < 0.15 or abs(centre) < SKEW_MIN_DEG or abs(centre) > 40:
        return None
    return centre


def _rotate_free(img: np.ndarray, angle: float) -> np.ndarray:
    """Serbest açıyla döndür (tuval büyür, kenar rengi görselin kenar medyanı)."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    border = np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]), axis=0)
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=tuple(float(v) for v in np.atleast_1d(border)))


def _scan(eng, images: list[np.ndarray], max_side: int) -> tuple[list[dict], dict, float]:
    lines, info, scale = [], {"n_boxes": 0, "text_height": None, "skew": None}, 1.0
    for v in images:
        img, sc = _prep_for_orientation(as_bgr(v), max_side)
        ls, inf = _line_votes(eng, img)
        lines += ls
        if inf["n_boxes"] >= info["n_boxes"]:
            info, scale = inf, sc
    return lines, info, scale


def orientation_evidence(image: np.ndarray, variants: Optional[list[np.ndarray]] = None) -> dict:
    """Yön kanıtı. image ve (varsa) aynı geometrideki temizlenmiş kopyalar ayrı ayrı taranır, oylar toplanır.

    -> {"verdict": upright|fix|uncertain|no_text, "confidence", "flip", "angle", "votes", "skew_deg", ...}
    Karar çıkmazsa iki ek deneme: (1) baskın kenar yönü eğikse görsel düzeltilip yeniden taranır (eğik
    görselde dedektör satır bulamıyor), (2) büyük görsel daha yüksek çözünürlükte taranır (küçük yazı).
    """
    from tools.ocr import _rapid_engine, available_engines
    if "rapidocr" not in available_engines():
        return {"verdict": "uncertain", "confidence": "none", "reason": "OCR engine not installed",
                "n_lines": 0, "votes": {}}
    images = [image] + list(variants or [])
    pre_skew = ds = None
    with _rapid_engine() as eng:
        lines, info, scale = _scan(eng, images, ORIENT_MAX_SIDE)
        out = _decide(lines, info)
        if out["verdict"] in ("uncertain", "no_text"):
            ds = dominant_skew(as_gray(image))
            if ds is not None and not info.get("skew"):
                l2, i2, s2 = _scan(eng, [_rotate_free(as_bgr(v), -ds) for v in images], ORIENT_MAX_SIDE)
                o2 = _decide(l2, i2)
                if o2["verdict"] in ("upright", "fix"):
                    out, info, scale, pre_skew = o2, i2, s2, ds
            if out["verdict"] in ("uncertain", "no_text") and max(image.shape[:2]) > 1.3 * ORIENT_MAX_SIDE:
                l2, i2, s2 = _scan(eng, images, 2 * ORIENT_MAX_SIDE)
                o2 = _decide(lines + l2, i2)
                if o2["verdict"] in ("upright", "fix") or o2["n_lines"] > out["n_lines"]:
                    out, info, scale = o2, i2, s2
    if info.get("text_height"):
        out["text_height_px"] = round(info["text_height"] / scale, 1)
    sk = info.get("skew")
    if pre_skew is not None:
        resid = sk["angle"] if sk and sk["spread"] <= SKEW_MAX_SPREAD else 0.0
        out["skew_deg"] = round(pre_skew + resid, 1)
    elif sk and abs(sk["angle"]) >= SKEW_MIN_DEG and sk["spread"] <= SKEW_MAX_SPREAD:
        out["skew_deg"] = round(sk["angle"], 1)
    elif out["verdict"] in ("uncertain", "no_text") and ds is not None:
        out["skew_deg"] = round(ds, 1)   # yazıdan karar yok ama kenarlar belirgin biçimde eğik
    return out


# ---------------------------------------------------------------- fotometri (parlaklık, gürültü, bulanıklık)

ANALYSIS_MAX_PIXELS = 4_000_000  # gürültü/keskinlik tam çözünürlükte ölçülür; çok büyük görselde orta kesit


def _analysis_view(gray: np.ndarray) -> np.ndarray:
    """Gürültü ve keskinlik ölçümü için görünüm. Küçültme gürültüyü ve bulanıklığı sileceği için yeniden
    örnekleme yok: çok büyük görselde ortadan kesit alınır."""
    h, w = gray.shape
    if h * w <= ANALYSIS_MAX_PIXELS:
        return gray
    f = math.sqrt(ANALYSIS_MAX_PIXELS / (h * w))
    ch, cw = int(h * f), int(w * f)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return gray[y0:y0 + ch, x0:x0 + cw]


def _block_median(mask: np.ndarray, grid: int = 4) -> float:
    """Maskenin grid x grid bloklardaki oranlarının medyanı: gürültü her yerde olur, desen/yazı yerel kalır."""
    h, w = mask.shape
    vals = []
    for i in range(grid):
        for j in range(grid):
            b = mask[i * h // grid:(i + 1) * h // grid, j * w // grid:(j + 1) * w // grid]
            if b.size:
                vals.append(float(b.mean()))
    return float(np.median(vals)) if vals else 0.0


def impulse_noise(gray: np.ndarray) -> dict:
    """Tuz-biber ölçümü. iso: 8 komşusunun hepsinden belirgin farklı (yalıtık) piksel oranı (blok medyanı);
    res: 3x3 medyandan sapması büyük piksel oranı (yoğun gürültüde yalıtıklık bozulur, bu ölçü kalır)."""
    g = _analysis_view(gray)
    if min(g.shape) < 8:
        return {"iso": 0.0, "res": 0.0, "salt": 0.0, "pepper": 0.0}
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    nmax = cv2.dilate(g, k)
    nmin = cv2.erode(g, k)
    gi = g.astype(np.int16)
    salt = (gi - nmax.astype(np.int16)) > 40
    pepper = (nmin.astype(np.int16) - gi) > 40
    med = cv2.medianBlur(g, 3)
    res = np.abs(gi - med.astype(np.int16)) > 60
    return {"iso": _block_median(salt | pepper), "res": _block_median(res),
            "salt": float(salt.mean()), "pepper": float(pepper.mean())}


def despeckle(image: np.ndarray) -> np.ndarray:
    """Seçici medyan: yalnızca yalıtık uç pikseller (tek başına ya da yalıtık bir çift) 3x3 medyanla değişir.
    Düz medyan filtre ince/soluk yazıyı da siler (chart_46, chart_49'da etiketler kayboluyordu); bu filtre
    çizgi ve harf vuruşlarına dokunmaz: vuruş pikselinin en az iki benzer komşusu vardır, çizgi ucunun tek
    benzer komşusu ise yalıtık değildir."""
    g = as_gray(image)
    gi = g.astype(np.int16)
    h, w = g.shape
    similar = np.zeros((h, w), np.uint8)
    pad = cv2.copyMakeBorder(g, 1, 1, 1, 1, cv2.BORDER_REPLICATE).astype(np.int16)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            similar += (np.abs(pad[dy:dy + h, dx:dx + w] - gi) <= 30).astype(np.uint8)
    one = (similar == 1).astype(np.uint8)
    ring = np.ones((3, 3), np.uint8)
    ring[1, 1] = 0
    pair = (one > 0) & (cv2.dilate(one, ring) > 0)      # tek benzer komşusu da yalıtık: gürültü çifti
    med = cv2.medianBlur(image, 3)
    mask = ((similar == 0) | pair) & (np.abs(gi - as_gray(med).astype(np.int16)) > 40)
    out = image.copy()
    out[mask] = med[mask]
    return out


def grain_sigma(gray: np.ndarray) -> float:
    """Gauss benzeri gren için gürültü standart sapması (Immerkaer çekirdeği, sağlam MAD kestirimi).
    Düz bölgesi olan görsellerde doku ve kenarlardan etkilenmez; tümüyle dokulu fotoğrafta yüksek çıkar."""
    g = _analysis_view(gray).astype(np.float32)
    if min(g.shape) < 8:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    lap = cv2.filter2D(g, -1, k)
    # blok bazında MAD, düşük yüzdelik: en düz bloklar gürültü tabanını verir
    h, w = lap.shape
    bs = max(16, min(h, w) // 12)
    est = []
    for y in range(0, h - bs + 1, bs):
        for x in range(0, w - bs + 1, bs):
            b = lap[y:y + bs, x:x + bs]
            est.append(float(np.median(np.abs(b))) / 0.6745 / 6.0)
    if not est:
        return float(np.median(np.abs(lap))) / 0.6745 / 6.0
    return float(np.percentile(est, 25))


def edge_sharpness(gray: np.ndarray, min_contrast: float = 40.0) -> dict:
    """Kenar dikliği: gradyan / yerel kontrast. Keskin basamak ~0.5, Gauss bulanıklığı sigma s için ~0.4/s.
    İçerikten bağımsızdır (Laplace varyansı az kenarlı keskin görselde de düşük çıkar)."""
    g = gray
    if min(g.shape) < 16:
        return {"sharpness": None, "edge_fraction": 0.0, "lap_var": 0.0}
    f = g.astype(np.float32)
    gx = (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / 2
    gy = (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / 2
    mag = np.sqrt(gx * gx + gy * gy)
    k = np.ones((9, 9), np.uint8)
    contrast = cv2.dilate(g, k).astype(np.float32) - cv2.erode(g, k).astype(np.float32)
    m = contrast >= min_contrast
    m[:2] = m[-2:] = False
    m[:, :2] = m[:, -2:] = False
    lap_var = float(cv2.Laplacian(f, cv2.CV_32F).var())
    n = int(m.sum())
    if n < 200:
        return {"sharpness": None, "edge_fraction": n / m.size, "lap_var": lap_var}
    r = mag[m] / contrast[m]
    return {"sharpness": float(np.percentile(r, 95)), "edge_fraction": n / m.size, "lap_var": lap_var}


def glare_metrics(gray: np.ndarray) -> dict:
    """Parlama/aşırı pozlama: kırpılmış (>=250) bölge + onu çevreleyen geniş, yumuşak parlaklık rampası.
    Beyaz zeminli grafikte beyaz alan keskin kenarla biter (rampa yok); parlamada yavaşça söner."""
    h, w = gray.shape
    f = min(1.0, math.sqrt(250_000 / (h * w)))
    g = cv2.resize(gray, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else gray
    if min(g.shape) < 24:
        return {"clip": float((g >= 250).mean()), "ramp": 0.0, "soft_edge": 0.0}
    b = cv2.blur(g.astype(np.float32), (5, 5))
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3) / 8
    mag = np.sqrt(gx * gx + gy * gy)
    lmin = cv2.erode(g, np.ones((21, 21), np.uint8))
    ramp = (b >= 200) & (b < 250) & (mag >= 0.4) & (lmin >= 170)
    clip = g >= 250
    edge = cv2.dilate(clip.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~clip
    soft = float((ramp & edge).sum()) / max(1, int(edge.sum()))
    return {"clip": float(clip.mean()), "ramp": float(ramp.mean()), "soft_edge": soft}


VIEW_MAX_SIDE = 1568  # planner'ın gördüğü en büyük kenar: bulanıklık bu ölçekte değerlendirilir


def percentile_stretch(image: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """[lo, hi] aralığını [0, 255]'e doğrusal ger (auto_fix ve yön analizi için)."""
    a = 255.0 / max(1.0, hi - lo)
    return cv2.convertScaleAbs(image, alpha=a, beta=-a * lo)


def photometry(image: np.ndarray) -> dict:
    """Ham ölçümler (karar eşikleri find_problems içinde)."""
    gray = as_gray(image)
    h, w = gray.shape
    small = gray
    if h * w > 1_000_000:  # histogram için küçültme yeterli
        f = math.sqrt(1_000_000 / (h * w))
        small = cv2.resize(gray, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    imp = impulse_noise(gray)
    noisy = imp["iso"] >= IMPULSE_MIN_ISO or imp["res"] >= IMPULSE_HEAVY_RES
    heavy = imp["res"] >= IMPULSE_HEAVY_RES
    den = gray if not noisy else cv2.medianBlur(gray, 5) if heavy else despeckle(gray)
    # tuz-biber uç değerleri yüzdelikleri bozar: gürültülüyse aralık temizlenmiş görselden
    lo, p1, p50, p99, hi = (float(v) for v in np.percentile(_analysis_view(den) if noisy else small,
                                                             [0.2, 1, 50, 99, 99.8]))
    # bulanıklık: planner'ın göreceği ölçekte, kontrast eşiği görselin kendi aralığına göre
    view = den
    if max(h, w) > VIEW_MAX_SIDE:
        f = VIEW_MAX_SIDE / max(h, w)
        view = cv2.resize(den, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    rng = max(1.0, hi - lo)
    sharp = edge_sharpness(view, min_contrast=max(4.0, 0.16 * rng))
    gl = glare_metrics(gray)
    return {"width": w, "height": h, "mean": float(small.mean()), "std": float(small.std()),
            "lo": lo, "p1": p1, "p50": p50, "p99": p99, "hi": hi,
            "dark_clip": float((small <= 5).mean()), "bright_clip": gl["clip"],
            "glare_ramp": gl["ramp"], "glare_soft_edge": gl["soft_edge"],
            "impulse_iso": imp["iso"], "impulse_res": imp["res"], "salt": imp["salt"], "pepper": imp["pepper"],
            "grain_sigma": grain_sigma(_analysis_view(den)), "sharpness": sharp["sharpness"],
            "edge_fraction": sharp["edge_fraction"], "lap_var": sharp["lap_var"]}


# ---------------------------------------------------------------- sorun listesi

# Eşikler dev bölmesi + sentetik bozulmalarla ayarlandı (ölçümler raporda).
DARK_GAIN = 1.6          # 99.8. yüzdelik 235'e çıkmak için bu kadar kazanç gerekiyorsa "karanlık"
LOW_CONTRAST_RANGE = 100  # hi - lo bunun altındaysa düşük kontrast
IMPULSE_MIN_ISO = 0.005  # yalıtık uç piksel oranı (blok medyanı); temiz dev görsellerinde en çok 0.0016
IMPULSE_HEAVY_RES = 0.10
GRAIN_MIN_SIGMA = 4.0
BLUR_MAX_SHARPNESS = 0.28   # altı: bulanık
SMALL_MIN_SIDE = 260
SMALL_TEXT_PX = 11.0        # planner ölçeğinde medyan satır yüksekliği


def find_problems(m: dict) -> list[dict]:
    """Ölçümlerden sorun listesi. Her sorun: kind, severity, detail (İngilizce), fix (araç çağrıları listesi),
    apply (auto_fix için iç işlem tanımı)."""
    out = []
    lo, hi = m["lo"], m["hi"]
    rng = hi - lo
    gain = 235.0 / max(1.0, hi)
    dark = gain >= DARK_GAIN and lo < 0.5 * hi   # en koyu ton da yüksekse sorun karanlık değil, dar aralık
    if dark:
        a = min(5.0, round(gain, 1))
        calls = [f"enhance method=linear alpha={a:g}"]
        if gain > 5.5:
            a2 = min(5.0, round(gain / 5.0, 1))
            calls.append(f"enhance method=linear alpha={a2:g}")
        out.append({"kind": "dark", "severity": "severe" if gain >= 4 else "moderate",
                    "detail": f"dark/underexposed: 99.8% of pixels are below {hi:.0f}/255 (mean {m['mean']:.0f})",
                    "fix": calls, "apply": {"op": "stretch", "lo": 0.0 if lo < 0.25 * hi else lo, "hi": hi}})
    elif rng < 3:
        out.append({"kind": "blank", "severity": "severe", "fix": [], "apply": {"op": "none"},
                    "detail": f"blank image: a single flat tone ({lo:.0f}/255), nothing to enhance"})
    elif rng < LOW_CONTRAST_RANGE:
        if lo >= 110:   # açık tonlu, soluk: gamma > 1 koyulaştırıp aralığı açar
            gam = min(5.0, max(1.3, math.log(40 / 255) / math.log(max(lo, 1) / 255)))
            calls = [f"enhance method=gamma gamma={gam:.1f}"]
        else:
            a = 235.0 / max(1.0, rng)
            beta = -a * lo + 10
            calls = ([f"enhance method=linear alpha={a:.1f} beta={beta:.0f}"] if a <= 5 and beta >= -255
                     else ["enhance method=equalize"])
        out.append({"kind": "low_contrast", "severity": "severe" if rng < 50 else "moderate",
                    "detail": f"low contrast: almost all pixels lie in {lo:.0f}-{hi:.0f} of 0-255",
                    "fix": calls, "apply": {"op": "stretch", "lo": lo, "hi": hi}})
    sh = m["sharpness"]
    blurred = sh is not None and sh < BLUR_MAX_SHARPNESS
    grainy = m["grain_sigma"] >= GRAIN_MIN_SIGMA
    # Beyaz zeminli grafik bulanık ya da grenliyse beyaz alanın kenarı da "yumuşak rampa" gibi görünür:
    # o durumda parlama iddia edilmez (sentetik ölçümde yanlış alarmın kaynağı buydu).
    if (0.04 <= m["bright_clip"] <= 0.60 and m["glare_ramp"] >= 0.08 and m["glare_soft_edge"] >= 0.40
            and not blurred and not grainy):
        out.append({"kind": "overexposed", "severity": "severe" if m["bright_clip"] >= 0.25 else "moderate",
                    "detail": f"overexposed/glare: {m['bright_clip'] * 100:.0f}% of pixels are clipped white with a "
                              f"soft washed-out halo around them",
                    "fix": ["enhance method=gamma gamma=2.5"], "apply": {"op": "gamma", "gamma": 2.5}})
    heavy = m["impulse_res"] >= IMPULSE_HEAVY_RES
    if m["impulse_iso"] >= IMPULSE_MIN_ISO or heavy:
        dens = max(m["impulse_iso"], m["impulse_res"])
        if heavy:
            calls, k = ["filter method=median ksize=5", "filter method=gaussian ksize=5"], 5
        else:   # ksize=5 küçük yazıyı siler (dev: chart_49); %10'a kadar 3 yeterli
            calls, k = ["filter method=median ksize=3"], 3
        kind = ("salt" if m["salt"] > 8 * max(m["pepper"], 1e-4) else
                "pepper" if m["pepper"] > 8 * max(m["salt"], 1e-4) else "salt-and-pepper")
        out.append({"kind": "impulse_noise", "severity": "severe" if heavy else "moderate",
                    "detail": f"{kind} noise: about {dens * 100:.0f}% of pixels are isolated "
                              f"{'white' if kind == 'salt' else 'black' if kind == 'pepper' else 'black/white'} dots"
                              if dens >= 0.01 else
                              f"{kind} noise: about {dens * 100:.1f}% of pixels are isolated dots",
                    "fix": calls, "apply": {"op": "median", "ksize": k, "smooth": heavy}})
    elif grainy:
        s = m["grain_sigma"]
        strength = min(3.0, max(1.0, round(s / 7.0, 1)))
        out.append({"kind": "grain", "severity": "severe" if s >= 15 else "moderate",
                    "detail": f"grain (Gaussian-like noise), sigma about {s:.0f} gray levels",
                    "fix": [f"filter method=nlmeans strength={strength:g}"],
                    "apply": {"op": "nlmeans", "strength": strength}})
    if blurred:
        est = 0.4 / max(sh, 0.02)
        out.append({"kind": "blur", "severity": "severe" if sh < 0.15 else "moderate",
                    "detail": f"blurred: the sharpest edges are spread over about {2 * est:.0f} px "
                              f"(edge steepness {sh:.2f}; sharp images are 0.35-0.6)",
                    "fix": ["filter method=sharpen ksize=5 strength=1.5"],
                    "apply": {"op": "sharpen", "ksize": 5, "strength": 1.5}})
    short = min(m["width"], m["height"])
    if short < SMALL_MIN_SIDE:
        sc = int(min(4, max(2, math.ceil(520 / short))))
        out.append({"kind": "small", "severity": "moderate",
                    "detail": f"small image ({m['width']}x{m['height']})",
                    "fix": [f"resize scale={sc}"], "apply": {"op": "resize", "scale": sc}})
    return out


def apply_ops(image: np.ndarray, problems: list[dict], kinds: Optional[set] = None) -> tuple[np.ndarray, list[str]]:
    """Sorunların iç düzeltmelerini sırayla uygula: gürültü -> pozlama/kontrast -> keskinlik -> boyut."""
    order = ["impulse_noise", "grain", "dark", "low_contrast", "overexposed", "blur", "small"]
    out, steps = image, []
    for kind in order:
        for p in problems:
            if p["kind"] != kind or (kinds is not None and kind not in kinds):
                continue
            ap = p["apply"]
            if ap["op"] == "median":
                if ap.get("smooth"):   # yoğun gürültü: tam medyan + hafif yumuşatma
                    out = cv2.GaussianBlur(cv2.medianBlur(out, odd(ap["ksize"])), (5, 5), 0)
                    steps.append(f"median filter ksize={ap['ksize']} + gaussian ksize=5")
                else:
                    out = despeckle(out)
                    steps.append("removed isolated noise dots (selective 3x3 median, thin text kept)")
            elif ap["op"] == "nlmeans":
                hh = 7 * ap["strength"]
                out = (cv2.fastNlMeansDenoising(out, None, hh, 7, 21) if out.ndim == 2 else
                       cv2.fastNlMeansDenoisingColored(as_bgr(out), None, hh, hh, 7, 21))
                steps.append(f"nlmeans denoise strength={ap['strength']:g}")
            elif ap["op"] == "stretch":
                out = percentile_stretch(out, ap["lo"], ap["hi"])
                steps.append(f"contrast stretch {ap['lo']:.0f}-{ap['hi']:.0f} -> 0-255")
            elif ap["op"] == "gamma":
                lut = np.clip(((np.arange(256) / 255.0) ** ap["gamma"]) * 255, 0, 255).astype(np.uint8)
                out = cv2.LUT(out, lut)
                steps.append(f"gamma {ap['gamma']:g}")
            elif ap["op"] == "sharpen":
                blur = cv2.GaussianBlur(out, (ap["ksize"], ap["ksize"]), 0)
                out = cv2.addWeighted(out, 1 + ap["strength"], blur, -ap["strength"], 0)
                steps.append(f"sharpen strength={ap['strength']:g}")
            elif ap["op"] == "resize":
                out = cv2.resize(out, None, fx=ap["scale"], fy=ap["scale"], interpolation=cv2.INTER_CUBIC)
                steps.append(f"resize x{ap['scale']}")
    return out, steps


def _orientation_inputs(image: np.ndarray, problems: list[dict]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Yön analizi için görseller: pozlaması düzeltilmiş kopya + (gürültü varsa) medyan filtreli kopya.
    Karanlık ya da gürültülü görselde dedektör yazıyı bulamıyor; ince soluk yazıda ise medyan yazıyı siliyor,
    bu yüzden iki kopya da taranır."""
    base, _ = apply_ops(image, problems, kinds={"dark", "low_contrast", "overexposed"})
    variants = []
    if any(p["kind"] == "impulse_noise" for p in problems):
        den, _ = apply_ops(image, problems, kinds={"impulse_noise"})
        den, _ = apply_ops(den, problems, kinds={"dark", "low_contrast", "overexposed"})
        variants.append(den)
    return base, variants


def orientation_problem(o: dict) -> Optional[dict]:
    """Yön kanıtından (varsa) sorun kaydı: yalnızca orta/yüksek güvenli düzeltme ya da tutarlı eğiklik."""
    fixed = o.get("verdict") == "fix"
    decided = o.get("verdict") in ("fix", "upright")
    skew = o.get("skew_deg")
    if not fixed and skew is None:
        return None
    flip, angle = (o["flip"], o["angle"]) if fixed else ("none", 0)
    total = float(angle)
    if skew is not None:
        total += skew if flip != "none" else -skew   # çevirme eğikliğin işaretini değiştirir
    total = round(total % 360, 1)
    if total > 180 and not float(total).is_integer():
        total = round(total - 360, 1)
    if flip == "horizontal" and angle == 180 and skew is None:
        call = "rotate flip=vertical"
    else:
        parts = ([f"flip={flip}"] if flip != "none" else []) + ([f"angle={total:g}"] if total else [])
        call = "rotate " + " ".join(parts)
    if fixed:
        detail = "orientation: " + fix_label(flip, angle)
        if skew is not None:
            detail += f", and tilted by about {abs(skew):.0f} deg"
        detail += (f" ({o['confidence']} confidence: {o['n_agree']} text lines read correctly only after this "
                   f"fix, e.g. {o['sample'][0]!r})")
    else:
        detail = f"orientation: tilted by about {abs(skew):.0f} deg (lines are not horizontal/vertical)"
        if not decided:
            detail += "; whether it is also turned by 90/180 or mirrored is uncertain, check by eye after levelling"
    return {"kind": "orientation", "severity": "severe" if fixed else "moderate", "detail": detail,
            "fix": [call], "apply": {"op": "rotate", "flip": flip, "angle": total},
            "confidence": o.get("confidence", "none") if decided else "tilt-only"}


def orientation_summary(o: dict) -> str:
    v = o.get("verdict")
    if v == "upright":
        return (f"upright, not mirrored ({o['confidence']} confidence: {o['n_agree']} text lines read correctly "
                f"as is)")
    if v == "fix":
        return fix_label(o["flip"], o["angle"]) + f" ({o['confidence']} confidence)"
    if v == "no_text":
        return "uncertain (no readable text to judge rotation or mirroring; judge by eye)"
    hint = ""
    if o.get("flip") is not None and (o["flip"], o["angle"]) != ("none", 0):
        hint = f"; weak hint from {o['n_agree']} line(s): {fix_call(o['flip'], o['angle'])}, not reliable"
    return f"uncertain ({o.get('reason', 'weak evidence')}{hint}; judge by eye)"


def run_diagnosis(image: np.ndarray, orientation: bool = True) -> tuple[list[dict], dict, Optional[dict]]:
    """-> (sorunlar, ölçümler, yön kanıtı)"""
    m = photometry(image)
    problems = find_problems(m)
    o = None
    if orientation:
        base, variants = _orientation_inputs(image, problems)
        o = orientation_evidence(base, variants)
        th = o.get("text_height_px")
        if th is not None and o.get("n_text_boxes", 0) >= 3:
            seen = th * min(1.0, VIEW_MAX_SIDE / max(m["width"], m["height"]))
            if seen < SMALL_TEXT_PX and not any(p["kind"] == "small" for p in problems):
                sc = int(min(4, max(2, math.ceil(22 / max(seen, 1)))))
                problems.append({"kind": "small_text", "severity": "moderate",
                                 "detail": f"small text: a typical text line is only about {seen:.0f} px high as "
                                           f"you see it (crop the part you need first, then enlarge)",
                                 "fix": [f"resize scale={sc}"], "apply": {"op": "none"}})
        op = orientation_problem(o)
        if op:
            problems.insert(0, op)
    return problems, m, o


_ROUND = {"mean": 1, "std": 1, "lo": 0, "p1": 0, "p50": 0, "p99": 0, "hi": 0, "dark_clip": 3, "bright_clip": 3,
          "glare_ramp": 3, "glare_soft_edge": 2, "impulse_iso": 4, "impulse_res": 4, "salt": 4, "pepper": 4,
          "grain_sigma": 1, "sharpness": 3, "edge_fraction": 3, "lap_var": 0}


def _public(problems: list[dict]) -> list[dict]:
    return [{k: v for k, v in p.items() if k != "apply"} for p in problems]


def _orientation_data(o: Optional[dict]) -> Optional[dict]:
    if o is None:
        return None
    keep = ("verdict", "confidence", "flip", "angle", "n_agree", "share", "n_lines", "n_voting", "votes",
            "skew_deg", "text_height_px", "reason", "sample")
    d = {k: o[k] for k in keep if k in o}
    if o.get("verdict") == "fix":
        d["fix"] = fix_call(o["flip"], o["angle"])
    return d


# ---------------------------------------------------------------- araçlar

class Diagnose(Tool):
    name = "diagnose"
    description = ("Measure image quality BEFORE reading anything: exposure (dark / overexposed), contrast, "
                   "salt-and-pepper noise and grain, blur, size, and orientation (upright / rotated 90-180-270 / "
                   "mirrored, judged by re-reading the text lines in every orientation). Returns the problems "
                   "found, each with the exact tool call that fixes it. Orientation is reported only when the "
                   "evidence is clear, otherwise 'uncertain'. Does not change the working image.")
    params_schema = {
        "type": "object",
        "properties": {"orientation": boolean("also check rotation/mirroring using the text in the image "
                                              "(about 1-3 s; set false for images without text)", True)},
    }

    def run(self, image: np.ndarray, orientation: bool = True) -> Observation:
        problems, m, o = run_diagnosis(image, orientation=orientation)
        size = f"{m['width']}x{m['height']}"
        if problems:
            items = "; ".join(f"({i}) {p['detail']}" + (f" -> {' then '.join(p['fix'])}" if p["fix"] else "")
                              for i, p in enumerate(problems, 1))
            text = f"Image {size}: {len(problems)} problem(s). {items}."
        else:
            text = f"Image {size}: no quality problem measured."
        kinds = {p["kind"] for p in problems}
        if o is not None and "orientation" not in kinds:
            text += f" Orientation: {orientation_summary(o)}."
        elif o is not None and o.get("verdict") == "upright":
            text += f" Rotation by 90/180/270 and mirroring: none ({o['confidence']} confidence)."
        ok = [n for n, ks in (("exposure", {"dark", "overexposed"}), ("contrast", {"low_contrast", "dark"}),
                              ("noise", {"impulse_noise", "grain"}), ("sharpness", {"blur"})) if not ks & kinds]
        if ok and problems:
            text += f" OK: {', '.join(ok)}."
        if m["sharpness"] is None:
            text += " Sharpness not measurable (no strong edges)."
        fixes = [c for p in problems for c in p["fix"]]
        data = {"n_problems": len(problems), "problems": [p["kind"] for p in problems], "fixes": fixes,
                "size": [m["width"], m["height"]], "orientation": _orientation_data(o),
                "details": _public(problems),
                "metrics": {k: (None if v is None else round(v, _ROUND[k])) for k, v in m.items() if k in _ROUND}}
        return Observation(text=text, image=None, data=data)


class CheckOrientation(Tool):
    name = "check_orientation"
    description = ("Decide whether the image is upright, rotated by 90/180/270 degrees or mirrored, by re-reading "
                   "each detected text line in all orientations and voting. Returns the exact rotate call that "
                   "fixes it and a confidence, or 'uncertain' when there is too little readable text (it never "
                   "guesses). Use it after a rotate/flip to confirm the result. Does not change the working image.")
    params_schema = {"type": "object", "properties": {}}

    def run(self, image: np.ndarray) -> Observation:
        problems = find_problems(photometry(image))
        base, variants = _orientation_inputs(image, problems)
        o = orientation_evidence(base, variants)
        op = orientation_problem(o)
        if op:
            text = f"{op['detail'][0].upper()}{op['detail'][1:]} -> {op['fix'][0]}."
        else:
            text = f"Orientation: {orientation_summary(o)}."
        if o.get("votes"):
            text += " Votes (weighted text lines): " + ", ".join(f"{k}: {v:g}" for k, v in o["votes"].items()) + "."
        data = _orientation_data(o) or {}
        if op:
            data["fix"] = op["fix"][0]
        return Observation(text=text, image=None, data=data)


class AutoFix(Tool):
    name = "auto_fix"
    description = ("Clean the image in one step: runs the same measurements as diagnose and applies only the fixes "
                   "that are clearly needed, in a safe order (remove salt-and-pepper noise, correct dark or "
                   "low-contrast exposure, tone down glare, then rotate/un-mirror when the text evidence is "
                   "confident). Returns the cleaned image and the list of steps applied; if nothing is clearly "
                   "wrong the image is returned unchanged. Blur and small size are reported but not changed.")
    params_schema = {
        "type": "object",
        "properties": {"orientation": boolean("also fix rotation/mirroring when the text evidence is confident",
                                              True)},
    }
    AUTO_KINDS = {"impulse_noise", "dark", "low_contrast", "overexposed"}

    def run(self, image: np.ndarray, orientation: bool = True) -> Observation:
        problems, m, o = run_diagnosis(image, orientation=orientation)
        out, steps = apply_ops(image, problems, kinds=self.AUTO_KINDS)
        rotated = False
        for p in problems:
            if p["kind"] == "orientation" and p.get("confidence") in ("high", "medium"):
                ap = p["apply"]
                from tools.geometry import Rotate
                out = Rotate().run(out, angle=ap["angle"], flip=ap["flip"]).image
                steps.append(p["fix"][0])
                rotated = True
        # uygulanmayanlar: bulanıklık/boyut ve yalnızca eğiklik bilinen (yönü belirsiz) görsel
        left = [p for p in problems if p["kind"] not in self.AUTO_KINDS
                and not (p["kind"] == "orientation" and rotated)]
        if steps:
            text = f"Applied {len(steps)} fix(es): " + "; ".join(steps) + f" -> {size_str(out)}."
        else:
            text = "Nothing clearly wrong was measured; image left unchanged."
        if left:
            text += " Not fixed automatically: " + "; ".join(
                p["detail"] + (f" -> {' then '.join(p['fix'])}" if p["fix"] else "") for p in left) + "."
        if o is not None and not any(p["kind"] == "orientation" for p in problems):
            text += f" Orientation: {orientation_summary(o)}."
        data = {"n_steps": len(steps), "steps": steps, "changed": bool(steps),
                "size": [out.shape[1], out.shape[0]], "not_fixed": [p["kind"] for p in left],
                "orientation": _orientation_data(o)}
        return Observation(text=text, image=out if steps else image.copy(), data=data)
