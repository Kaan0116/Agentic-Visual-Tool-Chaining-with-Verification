"""OCR verifier: aday cevaptaki metin görselde bağımsız olarak okunabiliyor mu?

Yöntem (AID401 planı, Kişi C madde 3):
  0. (v5) Görsel önce verifier'ın KENDİ teşhisiyle onarılır (verifiers/restore.py: karanlık, tuz-biber, 90/180
     dönme, ayna). Aşağıdaki adımlar onarılmış görselde çalışır; karar çıkmazsa orijinal görselde yeniden
     denenir (bkz. OCRVerifier._verify_views). Teşhis trace'e ve adaya bakmaz.
  1. Bölgeler: tüm görsel + ajanın trace'te kırptığı bölgeler (crop/resize adımları geri oynatılarak
     orijinal görsel koordinatına çevrilir).
  2. Dönüşümler: ajanın uyguladığı flip/rotate adımları ve sorudaki ipuçları ("mirrored", "upside
     down") orijinal görsele uygulanır; ayna yazı ancak böyle okunur.
  3. Her bölge iki farklı ön işlemeyle OCR'lanır: (a) büyütme + adaptive threshold, (b) CLAHE.
     Bunlar ajanın kendi okumasından bağımsızdır (ama birbirlerinden değil: aynı pikseller).
  3b. Bu okumalar adayı birebir bulamazsa LLM'e SORUYA göre bölge sorulur (aday cevap gösterilmez;
     ayrı ve loglanan çağrı, tag "verifier_ocr_region", config: verifiers.ocr.llm_region). Bölge kenar
     payıyla kesilip büyütülür ve aynı iki ön işlemeyle okunur. Koordinatlar, deneyde en iyi çıkan
     konvansiyonla istenir (experiments/coord_frames/FINDINGS.md).
  4. Karar (sırayla):
       - sorunun işaret ettiği bölgenin (LLM) okuması adayı BİREBİR,
         bütün kelime olarak içeriyorsa                                   -> ok=True
       - sayısal aday bölgede okunuyor ama bölgede başka sayılar da var     -> unverifiable (v5)
       - aday görselde birebir var ama o bölgede yok (yanlış satır?)      -> unverifiable
       - en az iki GÜVENLİ (>=0.8) okuma adaya benzeyen AYNI farklı
         metinde uyuşuyorsa (ör. "CALORIFS" yerine "CALORIES")             -> ok=False, suggested_answer
         (alternatif yalnızca benzer karakterlerde farklıysa, 0/O/D gibi   -> unverifiable, v5)
       - yakın ama birebir olmayan okuma (benzerlik >= eşik)             -> unverifiable
       - tek karakterlik cevap birebir bulunsa bile                       -> unverifiable
       - OCR adaya benzeyen hiçbir şey bulamadıysa                        -> unverifiable (ret değil)
     OCR, temiz kırpımlarda bile metinlerin ~%20'sini kaçırıyor ve bazen yanlış okuyor (ocr_7 plakası
     "MH02p.6980", güven 0.74). Bu yüzden "bulamadım" ya da düşük güvenli farklı okuma ret sebebi
     sayılmaz; yalnızca güvenli ve tutarlı bir alternatif varsa reddedilir.

Eşleşme: "birebir" yalnızca BÜTÜN token eşleşmesidir ("2012" içindeki "12", "Dumplings" içindeki
"Dumpling" birebir sayılmaz; CJK yazıda boşluk olmadığından sınır aranmaz). Sayısal ve kısa (<=3
karakter) adaylarda yakın eşleşme hiçbir şey kanıtlamaz; daha uzun metinlerde normalize edit-distance
benzerliği >= 0.8 (config: verifiers.ocr.text_threshold) "yakın" sayılır. Ret için alternatif, adaydan
harf/rakam olarak farklı olmalı (noktalama, tire türü ve aksan farkı karşı kanıt değildir).

Sınırlar: konum doğrulanmaz ("ilk satırın ilk karakteri" sorusunda karakterin görselde var olduğu
kontrol edilir, ilk satırda olduğu değil). Ajanın rotate adımından sonraki crop'lar orijinal
koordinata çevrilemez; o durumda yalnızca tüm görsel okunur.
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
import unicodedata
from collections import Counter, OrderedDict
from typing import Optional

import cv2
import numpy as np

from common.types import Item, Step, Verifier, VerifyResult
from tools._cv import as_bgr, as_gray, odd
from tools.ocr import join_lines, run_ocr
from verifiers.base import edit_distance, option_text, unverifiable, verifier_config, verifier_llm
from verifiers.locate import locate_region
from verifiers.restore import restore


def _verifier_config(name: str) -> dict:
    try:
        return verifier_config(name)
    except Exception:  # noqa: BLE001 - config okunamazsa varsayılanlar
        return {}

# Geometriyi değiştirmeyen araçlar: çalışma görseli -> orijinal eşlemesi korunur
GEOMETRY_PRESERVING = {"convert_color", "enhance", "filter", "threshold", "color_mask", "morphology",
                       "edge_detect", "count_components", "find_contours", "detect_shapes", "draw", "ocr"}
_STRICT = re.compile(r"^[\d.,%$€£¥+\-:/]+$")
_MIRROR = re.compile(r"mirror|flipped|reversed|镜像|翻转", re.I)
# "üçüncü satırdaki yazı" gibi konumsal sorular: bölgede birden çok satır varsa hangisi olduğu doğrulanamaz
_POSITIONAL = re.compile(r"\b(first|second|third|fourth|fifth|last|top|bottom|middle)\s+(row|line)s?\b|"
                         r"\b(row|line)\s+\d|\bwhich\s+(row|line)\b|第.{1,2}[行排]", re.I)
_UPSIDE = re.compile(r"upside[\s-]*down|rotated 180|倒置", re.I)

FULL_MAX_SIDE = 2400   # tüm görsel okuması için üst sınır (hız); kırpımlar tam çözünürlükte okunur
CROP_MIN_SIDE = 64     # kırpım bundan küçükse büyütülür
MAX_REGIONS = 3        # trace'ten alınan en fazla kırpım bölgesi
MAX_VARIANTS = 2       # en fazla dönüşüm varyantı (orijinal dahil)
MAX_REGION_FRAC = 0.5  # LLM bölgesi görselin bundan büyük kısmıysa konum kanıtı sayılmaz


# ---------------------------------------------------------------- metin eşleştirme
def compact(s: str) -> tuple[str, str]:
    """-> (karşılaştırma metni, aynı uzunlukta orijinal karakterler). NFKC, boşluksuz, küçük harf."""
    t, o, _ = _compact_gaps(s)
    return t, o


def _compact_gaps(s: str) -> tuple[str, str, list]:
    """compact + her karakterden önce boşluk (ya da metin başı) var mı."""
    cmp_chars, orig_chars, gaps = [], [], []
    gap = True
    for ch in unicodedata.normalize("NFKC", str(s or "")):
        if ch.isspace():
            gap = True
            continue
        cmp_chars.append(ch.lower())
        orig_chars.append(ch)
        gaps.append(gap)
        gap = False
    return "".join(cmp_chars), "".join(orig_chars), gaps


def alnum_key(s: str) -> str:
    """Yalnızca harf/rakam, aksansız, küçük harf: "2019–2020" ile "2019-2020", "café" ile "cafe" aynı."""
    d = unicodedata.normalize("NFKD", str(s or ""))
    return "".join(ch.lower() for ch in d if ch.isalnum() and not unicodedata.combining(ch))


# OCR'ın birbirinden güvenle ayıramadığı benzer karakterler (plaka, seri no): "AB12DK" / "AB120K".
# Yalnızca bunlarda farklı bir "alternatif" karşı kanıt değildir (dev: doğru plaka bu yüzden reddediliyordu).
_LOOKALIKE = {"o": "0", "d": "0", "q": "0", "i": "1", "l": "1", "s": "5", "b": "8", "z": "2", "g": "6"}


def lookalike_key(s: str) -> str:
    """alnum_key + benzer karakterler tek sınıfa indirgenmiş: "AB12DK3479" ile "AB120K3479" aynı."""
    return "".join(_LOOKALIKE.get(ch, ch) for ch in alnum_key(s))


_NUMBER_TOKEN = re.compile(r"\d[\d.,]*\d|\d")


def other_numbers(candidate: str, texts: list) -> list[str]:
    """texts içinde adaydan FARKLI sayılar (en az iki rakamlı). Adayın parçası ("020 7150 5309" içindeki
    "7150") ya da adayı içeren yazım ("4200" için "4200.00") başka sayı sayılmaz."""
    c = "".join(ch for ch in unicodedata.normalize("NFKC", str(candidate)) if ch.isdigit())
    out: list[str] = []
    for text in texts:
        for m in _NUMBER_TOKEN.finditer(unicodedata.normalize("NFKC", str(text or ""))):
            d = "".join(ch for ch in m.group(0) if ch.isdigit())
            if len(d) < 2 or (c and (d in c or (d.startswith(c) and not d[len(c):].strip("0")))):
                continue
            if m.group(0) not in out:
                out.append(m.group(0))
    return out


def _wordch(ch: str) -> bool:
    """Kelime içi karakter (Latin/rakam vb.). CJK yazıda boşluk olmadığından sınır aranmaz."""
    return ch.isalnum() and ord(ch) < 0x2E80


def _bounded(t: str, gaps: list, i: int, n: int) -> bool:
    """t[i:i+n] bir kelime/sayı parçası değil, bütün bir token mı? "12", "2012" içinde değil; "698",
    "6980" içinde değil; "12", "12.5" içinde değil; "Dumpling", "Dumplings" içinde değil."""
    if i > 0 and not gaps[i]:
        a, left = t[i], t[i - 1]
        if _wordch(a) and _wordch(left):
            return False
        if a.isdigit() and left in ".," and i > 1 and t[i - 2].isdigit():
            return False
    j = i + n
    if j < len(t) and not gaps[j]:
        a, right = t[j - 1], t[j]
        if _wordch(a) and _wordch(right):
            return False
        if a.isdigit() and right in ".," and j + 1 < len(t) and t[j + 1].isdigit():
            return False
    return True


def clean_candidate(s: str) -> str:
    return str(s or "").strip().strip("\"'`“”‘’").strip().rstrip(".。")


def is_strict(c: str) -> bool:
    """Sayılar ve çok kısa adaylar için benzerlik anlamsız: birebir eşleşme gerekir."""
    return bool(_STRICT.match(c)) or len(c) <= 3


STRICT_ALT_EDITS = 0.3  # sayısal adayda alternatif en fazla bu oranda karakterde farklı olabilir (en az 1 karakter)


def _edits(a: str, b: str) -> int:
    """Boşluk ve binlik ayırıcı hariç karakter düzeyinde edit-distance."""
    return edit_distance(compact(a)[0].replace(",", ""), compact(b)[0].replace(",", ""))


MAX_FUZZY_LEN = 80      # bundan uzun adaylarda pencere taraması yapılmaz (karesel maliyet)
MAX_TEXT_LEN = 20000


def best_window(candidate: str, text: str) -> tuple[float, str]:
    """Adaya en çok benzeyen alt dize: -> (benzerlik 0-1, alt dizenin orijinal hali).

    1.0 yalnızca BÜTÜN bir token eşleşmesinde verilir: başka bir kelimenin/sayının parçası olan eşleşme
    ("2012" içindeki "12") en fazla 0.99 alır, yani "yakın ama birebir değil" sayılır (onay değil)."""
    c, _ = compact(candidate)
    t, t_orig, gaps = _compact_gaps(text)
    t, t_orig, gaps = t[:MAX_TEXT_LEN], t_orig[:MAX_TEXT_LEN], gaps[:MAX_TEXT_LEN]
    if not c or not t:
        return 0.0, ""
    if _STRICT.match(c):  # "1,234" ile "1234" aynı sayı: binlik ayırıcıyı iki tarafta da at
        c = c.replace(",", "")
        keep = [k for k, ch in enumerate(t) if ch != ","]
        t, t_orig, gaps = "".join(t[k] for k in keep), "".join(t_orig[k] for k in keep), [gaps[k] for k in keep]
    partial = None
    i = t.find(c)
    while i >= 0:
        if _bounded(t, gaps, i, len(c)):
            return 1.0, t_orig[i:i + len(c)]
        partial = partial if partial is not None else i
        i = t.find(c, i + 1)
    if len(c) > MAX_FUZZY_LEN:
        return (0.99, t_orig[partial:partial + len(c)]) if partial is not None else (0.0, "")
    best, best_s = 0.0, ""
    for L in {max(1, len(c) - 1), len(c), len(c) + 1}:
        for i in range(0, max(0, len(t) - L) + 1):
            w = t[i:i + L]
            sim = 1.0 - edit_distance(c, w) / max(len(c), L)
            if sim >= 1.0:
                sim = 0.99  # birebir ama token parçası (yukarıda bütün token bulunamadı)
            if sim > best:
                best, best_s = sim, t_orig[i:i + L]
    return best, best_s


# ---------------------------------------------------------------- OCR önbelleği
_OCR_CACHE: "OrderedDict[tuple, list]" = OrderedDict()
_OCR_CACHE_MAX = 64
_OCR_CACHE_LOCK = threading.Lock()  # paralel koşuda (agent.run --workers) aynı anda move_to_end/popitem olmasın


def _cached_ocr(img: np.ndarray, min_conf: float) -> list:
    """Loop aynı item'ı her retten sonra yeniden doğrular; aynı piksellerin OCR'ı tekrarlanmasın."""
    key = (img.shape, str(img.dtype), hashlib.blake2b(np.ascontiguousarray(img).tobytes(), digest_size=16).digest(),
           float(min_conf))
    with _OCR_CACHE_LOCK:
        if key in _OCR_CACHE:
            _OCR_CACHE.move_to_end(key)
            return [dict(l) for l in _OCR_CACHE[key]]
    lines = run_ocr(img, min_conf=min_conf)
    with _OCR_CACHE_LOCK:
        _OCR_CACHE[key] = [dict(l) for l in lines]
        while len(_OCR_CACHE) > _OCR_CACHE_MAX:
            _OCR_CACHE.popitem(last=False)
    return lines


# ---------------------------------------------------------------- bölgeler ve dönüşümler
def regions_from_trace(trace: list, width: int, height: int) -> list[list[int]]:
    """Ajanın kırptığı bölgeler, orijinal görsel koordinatında. Çalışma görseli -> orijinal eşlemesi
    (ox, oy, sx, sy): x_orig = ox + x * sx. Eşleme bilinmiyorsa (ör. rotate sonrası) None."""
    regions: list[list[int]] = []
    mapping: Optional[tuple] = (0.0, 0.0, 1.0, 1.0)
    for s in trace or []:
        if not isinstance(s, Step) or s.error or s.tool in ("answer", "invalid", "error"):
            continue
        cur = (0.0, 0.0, 1.0, 1.0) if (s.params or {}).get("source") == "original" else mapping
        data = s.data or {}
        if not data.get("_produced_image"):
            continue  # görsel üretmeyen adım (ocr...) çalışma görselini değiştirmez
        if s.tool == "crop" and cur is not None and "bbox" in data:
            ox, oy, sx, sy = cur
            x1, y1, x2, y2 = data["bbox"]
            regions.append([int(ox + x1 * sx), int(oy + y1 * sy), int(round(ox + x2 * sx)), int(round(oy + y2 * sy))])
            mapping = (ox + x1 * sx, oy + y1 * sy, sx, sy)
        elif s.tool == "resize" and cur is not None and data.get("scale"):
            ox, oy, sx, sy = cur
            sc = float(data["scale"])
            mapping = (ox, oy, sx / sc, sy / sc)
        elif s.tool in GEOMETRY_PRESERVING:
            mapping = cur
        else:
            mapping = None
    out = []
    for x1, y1, x2, y2 in regions:  # sıkıştır, tekrarları at
        b = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
        if b[2] - b[0] >= 4 and b[3] - b[1] >= 4 and b not in out:
            out.append(b)
    return out[-MAX_REGIONS:]


def transforms_for(question: str, trace: list) -> list[tuple[str, float]]:
    """Denenecek (flip, açı) varyantları: orijinal + ajanın rotate adımları + sorudaki ipuçları."""
    variants: list[tuple[str, float]] = [("none", 0.0)]
    for s in trace or []:
        if isinstance(s, Step) and s.tool == "rotate" and not s.error:
            p = s.params or {}
            v = (str(p.get("flip", "none")), float(p.get("angle", 0) or 0))
            if v != ("none", 0.0) and v not in variants:
                variants.append(v)
    if _MIRROR.search(question or "") and ("horizontal", 0.0) not in variants:
        variants.append(("horizontal", 0.0))
    if _UPSIDE.search(question or "") and ("none", 180.0) not in variants:
        variants.append(("none", 180.0))
    return variants[:MAX_VARIANTS]


def apply_transform(img: np.ndarray, flip: str, angle: float) -> np.ndarray:
    out = img
    code = {"horizontal": 1, "vertical": 0, "both": -1}.get(flip)
    if code is not None:
        out = cv2.flip(out, code)
    a = float(angle) % 360
    if a:
        if abs(a - round(a / 90) * 90) < 1e-6:
            out = np.ascontiguousarray(np.rot90(out, int(round(a / 90)) % 4))
        else:
            h, w = out.shape[:2]
            m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
            cos, sin = abs(m[0, 0]), abs(m[0, 1])
            nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
            m[0, 2] += nw / 2 - w / 2
            m[1, 2] += nh / 2 - h / 2
            out = cv2.warpAffine(out, m, (nw, nh), borderValue=(255, 255, 255))
    return out


# ---------------------------------------------------------------- ön işlemeler
def _inside(bb: list, box: list, min_cover: float = 0.5) -> bool:
    """bb kutusunun en az yarısı box içinde mi?"""
    ix = max(0.0, min(bb[2], box[2]) - max(bb[0], box[0]))
    iy = max(0.0, min(bb[3], box[3]) - max(bb[1], box[1]))
    area = max(1e-9, (bb[2] - bb[0]) * (bb[3] - bb[1]))
    return ix * iy / area >= min_cover


def _rescale(img: np.ndarray, full: bool) -> np.ndarray:
    h, w = img.shape[:2]
    if full:
        s = min(1.0, FULL_MAX_SIDE / max(h, w))
    else:
        s = min(3.0, max(1.0, CROP_MIN_SIDE / max(1, min(h, w)), 1200 / max(h, w)))
    if abs(s - 1.0) < 1e-3:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)


def prep_adaptive(img: np.ndarray) -> np.ndarray:
    g = as_gray(img)
    block = odd(max(15, min(g.shape[:2]) // 25))
    return as_bgr(cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 10))


def prep_clahe(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(as_bgr(img), cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


PREPROCESSINGS = {"upscale+adaptive": prep_adaptive, "clahe": prep_clahe}

READ_SYSTEM = "You read text in images. Reply with ONLY one JSON object."
READ_PROMPT = ("Question about this image: {question}\n\nRead the exact text in the image that answers the question, "
               "character by character as written. If the text is mirrored or rotated, give it as it reads once "
               'corrected. Reply {{"text": "..."}}, or {{"text": null}} if you cannot read it. Do not explain.')


# ---------------------------------------------------------------- verifier
class OCRVerifier(Verifier):
    category = "ocr"

    def __init__(self, text_threshold: float = 0.8, alt_threshold: float = 0.5, min_conf: float = 0.3,
                 confident: Optional[float] = None, use_llm_region: Optional[bool] = None, llm=None,
                 use_llm_read: Optional[bool] = None, use_restore: Optional[bool] = None):
        vcfg = _verifier_config("ocr")
        self.text_threshold = text_threshold  # uzun metinlerde destek için gereken benzerlik
        self.alt_threshold = alt_threshold    # bundan benzer farklı metin "alternatif" sayılır
        self.min_conf = min_conf
        # Ret için alternatifi okuyan satırın en az bu güvende olması. Benchmark görsellerindeki 2436
        # OCR satırında güven medyanı 0.74; >=0.8 satırların %31'i, >=0.9 yalnızca %6'sı. 0.8, yanlış
        # okunan ocr_7 plakasının (0.74) üstünde. Hafta 5'te dev kümesinde yanlış ret / yanlış onay
        # oranlarına göre ayarlanacak asıl parametre budur.
        self.confident = float(confident if confident is not None else vcfg.get("confident", 0.8))
        # Ucuz okumalar birebir eşleşme bulamazsa LLM'den bölge iste (config: verifiers.ocr.llm_region)
        self.use_llm_region = bool(use_llm_region if use_llm_region is not None else vcfg.get("llm_region", True))
        # Ablation: OCR karar veremezse LLM'e iki kırpımdan okut (config: verifiers.ocr.llm_read, varsayılan kapalı)
        self.use_llm_read = bool(use_llm_read if use_llm_read is not None else vcfg.get("llm_read", False))
        # Okumadan önce görseli kendi teşhisiyle onar (karanlık, gürültü, dönme, ayna; verifiers/restore.py).
        # config: verifiers.ocr.restore, varsayılan açık
        self.use_restore = bool(use_restore if use_restore is not None else vcfg.get("restore", True))
        self._llm = llm

    def _get_llm(self):
        if self._llm is None:
            self._llm = verifier_llm()
        return self._llm

    def _read_jobs(self, jobs: list[tuple]) -> list[dict]:
        """jobs: (varyant, bölge adı, görsel parçası, tüm görsel mi, orijinaldeki sol-üst köşe ya da None)
        -> her ön işleme için bir okuma. Köşe biliniyorsa satır kutuları orijinal koordinata çevrilir."""
        out = []
        for variant, rname, part0, full, origin in jobs:
            part = _rescale(part0, full=full)
            for pname, prep in PREPROCESSINGS.items():
                img = prep(part)
                lines = _cached_ocr(img, self.min_conf)
                boxes = []
                if origin is not None:
                    sx, sy = part0.shape[1] / img.shape[1], part0.shape[0] / img.shape[0]
                    boxes = [(l["text"], [origin[0] + l["bbox"][0] * sx, origin[1] + l["bbox"][1] * sy,
                                          origin[0] + l["bbox"][2] * sx, origin[1] + l["bbox"][3] * sy])
                             for l in lines]
                out.append({"variant": variant, "region": rname, "prep": pname,
                            "text": join_lines(lines), "n_lines": len(lines),
                            "_lines": [(l["text"], l["conf"]) for l in lines], "_boxes": boxes})
        return out

    def readings(self, item: Item, image: np.ndarray, trace: list, box: Optional[list] = None) -> list[dict]:
        """Her (dönüşüm, bölge, ön işleme) için bir OCR okuması. box verilirse yalnızca o bölge okunur."""
        H, W = image.shape[:2]
        trace_boxes = regions_from_trace(trace, W, H) if box is None else []
        jobs = []
        for flip, angle in transforms_for(item.question, trace):
            variant = f"flip={flip},angle={angle:g}"
            plain = (flip, angle) == ("none", 0.0)  # kutular yalnızca orijinal yönelimde orijinale çevrilir
            if box is not None:  # bölgeyi kes, sonra dönüştür (= dönüştürülmüş görselde aynı bölge)
                part = image[box[1]:box[3], box[0]:box[2]]
                jobs.append((variant, f"llm{box}", apply_transform(part, flip, angle), False,
                             (box[0], box[1]) if plain else None))
                continue
            jobs.append((variant, "full", apply_transform(image, flip, angle), True, (0, 0) if plain else None))
            if plain:  # trace bölgeleri yalnızca orijinal yönelimde geçerli
                jobs += [(variant, f"crop{b}", image[b[1]:b[3], b[0]:b[2]], False, (b[0], b[1]))
                         for b in trace_boxes]
        return self._read_jobs(jobs)

    @staticmethod
    def _region_texts(reads: list, box: Optional[list]) -> list[str]:
        """Sorunun işaret ettiği bölgede okunan tüm metinler: bölge kesitinin okumaları + tüm görsel okumasında
        kutusu bölgenin içinde kalan satırlar."""
        out = [r.get("text", "") for r in reads if str(r.get("region", "")).startswith("llm")]
        if box:
            out += [t for r in reads if r.get("region") == "full" for t, bb in r.get("_all_boxes", [])
                    if _inside(bb, box)]
        return [t for t in out if t]

    @staticmethod
    def _match_conf(cand: str, lines: list) -> float:
        """Adaya en çok benzeyen OCR satırının güveni (çok satırlı adaylarda en iyi tek satır)."""
        best_sim, conf = -1.0, 0.0
        for text, c in lines:
            sim = best_window(cand, text)[0]
            if sim > best_sim:
                best_sim, conf = sim, c
        return conf

    def verify(self, item: Item, image: np.ndarray, candidate: str, trace: list) -> VerifyResult:
        res = self._verify_views(item, image, candidate, trace)
        if self.use_llm_read and res.evidence.get("unverifiable"):
            return self._verify_llm_read(item, image, candidate, res)
        return res

    def _verify_views(self, item: Item, image: np.ndarray, candidate: str, trace: list) -> VerifyResult:
        """Önce ONARILMIŞ görselde doğrula (verifier'ın kendi teşhisi: pozlama, gürültü, dönme, ayna); karar
        çıkmazsa orijinal görselde eski yolla dene. Bölge (LLM) bir kez, onarılmış görselde sorulur ve orijinale
        geometrik olarak geri çevrilir (ikinci çağrı yok).
        Orijinal görünümden gelen RET, görsel döndürülmüş/aynalanmışsa sayılmaz: ters yazının güvenli ama
        yanlış okunması karşı kanıt değildir."""
        view = restore(image) if self.use_restore else None
        if view is None or not view.changed:
            return self._verify_ocr(item, image, candidate, trace)
        # geometri değiştiyse trace'teki kırpım kutuları ve ajanın rotate adımları bu görünümde geçersiz
        res = self._verify_ocr(item, view.image, candidate, [] if view.geometric else trace)
        res.evidence["view"] = f"restored ({view.describe()})"
        res.evidence["restore"] = {"steps": list(view.steps), "flip": view.flip, "angle": view.angle}
        if res.ok or not res.evidence.get("unverifiable"):
            if res.ok:
                res.reason += f" [after the verifier's own image restoration: {view.describe()}]"
            return res
        region = None
        info = res.evidence.get("llm_region")
        if isinstance(info, dict):
            H, W = image.shape[:2]
            box = view.to_original_box(info["box"], W, H) if info.get("box") else None
            if box is not None and (box[2] - box[0] < 4 or box[3] - box[1] < 4):
                box = None
            region = (box, {**info, "box": box, "mapped_from_restored_view": True})
        alt = self._verify_ocr(item, image, candidate, trace, region=region)
        decided = alt.ok or not alt.evidence.get("unverifiable")
        if decided and (alt.ok or not view.geometric):
            alt.evidence["view"] = "original"
            alt.evidence["restore"] = res.evidence["restore"]
            return alt
        res.evidence["original_view_reason"] = alt.reason
        return res

    def _verify_llm_read(self, item: Item, image: np.ndarray, candidate: str, base: VerifyResult) -> VerifyResult:
        """Ablation seçeneği (config verifiers.ocr.llm_read): OCR karar veremediyse LLM'e bölgedeki metni İKİ
        farklı kırpımdan okut (aday gösterilmez). İki okuma uyuşursa ikinci bir okuyucu sayılır.
        Not: verifier planner ile aynı modeli kullanıyorsa hataları ilişkili olabilir; bağımsızlık azalır."""
        cand = clean_candidate(option_text(candidate, item))
        H, W = image.shape[:2]
        box = ((base.evidence.get("llm_region") or {}).get("box")) or [0, 0, W, H]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        wide = [int(max(0, x1 - 0.5 * bw)), int(max(0, y1 - 0.5 * bh)), int(min(W, x2 + 0.5 * bw)),
                int(min(H, y2 + 0.5 * bh))]
        crops = [("tight", image[y1:y2, x1:x2]), ("wide+clahe", prep_clahe(image[wide[1]:wide[3], wide[0]:wide[2]]))]
        texts, info = [], []
        for name, crop in crops:
            try:
                obj, r = self._get_llm().chat_json(READ_PROMPT.format(question=item.question), images=[crop],
                                                   system=READ_SYSTEM, max_tokens=2000, tag=f"verifier_ocr_read_{name}")
                t = obj.get("text") if isinstance(obj, dict) else None
                info.append({"crop": name, "text": t, "cost_usd": r.cost_usd})
                texts.append(str(t).strip() if t else None)
            except Exception as e:  # noqa: BLE001
                info.append({"crop": name, "error": f"{type(e).__name__}: {e}"})
                texts.append(None)
        ev = {**base.evidence, "llm_read": info}
        ev.pop("unverifiable", None)
        t1, t2 = texts
        if not t1 or not t2:
            return unverifiable(f"{base.reason.removeprefix('unverifiable: ')}; LLM reader could not read it", **ev)
        c1, c2, cc = compact(t1)[0], compact(t2)[0], compact(cand)[0]
        if not (c1 == c2 or (min(len(c1), len(c2)) >= 2 and (c1 in c2 or c2 in c1))):
            return unverifiable(f"two LLM readings disagree ({t1!r} vs {t2!r})", **ev)
        agreed = t1 if len(c1) <= len(c2) else t2
        # aday iki okumada da BÜTÜN token olarak geçmeli ("Nikolaikirch", "Nikolaikirche Univ." içinde değil)
        if cc and (cc == compact(agreed)[0] or (len(cc) >= 2 and best_window(cand, t1)[0] >= 1.0
                                                and best_window(cand, t2)[0] >= 1.0)):
            return VerifyResult(ok=True, evidence=ev,
                                reason=f"two LLM readings of the region (tight and wide crop) both give {agreed!r}")
        if alnum_key(agreed) == alnum_key(cand):  # yalnızca noktalama/aksan farkı: karşı kanıt değil
            return unverifiable(f"two LLM readings give {agreed!r}, which differs from {cand!r} only in punctuation",
                                **ev)
        return VerifyResult(ok=False, evidence=ev, suggested_answer=agreed,
                            reason=f"two LLM readings of the region both give {agreed!r}, not {cand!r}")

    def _verify_ocr(self, item: Item, image: np.ndarray, candidate: str, trace: list,
                    region: Optional[tuple] = None) -> VerifyResult:
        """region: önceden bulunmuş (kutu ya da None, kanıt) çifti; verilirse LLM'e yeniden sorulmaz."""
        t0 = time.perf_counter()
        cand = clean_candidate(option_text(candidate, item))
        if not compact(cand)[0]:
            return VerifyResult(ok=False, reason="empty answer; read the text with the ocr tool and answer with it")
        strict = is_strict(compact(cand)[0])
        thr = 1.0 if strict else self.text_threshold
        def score(rs):
            for r in rs:
                r["sim"], r["match"] = best_window(cand, r["text"])
                r["conf"] = self._match_conf(cand, r.pop("_lines"))
                r["supports"] = r["sim"] >= thr
                boxes = r.pop("_boxes", [])
                r["match_boxes"] = [[round(v) for v in bb] for t, bb in boxes if best_window(cand, t)[0] >= 1.0]
                r["_all_boxes"] = boxes
            return rs

        reads = score(self.readings(item, image, trace))
        llm_info = None
        region_ok = False  # sorunun işaret ettiği bölge biliniyor mu (LLM kutusu var ve görselin yarısından küçük)
        region_box = None
        if self.use_llm_region:
            # Metnin görselde BİR YERDE geçmesi cevap olduğunu göstermez (yanlış satırı okumak tipik hata;
            # görseldeki başka bir satır 28 denemenin 9'unda onaylanıyordu). Onay için metin, sorunun işaret
            # ettiği bölgede de okunmalı: LLM'e SORUYA göre bölge sor (aday cevap verilmez), o bölgeyi oku.
            if region is not None:
                box, llm_info = region
            else:
                box, llm_info = locate_region(self._get_llm(), image, item.question, what="text",
                                              tag="verifier_ocr_region")
            if box is not None:
                H, W = image.shape[:2]
                frac = (box[2] - box[0]) * (box[3] - box[1]) / max(1, W * H)
                local = score(self.readings(item, image, trace, box=box))
                if frac <= MAX_REGION_FRAC:  # görselin yarısından büyük "bölge" bir yer göstermez
                    region_ok, region_box = True, box
                    for r in local:
                        r["localized"] = True
                    # bölge kesiti okunamasa da (küçük kırpım, kenar payı) tüm görselde bulunan eşleşmenin
                    # kutusu bölgenin içindeyse yer doğrulanmış sayılır
                    for r in reads:
                        r["localized"] = any(_inside(bb, box) for bb in r.get("match_boxes", []))
                reads += local
        evidence = {"candidate": cand, "strict": strict, "threshold": thr,
                    "readings": [{k: (v[:300] if k == "text" else v) for k, v in r.items() if not k.startswith("_")}
                                 for r in reads],
                    "llm_region": llm_info, "elapsed_s": round(time.perf_counter() - t0, 2)}

        def where(rs):
            return ", ".join(sorted({f"{r['region']}/{r['prep']}" for r in rs}))

        # 1) birebir okuma -> onay. Tek karakterlik cevapta varlık kanıt değildir ("X" görselde başka bir
        #    yerde de geçebilir; ocr_15'te yanlış onay buydu) -> doğrulanamadı.
        exact = [r for r in reads if r["sim"] >= 1.0]
        if exact and len(compact(cand)[0]) == 1:
            return unverifiable(f"single-character answer {cand!r}: its presence in the image does not show it "
                                f"is the right character", **evidence)
        located = [r for r in exact if r.get("localized")]
        if located and _POSITIONAL.search(item.question or ""):
            box = (llm_info or {}).get("box")
            others = {t.strip() for r in reads if r.get("region") == "full" and r.get("variant", "").startswith("flip=none")
                      for t, bb in r.get("_all_boxes", []) if box and _inside(bb, box)
                      and best_window(cand, t)[0] < 1.0 and len(compact(t)[0]) >= 2}
            if others:
                return unverifiable(f"{cand!r} is in the region the question refers to, but that region holds other "
                                    f"text lines too and the question asks for a specific row/line", **evidence)
        if located and _STRICT.match(compact(cand)[0]):
            # Sayısal cevap: bölgede BAŞKA sayılar da varsa (besin tablosu, fiş, çizelge) adayın orada okunması
            # onun sorulan değer olduğunu göstermez (dev: kalori sorusunda aynı sütundaki "30 g" onaylandı).
            others = other_numbers(cand, self._region_texts(reads, (llm_info or {}).get("box")))
            if others:
                evidence["other_numbers_in_region"] = others[:8]
                return unverifiable(f"{cand!r} is in the region the question refers to, but that region also holds "
                                    f"other numbers ({', '.join(others[:4])}), so it may not be the asked value",
                                    **evidence)
        if located:
            return VerifyResult(ok=True, evidence=evidence,
                                reason=f"the verifier's own OCR reads {cand!r} as a whole word in the region the "
                                       f"question refers to ({where(located)})")
        if exact:
            # metin görselde var ama sorunun işaret ettiği yerde bulunamadı: yanlış satır olabilir
            return unverifiable(f"{cand!r} appears in the image ({where(exact)}), but not in the region the question "
                                f"refers to, so it may be the wrong text", **evidence)
        # 2) en az iki GÜVENLİ okuma aynı farklı metinde uyuşuyor -> ret + öneri
        # Alternatif, adaydan HARF/RAKAM olarak farklı olmalı: "2019–2020" ile "2019-2020", "Mr. Smith" ile
        # "Mr Smith", ya da "2012" içindeki "12" karşı kanıt değildir.
        cand_key = alnum_key(cand)
        alts = Counter(compact(r["match"])[0] for r in reads
                       if r["match"] and self.alt_threshold <= r["sim"] < 1.0 and r["conf"] >= self.confident
                       and alnum_key(r["match"]) != cand_key)
        if alts:
            alt_key, n = alts.most_common(1)[0]
            if n >= 2:
                shown = next(r["match"] for r in reads if compact(r["match"])[0] == alt_key)
                evidence["alternative"] = shown
                agree = [r for r in reads if compact(r["match"])[0] == alt_key]
                n_chars = len(compact(cand)[0].replace(",", ""))
                if strict and _edits(cand, shown) > max(1, round(STRICT_ALT_EDITS * n_chars)):
                    # sayılarda çok karakteri farklı bir "alternatif" büyük olasılıkla aynı sayının yanlış okunması
                    # değil, görseldeki BAŞKA bir sayıdır (fişteki başka tutar): karşı kanıt değil
                    return unverifiable(f"OCR reads {shown!r}, too different from {cand!r} to be a misreading of the "
                                        f"same number; it may be another number in the image", **evidence)
                def in_region(r):  # bölge kesitinin okuması, ya da tüm görsel okumasında bölgenin içindeki satır
                    if str(r.get("region", "")).startswith("llm"):
                        return True
                    return any(_inside(bb, region_box) for t, bb in r.get("_all_boxes", [])
                               if compact(best_window(cand, t)[1])[0] == alt_key)

                if region_ok and not any(in_region(r) for r in agree):
                    # onay kuralının simetriği: görselin başka yerindeki benzer metin cevabı çürütmez
                    return unverifiable(f"OCR reads {shown!r} in the image, but not in the region the question "
                                        f"refers to, so it may be different text", **evidence)
                if lookalike_key(shown) == lookalike_key(cand):
                    # yalnızca OCR'ın karıştırdığı benzer karakterlerde (0/O/D, 1/I/l, 5/S, 8/B...) fark var
                    return unverifiable(f"OCR reads {shown!r}, which differs from {cand!r} only in look-alike "
                                        f"characters (0/O/D, 1/I/l, 5/S, 8/B, 2/Z, 6/G) that OCR cannot tell apart",
                                        **evidence)
                return VerifyResult(
                    ok=False, evidence=evidence, suggested_answer=shown,
                    reason=(f"{n} confident OCR readings (separate preprocessings/regions) show {shown!r} where the answer is {cand!r}; "
                            f"re-check the characters (crop + resize the text, then ocr)"))
        # 3) yakın ama birebir değil, güvenli bir alternatif de yok -> doğrulanamadı (ONAY DEĞİL).
        #    Gerçek veride bu kural yanlış onayların çoğunu üretiyordu: ocr_14'te OCR gold metni birebir
        #    okumuştu, tek harfi bozulmuş aday 0.94 benzerlikle "gürültü" sayılıp onaylanıyordu.
        fuzzy = [r for r in reads if r["supports"]]
        if fuzzy:
            b = max(fuzzy, key=lambda r: r["sim"])
            return unverifiable(f"OCR reads {b['match']!r}, close to {cand!r} (similarity {b['sim']:.2f}) but not "
                                f"identical and not confident enough to correct it", **evidence)
        best = max(reads, key=lambda r: r["sim"]) if reads else None
        hint = f" (closest text found: {best['match']!r})" if best and best["match"] else ""
        return unverifiable(f"OCR could not find text resembling {cand!r} in the image{hint}", **evidence)
