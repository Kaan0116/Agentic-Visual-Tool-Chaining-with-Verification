"""Verifier'lar için görsel onarımı: bağımsız kontrolden ÖNCE bozulmayı teşhis et ve geri al.

Neden: verifier'lar orijinal görseli okuyordu. Görsel karanlık, tuz-biber gürültülü, 90/180 derece dönük ya
da aynalanmışsa verifier'ın kendi OCR'ı / grafik çıkarımı / sayımı hiçbir şey bulamıyor ve "doğrulanamadı"
diyordu (Haiku dev koşularında kararların ~%93'ü). Ajan bu bozulmaları araçlarıyla düzeltip cevap veriyor;
verifier aynı düzeltmeyi KENDİ teşhisiyle yapmalı ki bağımsız okuması anlamlı olsun.

Teşhis yalnızca görselden yapılır: ajanın trace'i, aday cevap ve soru kullanılmaz (bağımsızlık). Adımlar:
  1. Pozlama: parlaklık aralığı dar ise (karanlık ya da puslu görsel) doğrusal seviye germe.
  2. Dürtü (tuz-biber) gürültüsü: komşularından kopuk, yalıtılmış uç pikseller çoksa medyan filtre.
  3. Yönelim (yalnızca metin varsa; orientation=False ile kapatılır):
       - dönme (0/90/180/270): metin satırı kutularının en-boy oranı + RapidOCR'ın satır açı sınıflayıcısı
         (0/180) oylaması; oylar satır uzunluğuyla ağırlıklı.
       - ayna: görsel ile yatay çevrilmişinin OCR tanıma puanı karşılaştırılır (ayna yazı düşük güvenle okunur).
     Kanıt zayıfsa (az metin, yakın puanlar) görsel OLDUĞU GİBİ bırakılır: yanlış çevirmek, çevirmemekten kötü.

Sonuç önbelleğe alınır (loop aynı görseli taslak + her aday için yeniden doğrular).
Sınırlar: 90'ın katı olmayan eğiklik, bulanıklık, parlama düzeltilmez; metinsiz görsellerde yönelim bilinmez.
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np

from tools._cv import as_bgr, as_gray

# ---- eşikler (genel; tek tek görsellere göre değil, bozulma türüne göre seçildi)
LEVELS_MAX_RANGE = 150     # p99.5 - p0.5 bundan darsa seviye germe (temiz görsellerde aralık ~200+)
LEVELS_MAX_HIGH = 200      # ... ve görselde parlak hiçbir şey yoksa (p99.5 < bu). Beyaz zeminli soluk/pastel
                           # grafikler gerilmez: renkleri (dolayısıyla renk adlarını) değiştirirdi
LEVELS_MAX_GAIN = 16.0
LEVELS_SMOOTH_GAIN = 4.0   # bu kazançtan sonra 3x3 Gauss (dev: OCR puanı hiçbir görselde düşmedi, çoğunda arttı)
IMPULSE_DELTA = 70         # pikselin 3x3 medyandan farkı bundan büyükse "dürtü adayı"
IMPULSE_MIN_FRAC = 0.008   # yalıtılmış dürtü piksellerinin oranı bundan fazlaysa gürültü OLABİLİR (tarama deseni,
                           # ince ızgara da bu aralığa düşer): medyan ancak OCR puanını artırıyorsa uygulanır
IMPULSE_HEAVY_FRAC = 0.06  # bundan fazlaysa kesin gürültü: koşulsuz 5x5 medyan
DENOISE_MIN_GAIN = 1.1     # ara bölgede medyan, tanıma puanını en az bu katına çıkarmalı (+1 mutlak)
ORIENT_SIDE = 1280         # yönelim teşhisi bu uzun kenarda yapılır (hız)
ORIENT_MIN_SIDE = 600      # daha küçük görseller 2x büyütülür (küçük yazı tespit edilemiyor)
ROT_MIN_SHARE = 0.65       # kazanan açının oy payı
ROT_MIN_WEIGHT = 0.25      # kazanan açının toplam ağırlığı (satır uzunluğu / görsel uzun kenarı, güvenle çarpılı)
MIRROR_RATIO = 1.3         # (A) aynalı okumanın tanıma puanı düz okumanın en az bu katı (dev: gerçek aynalarda
                           #     >= 1.75, aynasız görsellerde fark >= 3 iken hiç 1'i geçmedi)
MIRROR_MIN_GAIN = 5.0      #     ve aradaki mutlak fark (güven x harf/rakam sayısı) en az bu kadar
MIRROR_SOFT_GAIN = 3.0     # (B) tanıma farkı en az bu kadar aynalıdan yana
MIRROR_PURITY_GAIN = 0.15  #     ve açı oylarının saflığı (kazanan açı / toplam) aynalı tarafta bu kadar yüksek


@dataclass
class Restored:
    image: np.ndarray                  # onarılmış görsel (değişiklik yoksa orijinalin kendisi)
    steps: list = field(default_factory=list)   # uygulanan adımlar, okunabilir ("levels", "median3", "flip", "rot180")
    flip: str = "none"                 # "none" | "horizontal" (dönmeden ÖNCE uygulanır)
    angle: int = 0                     # saat yönünün tersine, 90'ın katı (np.rot90 ile aynı yön)
    info: dict = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return bool(self.steps)

    @property
    def geometric(self) -> bool:
        return self.flip != "none" or self.angle != 0

    def describe(self) -> str:
        return ", ".join(self.steps) if self.steps else "none"

    def to_original_box(self, box: list, orig_w: int, orig_h: int) -> list:
        """Onarılmış görseldeki [x1, y1, x2, y2] kutusunun orijinal görseldeki karşılığı (flip/rot90 tam tersinir)."""
        h, w = self.image.shape[:2]
        pts = [(float(box[0]), float(box[1])), (float(box[2]), float(box[3]))]
        for _ in range(int(round(self.angle / 90)) % 4):
            # bir np.rot90 adımını geri al: yeni (x, y) -> eski (w_eski - y, x); w_eski = h_yeni
            pts = [(h - y, x) for x, y in pts]
            w, h = h, w
        if self.flip == "horizontal":
            pts = [(w - x, y) for x, y in pts]
        xs, ys = sorted(p[0] for p in pts), sorted(p[1] for p in pts)
        return [int(max(0, min(orig_w, round(xs[0])))), int(max(0, min(orig_h, round(ys[0])))),
                int(max(0, min(orig_w, round(xs[1])))), int(max(0, min(orig_h, round(ys[1]))))]


# ---------------------------------------------------------------- fotometrik onarım
def fix_levels(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Parlaklık aralığı dar ise (karanlık / puslu) [p0.5, p99.5] -> [0, 255] doğrusal germe."""
    g = as_gray(img)
    lo, hi = (float(v) for v in np.percentile(g, (0.5, 99.5)))
    info = {"p_lo": round(lo, 1), "p_hi": round(hi, 1)}
    if hi - lo >= LEVELS_MAX_RANGE or hi - lo < 2 or hi >= LEVELS_MAX_HIGH:
        return img, info
    gain = min(LEVELS_MAX_GAIN, 255.0 / (hi - lo))
    out = np.clip((img.astype(np.float32) - lo) * gain, 0, 255).astype(np.uint8)
    if gain >= LEVELS_SMOOTH_GAIN:  # büyük kazanç JPEG nicemleme gürültüsünü de büyütür: hafif yumuşat
        out = cv2.GaussianBlur(out, (3, 3), 0)
    info["gain"] = round(gain, 2)
    return out, info


def impulse_fraction(img: np.ndarray) -> float:
    """Yalıtılmış uç piksellerin oranı (tuz-biber gürültüsü ölçüsü). İnce yazı/çizgi sayılmaz: bir dürtü
    adayının 3x3 komşuluğunda en fazla bir aday daha olmalı (çizgi üzerindeki pikselin 2+ komşusu vardır)."""
    g = as_gray(img)
    if min(g.shape[:2]) < 8:
        return 0.0
    med = cv2.medianBlur(g, 3)
    diff = g.astype(np.int16) - med.astype(np.int16)
    total = 0
    for cand in (diff > IMPULSE_DELTA, diff < -IMPULSE_DELTA):
        c = cand.astype(np.uint8)
        neigh = cv2.boxFilter(c, cv2.CV_16S, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        total += int(((c > 0) & (neigh <= 2)).sum())
    return total / g.size


def fix_impulse_noise(img: np.ndarray, use_ocr: bool = True) -> tuple[np.ndarray, dict]:
    """Tuz-biber gürültüsünü medyanla temizle. Yoğun gürültüde (>= IMPULSE_HEAVY_FRAC) koşulsuz. Ara bölgede
    yalıtılmış pikseller tarama deseni / ince ızgara da olabilir ve medyan küçük yazıyı siler; bu yüzden
    yalnızca OCR tanıma puanı belirgin artıyorsa uygulanır (use_ocr=False ise ara bölgede dokunulmaz)."""
    frac = impulse_fraction(img)
    info = {"impulse_frac": round(frac, 4)}
    if frac < IMPULSE_MIN_FRAC:
        return img, info
    if frac >= IMPULSE_HEAVY_FRAC:
        den = cv2.medianBlur(img, 5)
        if use_ocr:  # titreşimli (dither) baskı da bu aralığa düşebilir: medyan yazıyı siliyorsa uygulama
            before, after = recognition_score(_work_size(img)), recognition_score(_work_size(den))
            info.update(rec_before=round(before, 1), rec_after=round(after, 1))
            if before > 0 and after < 0.8 * before:
                return img, info
        info["median_ksize"] = 5
        return den, info
    if not use_ocr:
        return img, info
    den = cv2.medianBlur(img, 3)
    before, after = recognition_score(_work_size(img)), recognition_score(_work_size(den))
    info.update(rec_before=round(before, 1), rec_after=round(after, 1))
    if after >= DENOISE_MIN_GAIN * before + 1.0:
        info["median_ksize"] = 3
        return den, info
    return img, info


# ---------------------------------------------------------------- yönelim
def transform(img: np.ndarray, flip: str, angle: int) -> np.ndarray:
    out = cv2.flip(img, 1) if flip == "horizontal" else img
    k = int(round(angle / 90)) % 4
    return np.ascontiguousarray(np.rot90(out, k)) if k else out


def angle_votes(img: np.ndarray) -> dict:
    """Metin satırlarından dönme oyları: {0, 90, 180, 270: ağırlık}. Anahtar = görseli dik getirmek için
    saat yönünün tersine uygulanacak açı. Yalnızca tespit + açı sınıflayıcı çalışır (tanıma yok; hızlı).
    Motor yoksa ya da iç arayüz değiştiyse boş oy döner (yönelim "bilinmiyor" sayılır)."""
    votes = {0: 0.0, 90: 0.0, 180: 0.0, 270: 0.0}
    try:
        from tools.ocr import _rapid_engine
        bgr = as_bgr(img)
        with _rapid_engine() as eng:
            boxes, _ = eng.text_detector(bgr)
            if boxes is None or len(boxes) < 1:
                return votes
            crops = eng.get_crop_img_list(bgr, boxes)  # dik kutular (h >= 1.5w) burada 90 derece çevrilir
            _, cls, _ = eng.text_cls([c.copy() for c in crops])
    except Exception:  # noqa: BLE001 - motor yok / arayüz farklı: teşhis yapılamaz
        return votes
    side = float(max(bgr.shape[:2]))
    for box, res in zip(boxes, cls):
        b = np.asarray(box, dtype=float)
        w = max(np.linalg.norm(b[0] - b[1]), np.linalg.norm(b[2] - b[3]))
        h = max(np.linalg.norm(b[0] - b[3]), np.linalg.norm(b[1] - b[2]))
        if max(w, h) < 2.5 * min(w, h):
            continue  # tek harf / kare kutu: yön bilgisi taşımaz
        try:
            label, score = int(str(res[0])), float(res[1])
        except (TypeError, ValueError, IndexError):
            continue
        tall = h >= 1.5 * w
        key = (90 if label == 0 else 270) if tall else (0 if label == 0 else 180)
        votes[key] += score * max(w, h) / side
    return votes


def _purity(votes: dict) -> float:
    total = sum(votes.values())
    return max(votes.values()) / total if total > 0 else 0.0


def pick_angle(votes: dict) -> int:
    total = sum(votes.values())
    if total <= 0:
        return 0
    best = max(votes, key=votes.get)
    if votes[best] < ROT_MIN_WEIGHT or votes[best] < ROT_MIN_SHARE * total:
        return 0
    return int(best)


def recognition_score(img: np.ndarray) -> float:
    """Güvenle okunan harf/rakam miktarı: sum(güven x harf-rakam sayısı), güven >= 0.5 ve en az 2 karakter."""
    from tools.ocr import run_ocr
    try:
        lines = run_ocr(img, min_conf=0.5)
    except Exception:  # noqa: BLE001
        return 0.0
    s = 0.0
    for l in lines:
        n = sum(ch.isalnum() for ch in l["text"])
        if n >= 2:
            s += l["conf"] * n
    return s


def _work_size(img: np.ndarray) -> np.ndarray:
    """Teşhis çözünürlüğü: uzun kenar en fazla ORIENT_SIDE; küçük görseller 2x büyütülür."""
    h, w = img.shape[:2]
    s = min(1.0, ORIENT_SIDE / max(h, w))
    if max(h, w) < ORIENT_MIN_SIDE:
        s = 2.0
    if abs(s - 1.0) < 1e-3:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)


def detect_orientation(img: np.ndarray) -> tuple[str, int, dict]:
    """-> (flip, açı, kanıt). Önce ayna kararı (tanıma puanı), sonra seçilen tarafta dönme (açı oyları).
    Açı oyu çıkmasa da (tek satırlık küçük kesit: tespit modeli kutu bulamaz) ayna kararı denenir."""
    small = _work_size(img)
    mirrored = cv2.flip(small, 1)
    v_plain, v_mirror = angle_votes(small), angle_votes(mirrored)
    info = {"votes": {k: round(float(v), 2) for k, v in v_plain.items()},
            "votes_mirrored": {k: round(float(v), 2) for k, v in v_mirror.items()}}
    r_plain, r_mirror = recognition_score(small), recognition_score(mirrored)
    info.update(rec=round(r_plain, 1), rec_mirrored=round(r_mirror, 1))
    gain = r_mirror - r_plain
    pur_plain, pur_mirror = _purity(v_plain), _purity(v_mirror)
    # Ayna kanıtı iki yoldan: (A) aynalı okuma belirgin daha çok metin tanıyor; (B) tanıma en azından aynalıdan
    # yana VE açı oyları aynalı tarafta belirgin daha tutarlı. (B) simetrik harfli kısa/büyük harf yazılar için:
    # ters yazı da "okunur" ama açı sınıflayıcı onu yarı yarıya baş aşağı sanar (oylar dağılır).
    strong = gain >= MIRROR_MIN_GAIN and r_mirror >= MIRROR_RATIO * r_plain
    consistent = (gain >= MIRROR_SOFT_GAIN and pur_mirror - pur_plain >= MIRROR_PURITY_GAIN
                  and max(v_mirror.values()) >= ROT_MIN_WEIGHT)
    if strong or consistent:
        return "horizontal", pick_angle(v_mirror), info
    angle = pick_angle(v_plain)
    if angle and r_mirror > r_plain and pur_mirror > pur_plain:
        # dönme oyu var ama görsel aynalı da olabilir (ters yazı baş aşağı sanılır): kararsız, dokunma
        info["ambiguous"] = True
        angle = 0
    return "none", angle, info


# ---------------------------------------------------------------- ana giriş + önbellek
_CACHE: "OrderedDict[tuple, Restored]" = OrderedDict()
_CACHE_MAX = 16
_CACHE_LOCK = threading.Lock()


def restore(image: np.ndarray, orientation: bool = True) -> Restored:
    """Görseli teşhis edip onar. orientation=False: yalnızca pozlama + gürültü (sayım gibi yönden bağımsız işler)."""
    key = (image.shape, str(image.dtype), bool(orientation),
           hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=16).digest())
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    res = _restore(image, orientation)
    with _CACHE_LOCK:
        _CACHE[key] = res
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return res


def _restore(image: np.ndarray, orientation: bool) -> Restored:
    steps, info = [], {}
    img, li = fix_levels(image)
    info["levels"] = li
    if "gain" in li:
        steps.append(f"levels x{li['gain']:g}")
    img, ni = fix_impulse_noise(img, use_ocr=orientation)
    info["noise"] = ni
    if "median_ksize" in ni:
        steps.append(f"median{ni['median_ksize']}")
    flip, angle = "none", 0
    if orientation:
        flip, angle, oi = detect_orientation(img)
        info["orientation"] = oi
        if flip != "none":
            steps.append("flip horizontal")
        if angle:
            steps.append(f"rotate {angle}")
        if flip != "none" or angle:
            img = transform(img, flip, angle)
    return Restored(image=img, steps=steps, flip=flip, angle=angle, info=info)
