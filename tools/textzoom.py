"""Metin yakınlaştırma: zoom_text.

Sorun: planner görseli 1568 px'e küçültülmüş görür; 3840 px'lik fotoğraftaki plaka, fiş toplamı ya da tabela
okunamaz. Planner'ın kendisi kutu tahmin edip crop -> resize -> enhance -> ocr zinciri kurması (her adım ayrı bir
koordinat tahmini, 6 adımlık bütçe) çoğu zaman tek crop'la bitiyordu. Bu araç tek çağrıda:

1. Metni TAM çözünürlükte bulur: önce tüm alan ~1280 px'te taranır (büyük yazı + dedektörün olasılık haritası);
   haritada kutuya dönüşmemiş ya da küçük kalan lekelerin çevresi tam çözünürlüklü karolarda yeniden taranır
   (karo sayısı sınırlı). Motor: tools/ocr.py havuzundaki RapidOCR (yeni motor yaratılmaz).
2. Satırları tam çözünürlükteki kesitten tanır; satırları bölgelere gruplar.
3. Yön: tools/quality.py'nin satır bazlı oylaması (aynı kesit 4 yönde yeniden tanınır). Önce görselin genel
   yönü (en büyük satırlarla), sonra seçilen her bölge için ayrı karar; yalnız orta/yüksek güvende uygulanır ve
   metinde yazılır. Sessiz çevirme yok.
4. Bölgeleri sıralar (isteğe bağlı `query` ile düz metin benzerliği; LLM yok) ve en iyi K bölgenin kontakt
   tabakasını (montaj) üretir: kenar paylı kesit, okunur satır yüksekliğine büyütme, hafif kontrast germe,
   bölgede tuz-biber gürültüsü ölçülürse 3x3 medyan; her kesitin üstünde metin listesindeki numara.
   Sorguyla eşleşen yatay bölgeye aynı satırın devamı eklenir (etiket + değer; aradaki boşluk atılır).
   Yön kararı çıkmayan bölgede bir yön belirgin biçimde daha iyi okunuyorsa ikinci görünüm [n'] eklenir.
5. Süre: normal yükte 4000 px fotoğrafta ~1-4 sn. Makine yüklüyse isteğe bağlı aşamalar (karolar, yön, kalan
   satırların okunması) T_* sürelerinden sonra atlanır ve gözlemde yazılır: aracın 20 sn sınırı aşılmasın.

Montaj YALNIZ GÖSTERİMDİR (data["_display_only"]): planner onu görür, sonraki araçlar önceki çalışma görselinde
çalışır. Gerekçe: montaj yapay bir kolajdır; koordinatları hiçbir görsele karşılık gelmez. Çalışma görseli
olsaydı planner'ın sonraki crop/ocr kutuları (ve bu aracın döndürdüğü bölge kutuları) yanlış görsele
uygulanırdı. Bölge kutuları çalışma görselinin çerçevesinde döner; planner gerekirse o kutuyu crop eder.
"""
from __future__ import annotations

import difflib
import re
import time
import unicodedata
from typing import Optional

import cv2
import numpy as np

from common.types import Observation, Tool
from tools._cv import as_bgr, as_gray, box_props, clamp_box, num
from tools._frame import coord_note, fbox

# ---------------------------------------------------------------- sınırlar (süre garantisi)
COARSE_SIDE = 1280        # kaba tarama: uzun kenar (dedektör kısa kenarı en az 736'ya kendisi büyütür)
DET_MIN_SIDE = 736        # RapidOCR dedektörünün kısa kenar alt sınırı (config: limit_side_len, limit_type=min)
FINE_TILE = 768           # tam çözünürlük karo kenarı (dedektör onu ölçeklemeden işler)
MAX_FINE_TILES = 4        # en fazla karo: ~0.6 MP x 4; dedektör ~1.5-2 s/MP (2 iş parçacığı)
REFINE_MAX_SCALE = 0.8    # kaba ölçek bundan büyükse (görsel ~1600 px'ten küçük) karo gerekmez
REFINE_SMALL_PX = 12      # kaba ölçekte kısa kenarı bundan küçük leke/kutu "küçük yazı" sayılır
PROB_THRESH = 0.3         # olasılık haritası eşiği (DB varsayılanı)
MAX_LINES = 60            # tanınacak en fazla satır
ORIENT_LINES = 6          # genel yön için oylanan en büyük satırlar (x4 yön)
REGION_VOTE_LINES = 2     # bölge yönü için bölge başına oylanan satır
REGION_VOTE_MAX_CONF = 0.85  # okuması bundan güvenli bölge için yeni yön oyu okunmaz
ALT_MARGIN = 0.15         # ikinci görünüm: ortalama güven farkı (quality.VOTE_MIN_MARGIN ile aynı)
VOTE_MAX_ASPECT = 8       # yön oyu parçasının en büyük en/boy oranı
# Süre: yük altındaki makinede (diğer koşular) tanıma 5-10 kat yavaşlayabiliyor. Araç zaman aşımı 20 sn; isteğe
# bağlı aşamalar bu sürelerden sonra atlanır ve gözlemde yazılır (normal yükte hiçbiri devreye girmez).
T_TILES = 5.0             # karo taraması bu süreden sonra başlamaz
T_ORIENT = 7.0            # genel yön oylaması
T_READ = 10.0             # satır okuma (öbek öbek)
READ_CHUNK = 8            # okuma öbeği (süre denetimi öbekler arasında)
T_EXTRA = 10.0            # bölge yönü, ikinci görünüm
MAX_REGION_LINES = 8      # daha uzun bölgeler ardışık satır öbeklerine bölünür
DEFAULT_K, MAX_K = 6, 10
VIEW_SIDE = 1568          # planner'ın gördüğü uzun kenar (llm.max_image_side, Claude)
MONTAGE_W = 1560          # montaj planner'a küçültülmeden gitsin
MONTAGE_H = 1560
TARGET_LINE_H = 56        # montajda dedektör kutusu yüksekliği (px; kutu yazıdan ~1.5 kat yüksek: harfler ~36 px)
MIN_LINE_H = 26           # sığdırmak için küçültmede inilecek en düşük satır yüksekliği
MAX_UPSCALE = 6.0
MAX_TILE_H = 520          # tek bölge kesitinin montajdaki en büyük yüksekliği
LABEL_H = 24
GAP = 8
MIN_TEXT_PX = 5           # bundan alçak satırlar gürültü
OBS_BUDGET = 690          # gözlem metni üst sınırı (data ~60-110 karakter ekler; planner 800 görür)
TEXT_CHARS = 40           # gözlem metninde bölge başına en fazla karakter

# quality.FIXES sırası: 0 none/0, 1 none/90, 2 none/180, 3 none/270, 4 h/0, 5 h/90, 6 h/180, 7 h/270
H_OPTS = (0, 2, 4, 6)
V_OPTS = (1, 3, 5, 7)


# ---------------------------------------------------------------- dedektör
def _detect(eng, img: np.ndarray, want_map: bool = False):
    """Dedektörü çalıştır: -> (dörtgenler [N,4,2] img pikselinde, olasılık haritası img boyutunda ya da None).
    Harita için RapidOCR'ın ön/son işlemi burada tekrarlanır; kütüphane iç yapısı değişirse haritasız çağrıya
    düşülür (yalnız karo seçimi kaybolur)."""
    det = eng.text_detector
    det.postprocess_op.box_thresh = 0.5   # ocr aracıyla aynı durum (motor paylaşılıyor)
    det.postprocess_op.unclip_ratio = 1.6
    if want_map:
        try:
            from rapidocr_onnxruntime.ch_ppocr_v3_det.utils import transform
            x, shape = transform({"image": img}, det.preprocess_op)
            preds = det.infer(np.expand_dims(x, 0).astype(np.float32))[0]
            post = det.postprocess_op(preds, np.expand_dims(shape, 0))
            boxes = det.filter_tag_det_res(post[0]["points"], img.shape[:2])
            pm = cv2.resize(preds[0, 0].astype(np.float32), (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
            return np.asarray(boxes, dtype=np.float32).reshape(-1, 4, 2), pm
        except Exception:  # noqa: BLE001 - kütüphane sürümü farklı
            pass
    boxes, _ = det(img)
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 4, 2), np.float32), None
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4, 2), None


def _pad_small(img: np.ndarray) -> np.ndarray:
    """Küçük ve uzun görseli kareye yakın tuvale koy: dedektör kısa kenarı 736'ya büyüttüğü için 142x31'lik bir
    şerit 3371x736 olurdu (yavaş). Dolgu rengi kenar medyanı; yazı sol üstte kalır (koordinat değişmez)."""
    h, w = img.shape[:2]
    if min(h, w) >= DET_MIN_SIDE or max(h, w) / max(1, min(h, w)) < 1.5:
        return img
    side = min(max(h, w), DET_MIN_SIDE)
    nh, nw = max(h, side if h < w else h), max(w, side if w < h else w)
    border = np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]), axis=0)
    out = np.empty((nh, nw, 3), np.uint8)
    out[:] = np.asarray(border, dtype=np.uint8)
    out[:h, :w] = img
    return out


def _quad_dims(q: np.ndarray) -> tuple[float, float]:
    w = max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3]))
    h = max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]))
    return float(w), float(h)


def _aabb(q: np.ndarray) -> list[float]:
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def _cover(a: list[float], b: list[float]) -> float:
    """a'nın alanının b ile örtüşen oranı."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, (a[2] - a[0]) * (a[3] - a[1]))


def _fine_tiles(pm: Optional[np.ndarray], coarse_boxes: list[list[float]], scale: float, W: int, H: int
                ) -> tuple[list[tuple[int, int, int, int]], int]:
    """Kaba olasılık haritasındaki küçük ya da kutuya dönüşmemiş lekelerin çevresine tam çözünürlük karoları.
    -> (karolar tam çözünürlükte, karo dışında kalan leke sayısı)"""
    if pm is None or scale > REFINE_MAX_SCALE:
        return [], 0
    mask = (pm > PROB_THRESH).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    masses = np.bincount(lab.ravel(), weights=pm.ravel(), minlength=n)   # leke başına olasılık toplamı
    cands = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 4:
            continue
        b = [x / scale, y / scale, (x + w) / scale, (y + h) / scale]
        small = min(w, h) < REFINE_SMALL_PX
        boxed = any(_cover(b, cb) > 0.5 for cb in coarse_boxes)
        if boxed and not small:
            continue
        mass = float(masses[i])
        cands.append((mass, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    cands.sort(key=lambda c: -c[0])
    tiles: list[tuple[int, int, int, int]] = []
    left = 0
    T = FINE_TILE
    for _, cx, cy in cands:
        if any(t[0] + 24 <= cx <= t[2] - 24 and t[1] + 24 <= cy <= t[3] - 24 for t in tiles):
            continue
        if len(tiles) >= MAX_FINE_TILES:
            left += 1
            continue
        x0 = int(min(max(0, cx - T / 2), max(0, W - T)))
        y0 = int(min(max(0, cy - T / 2), max(0, H - T)))
        tiles.append((x0, y0, min(W, x0 + T), min(H, y0 + T)))
    return tiles, left


def detect_lines(img: np.ndarray, t0: Optional[float] = None) -> tuple[list[dict], dict]:
    """Tam çözünürlükte metin satırı dörtgenleri. -> (satırlar [{"quad", "box", "h", "vertical"}], bilgi)"""
    from tools.ocr import _rapid_engine
    H, W = img.shape[:2]
    scale = min(1.0, COARSE_SIDE / max(H, W))
    small = img if scale >= 1.0 else cv2.resize(img, (max(1, round(W * scale)), max(1, round(H * scale))),
                                                 interpolation=cv2.INTER_AREA)
    padded = _pad_small(small)
    info = {"scale": round(scale, 3), "tiles": 0, "tiles_skipped": 0}
    with _rapid_engine() as eng:
        q, pm = _detect(eng, padded, want_map=scale <= REFINE_MAX_SCALE)
        if pm is not None:
            pm = pm[:small.shape[0], :small.shape[1]]
        coarse = [qq / scale for qq in q]
        coarse = [c for c in coarse if c[:, 0].min() < W and c[:, 1].min() < H]   # dolgu alanı
        tiles, left = _fine_tiles(pm, [_aabb(c) for c in coarse], scale, W, H)
        fine: list[np.ndarray] = []
        t0 = time.time() if t0 is None else t0
        for n_done, (x0, y0, x1, y1) in enumerate(tiles):
            if time.time() - t0 > T_TILES:
                info["time_limited"] = info.get("time_limited", []) + [f"{len(tiles) - n_done} zoom tiles"]
                left += len(tiles) - n_done
                tiles = tiles[:n_done]
                break
            fq, _ = _detect(eng, _pad_small(img[y0:y1, x0:x1]))
            for qq in fq:
                qq = qq + np.float32([x0, y0])
                b = _aabb(qq)
                if b[0] >= x1 or b[1] >= y1:
                    continue
                # karo kenarına yapışık satır kesik olabilir (görsel kenarı değilse): kaba kutu varsa o kalır
                cut = ((b[0] <= x0 + 3 and x0 > 0) or (b[1] <= y0 + 3 and y0 > 0) or
                       (b[2] >= x1 - 3 and x1 < W) or (b[3] >= y1 - 3 and y1 < H))
                if cut and any(_cover(b, _aabb(c)) > 0.3 for c in coarse):
                    continue
                fine.append(qq)
        info["tiles"], info["tiles_skipped"] = len(tiles), left
    # birleştir: karo satırları önce (tam çözünürlük); büyük kısmı örtülen satır atılır
    lines, kept = [], []
    for src, quads in (("fine", fine), ("coarse", coarse)):
        for qq in sorted(quads, key=lambda c: -np.prod(_quad_dims(c))):
            qq = np.clip(qq, 0, [W - 1, H - 1]).astype(np.float32)
            b = _aabb(qq)
            if any(_cover(b, k) > 0.6 or _cover(k, b) > 0.85 for k in kept):
                continue
            w, h = _quad_dims(qq)
            th = min(w, h)
            if th < MIN_TEXT_PX:
                continue
            kept.append(b)
            lines.append({"quad": qq, "box": b, "h": th, "vertical": h > 1.5 * w, "squareish": max(w, h) < 1.5 * th,
                          "src": src})
    info["n_found"] = len(lines)
    return lines, info


# ---------------------------------------------------------------- tanıma ve yön
def _crop_line(img: np.ndarray, quad: np.ndarray) -> Optional[np.ndarray]:
    from tools.quality import _crop_quad
    q = _crop_quad(img, quad, pad=0.08)
    return None if q is None else as_bgr(q)


def _unstack(patch: np.ndarray) -> Optional[np.ndarray]:
    """Dikey (üst üste dizili) Çince/Japonca sütunu yatay satıra çevir: kare hücrelere kes, yan yana diz.
    Tanıma modeli yalnız yatay satır okur; sütunu 90 derece döndürmek karakterleri yan yatırır."""
    h, w = patch.shape[:2]
    n = int(round(h / max(1, w)))
    if n < 2:
        return None
    cell = h / n
    cells = [cv2.resize(patch[int(i * cell):int((i + 1) * cell)], (w, w)) for i in range(n)]
    return np.hstack(cells)


def _variant(patch: np.ndarray, opt: int) -> np.ndarray:
    from tools.quality import FIXES, apply_fix
    return apply_fix(patch, *FIXES[opt])


class _Reader:
    """Satır kesitlerini tanır; (satır, düzeltme) sonuçlarını önbellekte tutar (aynı kesit iki kez okunmaz).
    Yön oyları için kesitin ortasından en/boy oranı VOTE_MAX_ASPECT'i aşmayan parça kullanılır (anahtar
    ("v", düzeltme)): tanıma süresi genişlikle artar, yön kararı için birkaç karakter yeter."""

    def __init__(self, eng, img: np.ndarray, lines: list[dict]):
        self.eng, self.img, self.lines = eng, img, lines
        self.patches: dict[int, Optional[np.ndarray]] = {}
        self.res: dict[tuple[int, object], tuple[str, float]] = {}

    def patch(self, i: int) -> Optional[np.ndarray]:
        if i not in self.patches:
            self.patches[i] = _crop_line(self.img, self.lines[i]["quad"])
        return self.patches[i]

    def _make(self, i: int, opt) -> Optional[np.ndarray]:
        p = self.patch(i)
        if p is None:
            return None
        if isinstance(opt, tuple):   # ("v", düzeltme): yön oyu için kısaltılmış parça
            opt = opt[1]
            h, w = p.shape[:2]
            if w >= h and w > VOTE_MAX_ASPECT * h:
                x0 = (w - VOTE_MAX_ASPECT * h) // 2
                p = p[:, x0:x0 + VOTE_MAX_ASPECT * h]
            elif h > w and h > VOTE_MAX_ASPECT * w:
                y0 = (h - VOTE_MAX_ASPECT * w) // 2
                p = p[y0:y0 + VOTE_MAX_ASPECT * w]
        v = _unstack(p) if opt == "stack" else _variant(p, opt)
        return None if v is None or min(v.shape[:2]) < 2 else np.ascontiguousarray(v)

    def need(self, pairs: list[tuple[int, object]]) -> None:
        todo, imgs = [], []
        for i, opt in pairs:
            if (i, opt) in self.res or (i, opt) in todo:
                continue
            v = self._make(i, opt)
            if v is None:
                self.res[(i, opt)] = ("", 0.0)
                continue
            todo.append((i, opt))
            imgs.append(v)
        if imgs:
            rec, _ = self.eng.text_recognizer(imgs)
            for key, (text, conf) in zip(todo, rec):
                self.res[key] = (str(text), float(conf))

    def get(self, i: int, opt) -> tuple[str, float]:
        return self.res.get((i, opt), ("", 0.0))

    def read(self, i: int) -> bool:
        return any(k[0] == i and not isinstance(k[1], tuple) for k in self.res)


def _opts(line: dict) -> tuple[int, ...]:
    return V_OPTS if line["vertical"] else H_OPTS


def _vote_lines(rd: _Reader, idx: list[int]) -> list[dict]:
    """quality._decide'ın beklediği biçim: [{"vertical", "res": {düzeltme: (metin, güven)}}]."""
    return [{"vertical": rd.lines[i]["vertical"], "res": {o: rd.get(i, ("v", o)) for o in _opts(rd.lines[i])}}
            for i in idx if not rd.lines[i]["squareish"]]


def _vote_pairs(lines: list[dict], idx: list[int]) -> list[tuple[int, object]]:
    return [(i, ("v", o)) for i in idx if not lines[i]["squareish"] for o in _opts(lines[i])]


def _decide(rd: _Reader, idx: list[int]) -> dict:
    from tools.quality import _decide as q_decide
    lines = _vote_lines(rd, idx)
    return q_decide(lines, {"n_boxes": len(idx)}) if lines else {"verdict": "no_text", "confidence": "none"}


def _alt_hint(rd: _Reader, idx: list[int], o: dict) -> Optional[int]:
    """Güvenli karar yokken ikinci görünüm için düzeltme: quality'nin zayıf ipucu ya da (oy çıkmadıysa) satırların
    ortalama güveninin olduğu gibi okumadan ALT_MARGIN kadar yüksek olduğu yön. Tanıma modeli ayna yazıyı da
    çoğu zaman güvenle okuduğu için bu tek başına karar değildir; planner iki görünümü karşılaştırır."""
    from tools.quality import FIXES
    if o.get("flip") is not None and (o["flip"], o["angle"]) != ("none", 0) and o.get("n_voting", 0) >= 1:
        return FIXES.index((o["flip"], o["angle"]))
    hs = [i for i in idx if not rd.lines[i]["vertical"] and not rd.lines[i]["squareish"]]
    if not hs:
        return None
    mean = {opt: float(np.mean([rd.get(i, ("v", opt))[1] for i in hs])) for opt in H_OPTS}
    best = max(H_OPTS, key=lambda opt: mean[opt])
    if best != 0 and mean[best] >= 0.6 and mean[best] - mean[0] >= ALT_MARGIN:
        return best
    return None


def _confident(o: dict) -> bool:
    return o.get("verdict") in ("fix", "upright") and o.get("confidence") in ("high", "medium")


def _fix_opt(o: dict) -> Optional[int]:
    """Kararın düzeltme indeksi (FIXES içinde) ya da None."""
    from tools.quality import FIXES
    if not _confident(o):
        return None
    return FIXES.index((o["flip"], o["angle"]))


def _line_reading(rd: _Reader, i: int, fix: Optional[int]) -> tuple[str, float, object]:
    """Satırın okuması: güvenli bir yön kararı varsa o düzeltmeyle; yoksa yataysa olduğu gibi, dikeyse
    90/270 döndürme ya da sütun açma (çevirme yok) arasından en güvenlisi."""
    ln = rd.lines[i]
    if fix is not None and fix in _opts(ln):
        t, c = rd.get(i, fix)
        return t, c, fix
    if not ln["vertical"]:
        t, c = rd.get(i, 0)
        return t, c, 0
    best = max(((*rd.get(i, o), o) for o in (1, 3, "stack")), key=lambda r: r[1])
    return best


# ---------------------------------------------------------------- bölgeler
def group_lines(lines: list[dict]) -> list[list[int]]:
    """Yakın satırları bölgelere birleştir (aynı yön, benzer yükseklik, aynı satırda ya da üst üste)."""
    n = len(lines)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(n):
        for b in range(a + 1, n):
            A, B = lines[a], lines[b]
            if A["vertical"] != B["vertical"]:
                continue
            ha, hb = A["h"], B["h"]
            if max(ha, hb) / max(1.0, min(ha, hb)) > 1.8:
                continue
            h = min(ha, hb)
            ax1, ay1, ax2, ay2 = A["box"]
            bx1, by1, bx2, by2 = B["box"]
            if A["vertical"]:   # eksenleri değiştir: sütunlar yan yana
                ax1, ay1, ax2, ay2, bx1, by1, bx2, by2 = ay1, ax1, ay2, ax2, by1, bx1, by2, bx2
            gap_x = max(bx1 - ax2, ax1 - bx2)
            gap_y = max(by1 - ay2, ay1 - by2)
            same_row = abs((ay1 + ay2) / 2 - (by1 + by2) / 2) <= 0.45 * h and gap_x <= 1.6 * max(ha, hb)
            stacked = gap_y <= 0.8 * h and gap_x <= 0.5 * h
            if same_row or stacked:
                parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for g in groups.values():
        vert = lines[g[0]]["vertical"]
        key = (lambda i: (lines[i]["box"][0], lines[i]["box"][1])) if vert else \
              (lambda i: (lines[i]["box"][1], lines[i]["box"][0]))
        g.sort(key=key)
        if len(g) <= MAX_REGION_LINES:
            out.append(g)
        else:
            out += [g[k:k + MAX_REGION_LINES] for k in range(0, len(g), MAX_REGION_LINES)]
    return out


def _rows(lines: list[dict], idx: list[int]) -> list[list[int]]:
    """Bölge satırlarını okuma sırasına göre satır öbeklerine ayır."""
    vert = lines[idx[0]]["vertical"]
    a = 0 if vert else 1
    order = sorted(idx, key=lambda i: (lines[i]["box"][a] + lines[i]["box"][a + 2]) / 2)
    rows: list[list[int]] = []
    for i in order:
        c = (lines[i]["box"][a] + lines[i]["box"][a + 2]) / 2
        if rows:
            pc = np.mean([(lines[j]["box"][a] + lines[j]["box"][a + 2]) / 2 for j in rows[-1]])
            if abs(c - pc) <= 0.5 * lines[i]["h"]:
                rows[-1].append(i)
                continue
        rows.append([i])
    b = 1 - a
    return [sorted(r, key=lambda i: lines[i]["box"][b]) for r in rows]


_PUNCT = re.compile(r"[\s\W_]+", re.UNICODE)
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    return _PUNCT.sub("", s)


def similarity(query: str, text: str) -> float:
    """Sorgu ile metin arasındaki düz metin benzerliği (0-1): sorgunun metin içindeki en iyi bulanık eşleşmesi
    (kısmi oran). Boşluk/noktalama/büyük-küçük harf yok sayılır; LLM yok."""
    q, t = norm_text(query), norm_text(text)
    if not q or not t:
        return 0.0
    if q in t:
        # tam sözcük eşleşmesi önde: 'TOTAL' sorgusunda 'TOTAL 12.42' > 'Subtotal 11.50' (CJK'de sözcük sınırı yok)
        if _CJK.search(q):
            return 1.0
        words = set(_TOKEN.findall(unicodedata.normalize("NFKC", text).lower()))
        qw = _TOKEN.findall(unicodedata.normalize("NFKC", query).lower())
        return 1.0 if qw and all(w in words for w in qw) else 0.9
    sm = difflib.SequenceMatcher(None, q, t[:400], autojunk=False)
    if len(t) <= len(q):
        return sm.ratio()
    best = 0.0
    n = len(q)
    for blk in sm.get_matching_blocks():
        start = max(0, blk.b - blk.a)
        for s in {start, max(0, min(len(t) - n, start))}:
            r = difflib.SequenceMatcher(None, q, t[s:s + n], autojunk=False).ratio()
            best = max(best, r)
    # birden çok sözcüklü sorgu: sözcüklerin ortalama en iyi eşleşmesi
    words = [w for w in re.split(r"\s+", query.strip()) if norm_text(w)]
    if len(words) > 1:
        best = max(best, float(np.mean([similarity(w, text) for w in words])))
    return best


# ---------------------------------------------------------------- montaj
def _impulse_noisy(gray: np.ndarray) -> tuple[bool, bool]:
    from tools.quality import IMPULSE_HEAVY_RES, IMPULSE_MIN_ISO, impulse_noise
    if min(gray.shape) < 8:
        return False, False
    m = impulse_noise(gray)
    heavy = m["res"] >= IMPULSE_HEAVY_RES
    return m["iso"] >= IMPULSE_MIN_ISO or heavy, heavy


def enhance_tile(tile: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Hafif iyileştirme: kesitte tuz-biber ölçülürse 3x3 medyan (fiş rakamlarında seçici medyandan belirgin
    biçimde okunur: ocr_20 ölçümü), sonra yalnız parlaklık kanalında (LAB L) yüzdelik germe: renk tonu korunur
    (quality.percentile_stretch convertScaleAbs kullanıyor; renkli kesitte negatif değerler mutlak alınıp tonu
    bozuyordu)."""
    notes = []
    noisy, _ = _impulse_noisy(as_gray(tile))
    out = as_bgr(tile)
    if noisy:
        out = cv2.medianBlur(out, 3)
        notes.append("denoised")
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    # aralık medyanlı kopyadan: kalan tek tük beyaz/siyah noktalar üst/alt yüzdeliği kaydırmasın
    lo, hi = (float(v) for v in np.percentile(cv2.medianBlur(L, 3), [1, 99]))
    if 8 <= hi - lo < 200:
        a = 255.0 / (hi - lo)
        lab[:, :, 0] = np.clip((L.astype(np.float32) - lo) * a, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        notes.append("contrast")
    return out, notes


def _ascii(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if ch.isascii())


def build_montage(tiles: list[dict]) -> tuple[Optional[np.ndarray], int]:
    """Kesitleri raf yerleşimiyle tek görsele diz. tiles: [{"img", "label", "line_h"}] sıralı.
    Montaj MONTAGE_W x MONTAGE_H'yi aşmasın diye önce ölçek küçültülür (satır yüksekliği MIN_LINE_H'ye kadar),
    yine sığmazsa sondaki kesitler atılır. -> (montaj, gösterilen kesit sayısı)"""
    if not tiles:
        return None, 0

    def layout(imgs):
        x = y = GAP
        row_h = 0
        pos = []
        for im in imgs:
            w, h = im.shape[1], im.shape[0] + LABEL_H
            if x + w + GAP > MONTAGE_W and x > GAP:
                x, y = GAP, y + row_h + GAP
                row_h = 0
            pos.append((x, y))
            x += w + GAP
            row_h = max(row_h, h)
        return pos, y + row_h + GAP

    for factor in (1.0, 0.85, 0.7, 0.6):
        imgs = []
        for t in tiles:
            f = factor if t["line_h"] * factor >= MIN_LINE_H else max(1.0, MIN_LINE_H / max(1.0, t["line_h"]))
            f = min(f, 1.0)
            im = t["img"] if f >= 0.999 else cv2.resize(t["img"], None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            imgs.append(im)
        n = len(imgs)
        while n > 0:
            pos, total_h = layout(imgs[:n])
            if total_h <= MONTAGE_H:
                break
            n -= 1
        if n == len(imgs) or factor == 0.6:
            break
    n = max(n, 1)
    pos, total_h = layout(imgs[:n])
    width = min(MONTAGE_W, max(p[0] + im.shape[1] for p, im in zip(pos, imgs[:n])) + GAP)
    canvas = np.full((min(total_h, MONTAGE_H), width, 3), 235, np.uint8)
    for (x, y), im, t in zip(pos, imgs[:n], tiles[:n]):
        h, w = im.shape[:2]
        h = min(h, canvas.shape[0] - y - LABEL_H)
        w = min(w, canvas.shape[1] - x)
        if h <= 0 or w <= 0:
            continue
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + LABEL_H - 2), (255, 255, 255), -1)
        cv2.putText(canvas, _ascii(t["label"]), (x + 4, y + LABEL_H - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 200), 2, cv2.LINE_AA)
        canvas[y + LABEL_H:y + LABEL_H + h, x:x + w] = as_bgr(im)[:h, :w]
        cv2.rectangle(canvas, (x - 1, y + LABEL_H - 1), (x + w, y + LABEL_H + h), (120, 120, 120), 1)
    return canvas, n


def _segments(lines: list[dict], idx: list[int], h: float) -> list[tuple[float, float]]:
    """Satır bandındaki yazı öbeklerinin x aralıkları (aradaki boşluk 2.5 satır yüksekliğinden büyükse ayrı)."""
    iv = sorted((lines[i]["box"][0], lines[i]["box"][2]) for i in idx)
    out = [list(iv[0])]
    for a, b in iv[1:]:
        if a - out[-1][1] <= 2.5 * h:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _tile_for(img: np.ndarray, box: list[float], line_h: float, fix: Optional[int], rot: Optional[int],
              segments: Optional[list[tuple[float, float]]] = None) -> tuple[np.ndarray, list[str], float]:
    """Bölge kesiti: pay + yön düzeltmesi + iyileştirme + büyütme. -> (kesit, notlar, montajdaki satır yüksekliği)
    segments: satır bandında yalnız yazılı öbekler kesilip yan yana dizilir (etiket ile değer arasındaki boş alan
    atılır; yoksa geniş bant montaja sığmak için küçülür ve değer okunmaz)."""
    from tools.quality import FIXES, apply_fix
    H, W = img.shape[:2]
    m = max(4.0, 0.5 * line_h)
    y1, y2 = int(max(0, box[1] - m)), int(min(H, box[3] + m))
    if segments and len(segments) > 1:
        parts = []
        for a, b in segments:
            xa, xb = int(max(0, a - m)), int(min(W, b + m))
            if parts:
                parts.append(np.full((y2 - y1, max(3, int(0.3 * line_h)), 3), (40, 40, 200), np.uint8))
            parts.append(as_bgr(img[y1:y2, xa:xb]))
        tile = np.hstack(parts)
    else:
        x1, x2 = int(max(0, box[0] - m)), int(min(W, box[2] + m))
        tile = as_bgr(img[y1:y2, x1:x2])
    if fix is not None:
        tile = apply_fix(tile, *FIXES[fix])
    elif rot:
        tile = np.ascontiguousarray(np.rot90(tile, rot // 90))
    tile, notes = enhance_tile(tile)
    th, tw = tile.shape[:2]
    f = min(MAX_UPSCALE, TARGET_LINE_H / max(1.0, line_h))
    f = min(f, (MONTAGE_W - 2 * GAP) / max(1, tw), MAX_TILE_H / max(1, th))
    f = max(f, 0.05)
    if abs(f - 1) > 0.05:
        tile = cv2.resize(tile, (max(1, round(tw * f)), max(1, round(th * f))),
                          interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
        if f > 1.5:   # büyütme yumuşatır: hafif keskinleştirme
            blur = cv2.GaussianBlur(tile, (0, 0), 1.0)
            tile = cv2.addWeighted(tile, 1.4, blur, -0.4, 0)
    return tile, notes, line_h * f


# ---------------------------------------------------------------- temizleme
NOISE_BLOCK = 32            # yerel tuz-biber ölçümü blok kenarı
NOISE_BLOCK_FRAC = 0.01     # blokta yalıtık uç piksel oranı bundan büyükse blok gürültülü
NOISE_MIN_BLOCKS = 0.03     # gürültülü blokların en az payı (daha azı: ince yazı/nokta, gürültü değil)


def _isolated(gray: np.ndarray) -> np.ndarray:
    """8 komşusunun hepsinden belirgin farklı (yalıtık) pikseller (quality.impulse_noise ile aynı ölçüt)."""
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    gi = gray.astype(np.int16)
    return ((gi - cv2.dilate(gray, k).astype(np.int16)) > 40) | ((cv2.erode(gray, k).astype(np.int16) - gi) > 40)


def local_denoise(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Yalnız gürültülü bloklarda 3x3 medyan. VTC-Bench gürültüyü bazen görselin bir parçasına ekliyor (fişin
    sağ yarısı): tüm görselin ölçüsü (blok medyanı) bunu kaçırıyor. -> (görsel, gürültülü blok payı)"""
    g = as_gray(img)
    h, w = g.shape
    if min(h, w) < 2 * NOISE_BLOCK:
        return img, 0.0
    iso = _isolated(g).astype(np.float32)
    bh, bw = max(1, h // NOISE_BLOCK), max(1, w // NOISE_BLOCK)
    dens = cv2.resize(iso, (bw, bh), interpolation=cv2.INTER_AREA)
    noisy = dens >= NOISE_BLOCK_FRAC
    frac = float(noisy.mean())
    if frac < NOISE_MIN_BLOCKS or int(noisy.sum()) < 4:
        return img, frac
    mask = cv2.resize(cv2.dilate(noisy.astype(np.uint8), np.ones((3, 3), np.uint8)), (w, h),
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    med = cv2.medianBlur(img, 3)
    out = img.copy()
    out[mask] = med[mask]
    return out, frac


def _clean_for_detection(img: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Dedektör ve montaj için temizlenmiş kopya: tuz-biber (yerel ya da yoğunsa tüm görsel), karanlık, düşük
    kontrast, parlama (tools/quality ölçümleriyle). -> (görsel, uygulananlar)"""
    from tools.quality import apply_ops, find_problems, photometry
    probs = find_problems(photometry(img))
    done = []
    heavy = [p for p in probs if p["kind"] == "impulse_noise" and p["apply"].get("smooth")]
    if heavy:
        out, _ = apply_ops(img, heavy)
        done.append("heavy noise: median")
    else:
        out, frac = local_denoise(img)
        if out is not img:
            done.append(f"salt-and-pepper in {frac * 100:.0f}% of the image: median 3 there")
    expo = [p for p in probs if p["kind"] in ("dark", "low_contrast", "overexposed")]
    if expo:
        out, _ = apply_ops(out, expo)
        done += [p["kind"].replace("_", " ") for p in expo]
    return as_bgr(out), done


# ---------------------------------------------------------------- ana akış
def _region_text(rd: _Reader, lines: list[dict], idx: list[int], fix: Optional[int]) -> tuple[str, float]:
    """Bölge metni okuma sırasında. Düzeltme 180 derece / aynalama ise görseldeki sıra da ters çevrilir."""
    from tools.quality import FIXES
    reads = {i: _line_reading(rd, i, fix) for i in idx}
    rows = _rows(lines, idx)
    if fix is not None and not lines[idx[0]]["vertical"]:
        flip, angle = FIXES[fix]
        if (flip == "none" and angle == 180) or (flip == "horizontal" and angle == 0):
            rows = [r[::-1] for r in rows]          # satır içi sağdan sola
        if (flip == "none" and angle == 180) or (flip == "horizontal" and angle == 180):
            rows = rows[::-1]                       # satırlar aşağıdan yukarı
    text = "\n".join(" ".join(reads[i][0] for i in row if reads[i][0]) for row in rows).strip()
    cs = [reads[i][1] for i in idx if reads[i][0]]
    return text, (float(np.mean(cs)) if cs else 0.0)


def _union(lines: list[dict], idx: list[int]) -> list[float]:
    return [min(lines[i]["box"][0] for i in idx), min(lines[i]["box"][1] for i in idx),
            max(lines[i]["box"][2] for i in idx), max(lines[i]["box"][3] for i in idx)]


def _same_row(a: dict, b: dict, tol: float = 0.6) -> bool:
    """b, a satırının (eğimiyle) uzantısında mı? Eğik tabelada satırın devamı birkaç piksel yukarıda/aşağıda kalır."""
    q = a["quad"]
    d = q[1] - q[0]
    slope = float(d[1] / d[0]) if abs(float(d[0])) > 1e-6 else 0.0
    if abs(slope) > 0.6:   # 30 dereceden dik: yatay satır değil
        return False
    ca, cb = q.mean(axis=0), b["quad"].mean(axis=0)
    pred = float(ca[1]) + slope * float(cb[0] - ca[0])
    return abs(float(cb[1]) - pred) <= tol * min(a["h"], b["h"])


def _row_band(lines: list[dict], r: dict) -> list[int]:
    """Sorguyla eşleşen yatay bölgenin satır bandı: aynı satırın (eğimi dahil) diğer parçaları (fiş: 'Total' ...
    '42.50'; form: 'Signature' ... imza; tabela: 'Tel' ... numara). Zincirle büyür, satır
    yüksekliğinin 25 katından uzağa atlamaz (fişte etiket ile değer arası ~20 satır yüksekliği)."""
    idx = list(r["lines"])
    grew = True
    while grew:
        grew = False
        for j, ln in enumerate(lines):
            if j in idx or ln["vertical"]:
                continue
            for i in idx:
                a = lines[i]
                if a["vertical"] or max(ln["h"], a["h"]) / max(1.0, min(ln["h"], a["h"])) > 2.5:
                    continue
                gap = max(ln["box"][0] - a["box"][2], a["box"][0] - ln["box"][2])
                if gap <= 25 * a["h"] and _same_row(a, ln):
                    idx.append(j)
                    grew = True
                    break
    return idx


def _geo_priority(lines: list[dict], g: list[int], seen: float) -> float:
    """Okumadan önceki öncelik (süre sınırında hangi bölgeler önce okunur): görünümde küçük kalan yazı önce."""
    lh = float(np.median([lines[i]["h"] for i in g])) * seen
    return (1.0 if lh < 14 else 0.75 if lh < 24 else 0.5) * min(3, len(g))


def zoom_text(image: np.ndarray, region: Optional[tuple[int, int, int, int]] = None, k: int = DEFAULT_K,
              query: str = "", min_height: float = 0.0) -> dict:
    """Aracın gövdesi (doğrudan çağrı için de). Kutular `image` pikselinde. -> sonuç sözlüğü (+ "montage")."""
    from tools.ocr import _rapid_engine
    from tools.quality import FIXES
    t0 = time.time()
    H0, W0 = image.shape[:2]
    ox, oy = (region[0], region[1]) if region else (0, 0)
    src = as_bgr(image[region[1]:region[3], region[0]:region[2]] if region else image)
    clean, cleaned = _clean_for_detection(src)
    t_clean = time.time() - t0
    lines, info = detect_lines(clean, t0)
    info["t_clean"], info["t_detect"] = round(t_clean, 2), round(time.time() - t0 - t_clean, 2)
    limited: list[str] = list(info.pop("time_limited", []))
    if min_height:
        lines = [ln for ln in lines if ln["h"] >= min_height]
    if not lines and max(src.shape[:2]) <= 160:
        # tek satırlık küçük kesit: dedektör kutu bulamazsa tüm görsel bir satır (ocr aracıyla aynı)
        h, w = src.shape[:2]
        q = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        lines = [{"quad": q, "box": [0, 0, w, h], "h": float(min(w, h)), "vertical": h > 1.5 * w,
                  "squareish": max(w, h) < 1.5 * min(w, h), "src": "whole"}]
    if len(lines) > MAX_LINES:   # büyük satırlar önce (küçük yazının kendisi karolardan gelir)
        info["lines_dropped"] = len(lines) - MAX_LINES
        lines = sorted(lines, key=lambda l: -(l["box"][2] - l["box"][0]) * (l["box"][3] - l["box"][1]))[:MAX_LINES]
    seen = min(1.0, VIEW_SIDE / max(H0, W0))
    k = int(max(1, min(MAX_K, k)))
    groups = group_lines(lines)
    groups.sort(key=lambda g: -_geo_priority(lines, g, seen))
    regions: list[dict] = []
    top: list[dict] = []
    glob: dict = {"verdict": "no_text", "confidence": "none"}
    gfix = None
    with _rapid_engine() as eng:
        rd = _Reader(eng, clean, lines)
        # 1) genel yön: en büyük (uzun) satırlar 4 yönde (quality'nin satır oylaması)
        big = sorted([i for i, l in enumerate(lines) if not l["squareish"]],
                     key=lambda i: -lines[i]["h"] * max(lines[i]["box"][2] - lines[i]["box"][0],
                                                        lines[i]["box"][3] - lines[i]["box"][1]))[:ORIENT_LINES]
        if time.time() - t0 <= T_ORIENT:
            rd.need(_vote_pairs(lines, big))
            glob = _decide(rd, big)
            gfix = _fix_opt(glob)
            gfix = None if gfix == 0 else gfix
        elif big:
            limited.append("orientation check")
        # 2) okuma: bölgeler öncelik sırasıyla, öbek öbek (süre sınırında kalanlar okunmadan sıralanır)
        unread = 0
        batch: list = []
        for gi, g in enumerate(groups):
            for i in g:
                ln = lines[i]
                if gfix is not None and gfix in _opts(ln):
                    batch.append((i, gfix))
                elif not ln["vertical"]:
                    batch.append((i, 0))
                else:
                    batch += [(i, 1), (i, 3), (i, "stack")]
            if len(batch) >= READ_CHUNK or gi == len(groups) - 1:
                if time.time() - t0 > T_READ:
                    unread += len({i for i, _ in batch}) + sum(len(x) for x in groups[gi + 1:])
                    break
                rd.need(batch)
                batch = []
        if unread:
            limited.append(f"{unread} lines not read by OCR")
        # 3) bölgeler + sıralama
        for g in groups:
            text, conf = _region_text(rd, lines, g, gfix)
            lh = float(np.median([lines[i]["h"] for i in g]))
            seen_h = lh * seen
            small_bonus = 1.0 if seen_h < 14 else 0.75 if seen_h < 24 else 0.5   # görünmeyen yazı öne
            nch = len(norm_text(text)) if any(rd.read(i) for i in g) else 4       # okunmadıysa nötr
            base = (0.3 + 0.7 * conf) * min(1.0, (nch + 1) / 5) * small_bonus
            sim = similarity(query, text) if query else 0.0
            regions.append({"lines": g, "text": text, "conf": conf, "box": _union(lines, g), "line_h": lh,
                            "vertical": lines[g[0]]["vertical"], "base": base, "sim": sim,
                            "score": (2.0 * sim + base) if query else base,
                            "fix": gfix, "rot": None, "orient": None, "alt": None, "band": False})
        regions.sort(key=lambda r: (-r["score"], r["box"][1], r["box"][0]))
        # 4) sorguyla eşleşen yatay bölge: satır bandı (etiket + değer aynı kesitte)
        if query:
            for r in regions[:k]:
                if r["sim"] >= 0.5 and not r["vertical"]:
                    idx = _row_band(lines, r)
                    if len(idx) > len(r["lines"]):
                        rd.need([(i, gfix if gfix is not None and gfix in _opts(lines[i]) else 0)
                                 for i in idx if not rd.read(i) and not lines[i]["vertical"]])
                        r["lines"], r["band"] = idx, True
                        r["box"] = _union(lines, idx)
                        r["text"], r["conf"] = _region_text(rd, lines, idx, gfix)
        # 5) montaja girecekler: büyük kısmı önceki bir kesitte görünen bölge atlanır
        for r in regions:
            if len(top) >= k:
                break
            if any(_cover(r["box"], t["box"]) > 0.7 for t in top):
                continue
            top.append(r)
        # 6) bölge bazında yön: genel karardan farklı ve güvenliyse uygulanır; zayıf ipucu ikinci kesitte gösterilir
        if time.time() - t0 <= T_EXTRA:
            vote = {id(r): sorted(r["lines"], key=lambda i: -lines[i]["h"] * max(
                lines[i]["box"][2] - lines[i]["box"][0], lines[i]["box"][3] - lines[i]["box"][1]))[:REGION_VOTE_LINES]
                for r in top}
            for r in top:   # güvenle okunan bölge yeniden oylanmaz (yük altında en pahalı aşama buydu)
                if r["conf"] >= REGION_VOTE_MAX_CONF:
                    vote[id(r)] = [i for i in vote[id(r)] if i in big]   # önbellekte olan oylar bedava
            rd.need([p for r in top for p in _vote_pairs(lines, vote[id(r)])])
            n_alt = 0
            for r in top:
                o = _decide(rd, vote[id(r)])
                fx = _fix_opt(o)
                if fx is not None and fx != (gfix if gfix is not None else 0):
                    r["fix"], r["orient"] = (None if fx == 0 else fx), o
                    if r["fix"] is not None:
                        rd.need([(i, r["fix"]) for i in r["lines"] if r["fix"] in _opts(lines[i])])
                    r["text"], r["conf"] = _region_text(rd, lines, r["lines"], r["fix"])
                elif gfix is None and fx is None and n_alt < 2 and _alt_hint(rd, vote[id(r)], o) is not None:
                    hint = _alt_hint(rd, vote[id(r)], o)
                    rd.need([(i, hint) for i in r["lines"] if hint in _opts(lines[i])])
                    t2, c2 = _region_text(rd, lines, r["lines"], hint)
                    r["alt"] = {"fix": hint, "text": t2, "conf": c2}
                    n_alt += 1
                if r["fix"] is None and r["vertical"] and r["orient"] is None:
                    # dikey satır 90/270 döndürmeyle okunduysa montajda da döndür (çevirme değil)
                    best = max((_line_reading(rd, i, None) for i in r["lines"]), key=lambda x: x[1])
                    if best[2] in (1, 3) and best[1] >= 0.6:
                        r["rot"] = 90 if best[2] == 1 else 270
        elif top:
            limited.append("per-region orientation check")
    info["t_read"] = round(time.time() - t0 - info["t_clean"] - info["t_detect"], 2)
    # 7) montaj
    from tools.quality import fix_call
    tiles = []
    for n, r in enumerate(top, 1):
        segs = _segments(lines, r["lines"], r["line_h"]) if r["band"] else None
        tile, notes, lh = _tile_for(clean, r["box"], r["line_h"], r["fix"], r["rot"], segs)
        r["notes"] = notes
        lab = f"[{n}]"
        if r["fix"] is not None and r["orient"] is not None:
            lab += " " + fix_call(*FIXES[r["fix"]]).replace("rotate ", "")
        elif r["rot"]:
            lab += f" turned {r['rot']}"
        tiles.append({"img": tile, "label": lab, "line_h": lh, "region": n})
        if r["alt"] is not None:
            tile2, _, lh2 = _tile_for(clean, r["box"], r["line_h"], r["alt"]["fix"], None)
            tiles.append({"img": tile2, "label": f"[{n}'] {fix_call(*FIXES[r['alt']['fix']]).replace('rotate ', '')}?",
                          "line_h": lh2, "region": n})
    montage, shown_tiles = build_montage(tiles)
    shown = len({t["region"] for t in tiles[:shown_tiles]})
    for r in regions:
        r["box"] = [int(round(r["box"][0] + ox)), int(round(r["box"][1] + oy)),
                    int(round(r["box"][2] + ox)), int(round(r["box"][3] + oy))]
    info["time_limited"] = limited
    return {"regions": regions, "top": top[:shown], "montage": montage, "info": info, "cleaned": cleaned,
            "orientation": glob, "global_fix": gfix, "seen": seen, "elapsed": time.time() - t0,
            "n_lines": len(lines)}


def _clip(t: str, n: int) -> str:
    t = t.replace("\n", " / ")
    return t if len(t) <= n else t[:n - 1] + "…"


class ZoomText(Tool):
    name = "zoom_text"
    description = ("Find text anywhere in the image at FULL resolution (small text you cannot read at your view "
                   "size: plates, signs, receipt totals, labels, axis ticks) and show a montage of the top-k text "
                   "regions: each cropped with margin, enlarged to a legible size, contrast-cleaned, denoised if "
                   "noisy, numbered [1]..[k]. Returns each region's OCR reading, confidence and box. Read the "
                   "montage yourself (often better than OCR). Mirrored/upside-down text is corrected only when "
                   "confident, and this is stated. Working image unchanged.")
    output_frames = {"region": "box"}
    params_schema = {
        "type": "object",
        "properties": {
            **box_props("optional search area: "),
            "query": {"type": "string",
                      "description": "optional words printed in or next to the wanted text, in the image's language "
                                     "(e.g. 'Total', 'Tel', 'Address'); ranks regions by string similarity and adds "
                                     "the rest of the matching row (label + value)"},
            "k": num("number of regions in the montage", 1, MAX_K, DEFAULT_K, integer=True),
            "min_height": num("ignore text lines lower than this, pixels", 0, 500, 0, frame="len"),
        },
    }

    def run(self, image: np.ndarray, x1: Optional[float] = None, y1: Optional[float] = None,
            x2: Optional[float] = None, y2: Optional[float] = None, query: str = "", k: int = DEFAULT_K,
            min_height: float = 0.0) -> Observation:
        from tools.ocr import available_engines
        from tools.quality import FIXES, fix_label
        if "rapidocr" not in available_engines():
            raise ValueError("zoom_text needs the rapidocr engine (pip install rapidocr_onnxruntime)")
        h, w = image.shape[:2]
        region, notes = None, []
        if any(v is not None for v in (x1, y1, x2, y2)):
            region, notes = clamp_box(x1 or 0, y1 or 0, w if x2 is None else x2, h if y2 is None else y2, w, h,
                                      min_size=8)
        query = (query or "").strip()
        res = zoom_text(image, region, k=k, query=query, min_height=float(min_height or 0))
        top, regions = res["top"], res["regions"]
        where = f" in {fbox(region)}" if region else ""
        base_data = {"region": list(region) if region else None, "elapsed_s": round(res["elapsed"], 1)}
        if not regions:
            text = (f"No text found{where} (full-resolution scan of the {w}x{h} image). If you still see text, "
                    f"crop it and enhance/resize, or read it yourself.")
            return Observation(text=text, image=None, data={"n_regions": 0, **base_data})
        gfix = res["global_fix"]
        def listing(nch: int) -> str:
            parts = []
            for n, r in enumerate(top, 1):
                s = f"[{n}] {_clip(r['text'], nch)!r} {r['conf']:.2f} {fbox(r['box'])}"
                if r["orient"] is not None and r["fix"] is not None:
                    s += f" ({fix_label(*FIXES[r['fix']])}: corrected, {r['orient'].get('confidence')} conf.)"
                if r["alt"] is not None:
                    s += (f"; [{n}'] = [{n}] {fix_label(*FIXES[r['alt']['fix']])} (weak evidence; use the readable "
                          f"one): {_clip(r['alt']['text'], min(nch, 24))!r} {r['alt']['conf']:.2f}")
                parts.append(s)
            return "; ".join(parts)

        extra = []
        if gfix is not None:
            extra.append(f"whole image {fix_label(*FIXES[gfix])} ({res['orientation'].get('confidence')} conf.): "
                         f"montage and readings corrected")
        if res["cleaned"]:
            extra.append("cleaned: " + ", ".join(res["cleaned"]))
        if query:
            best = max(range(len(top)), key=lambda i: top[i]["sim"])
            extra.append(f"query best [{best + 1}] ({top[best]['sim']:.2f}"
                         + (", with its row" if top[best]["band"] else "") + ")"
                         if top[best]["sim"] >= 0.5 else "query matched no region")
        if res["info"].get("tiles_skipped"):
            extra.append(f"{res['info']['tiles_skipped']} small-text spots not zoomed (give a search box)")
        if res["info"].get("time_limited"):
            extra.append("time limit, skipped: " + ", ".join(res["info"]["time_limited"]))
        tail = (" " + "; ".join(extra) + "." if extra else "") + " Read the montage yourself; OCR may misread."
        if notes:
            tail += " Note: " + "; ".join(notes) + "."
        head = (f"{len(regions)} text region(s){where}{coord_note()}; montage of the top {len(top)} shown to you "
                f"(view only, working image unchanged). OCR: ")
        nch = TEXT_CHARS
        while True:   # planner gözlemin ~800 karakterini görür (data dahil): bölge metinleri kısaltılır
            text = head + listing(nch) + "." + tail
            if len(text) <= OBS_BUDGET or nch <= 12:
                break
            nch -= 6
        data = {"n_regions": len(regions), "shown": len(top), **base_data,
                "_display_only": res["montage"] is not None,
                "_regions": [{"i": n, "text": r["text"], "conf": round(r["conf"], 3), "box": r["box"],
                              "fix": None if r["fix"] is None else list(FIXES[r["fix"]]),
                              "alt": None if r["alt"] is None else {"fix": list(FIXES[r["alt"]["fix"]]),
                                                                    "text": r["alt"]["text"]}}
                             for n, r in enumerate(top, 1)],
                "_all_regions": [{"text": r["text"], "conf": round(r["conf"], 3), "box": r["box"],
                                  "sim": round(r["sim"], 3), "score": round(r["score"], 3)} for r in regions],
                "_scan": {**res["info"], "n_lines": res["n_lines"], "cleaned": res["cleaned"],
                          "orientation": {k2: res["orientation"].get(k2)
                                          for k2 in ("verdict", "confidence", "flip", "angle")}}}
        return Observation(text=text, image=res["montage"], data=data)
