"""Grafikten "olgu" çıkarımı: yalnızca OpenCV + OCR (LLM yok). Chart verifier'ın algı katmanı.

Desteklenen öğeler:
  - Sayısal eksenler: aynı sütunda (dikey eksen) veya aynı satırda (yatay eksen) hizalı, en az 3 sayısal
    OCR etiketi; piksel -> değer doğrusal uydurma, R² >= 0.995. Çok panelli panolarda birden çok eksen.
  - Çubuklar: renk kümelerinden dikdörtgen bileşenler (doluluk >= 0.85). Yığılmış ve yüzen (şelale)
    çubuklarda alt ve üst değer ayrı okunur. Değer, en yakın uygun eksenden.
  - Noktalar: çizgi grafiklerindeki işaretçiler (küçük, yuvarlak bileşenler).
  - Pasta / halka: büyük dairesel bileşen; dilimlerin alan payı renk kümelerinden, etiket en yakın metinden.
  - Metin: sayısal veri etiketleri en yakın öğeye bağlanır; kategori etiketleri konumdan eşlenir.

Desteklenmeyenler (verifier "doğrulanamadı" der): işaretçisiz çizgi grafikleri, 3B grafikler,
logaritmik eksenler, dağılım/radar/ısı haritaları, eksensiz çubuklar (veri etiketi yoksa).

    from verifiers.chart_extract import extract
    facts = extract(img); print(facts.to_text())
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from tools.ocr import run_ocr

WORK_SIDE = 1200      # öğe tespiti bu uzun kenarda yapılır (hız); koordinatlar orijinale çevrilir
OCR_SIDE = 2400       # OCR için üst sınır
_NUMERIC = re.compile(r"^[\s$€£¥(]*[-+]?\s*(\d{1,3}(,\d{3})+|\d+)(\.\d+)?\s*[%)]?\s*$")


# ---------------------------------------------------------------- veri yapıları
@dataclass
class Axis:
    orient: str              # "y": değer dikey konumla değişir (dikey eksen) | "x": yatay eksen
    a: float                 # değer = a * konum + b
    b: float
    r2: float
    labels: list             # [(değer, konum)]
    cross: float             # dikey eksende etiketlerin sağ kenarı (x); yatay eksende etiketlerin y'si
    lo: float                # etiketlerin kapsadığı konum aralığı
    hi: float

    def value(self, pos: float) -> float:
        return self.a * pos + self.b

    def describe(self, i: int) -> str:
        vals = ", ".join(_fmt(v) for v, _ in sorted(self.labels, key=lambda t: t[1]))
        where = f"labels right edge x={self.cross:.0f}" if self.orient == "y" else f"labels at y={self.cross:.0f}"
        kind = "vertical value axis" if self.orient == "y" else "horizontal value axis"
        return f"Axis {i} ({kind}, {where}): tick labels {vals} (linear fit R^2={self.r2:.4f})"


@dataclass
class Mark:
    kind: str                # "bar" | "point"
    color: str
    box: list                # [x1, y1, x2, y2] orijinal piksel
    axis: Optional[int] = None
    lo: Optional[float] = None   # çubuk: taban (dikeyde alt kenar) değeri
    hi: Optional[float] = None   # çubuk: uç (dikeyde üst kenar) değeri; nokta: değer
    category: Optional[str] = None
    label: Optional[str] = None  # bağlı sayısal veri etiketi (OCR metni)

    @property
    def cx(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self):
        return (self.box[1] + self.box[3]) / 2


@dataclass
class Sector:
    color: str
    share: float             # pasta alanındaki pay (0-1)
    label: Optional[str] = None
    value_label: Optional[str] = None


@dataclass
class Pie:
    center: list
    radius: float
    donut: bool
    sectors: list = field(default_factory=list)


@dataclass
class ChartFacts:
    size: list
    texts: list = field(default_factory=list)       # OCR satırları {"text","conf","bbox","value"?}
    axes: list = field(default_factory=list)
    marks: list = field(default_factory=list)
    pies: list = field(default_factory=list)
    free_numbers: list = field(default_factory=list)  # bir öğeye bağlanmamış sayısal etiketler
    notes: list = field(default_factory=list)

    @property
    def supported(self) -> bool:
        has_marks = any(m.hi is not None or m.label for m in self.marks)
        return bool(has_marks or self.pies)

    def to_text(self, max_marks: int = 150, max_texts: int = 80) -> str:
        W, H = self.size
        out = [f"Image {W}x{H} px. Facts extracted with OpenCV + OCR (no human check). Axis-derived values "
               f"are estimates (typically within 1-3% of the axis range); printed data labels are exact."]
        for i, ax in enumerate(self.axes, 1):
            out.append(ax.describe(i))
        # değeri ve etiketi olmayan öğeler (lejant kareleri, yazı lekeleri) LLM'e gürültüden başka bir şey vermez
        useful = [m for m in self.marks if m.hi is not None or m.label]
        bars = [m for m in useful if m.kind == "bar"]
        pts = [m for m in useful if m.kind == "point"]
        if bars:
            out.append(f"Bars ({len(bars)}), in reading order. 'base' = value at the bar's start edge "
                       f"(bottom for vertical bars), 'end' = value at the far edge (top):")
            for k, m in enumerate(bars[:max_marks], 1):
                out.append(f"  bar {k}: " + _mark_desc(m))
        if pts:
            out.append(f"Points / line markers ({len(pts)}), left to right:")
            for k, m in enumerate(pts[:max_marks], 1):
                out.append(f"  point {k}: " + _mark_desc(m))
        for i, p in enumerate(self.pies, 1):
            kind = "Donut" if p.donut else "Pie"
            out.append(f"{kind} chart {i} (center {p.center[0]:.0f},{p.center[1]:.0f}, radius {p.radius:.0f}px); "
                       f"sectors as share of the total area:")
            for s in sorted(p.sectors, key=lambda s: -s.share):
                extra = f", label {s.label!r}" if s.label else ""
                extra += f", printed value {s.value_label!r}" if s.value_label else ""
                out.append(f"  {s.color} sector: {100 * s.share:.1f}% (fraction {s.share:.3f}){extra}")
        if self.free_numbers:
            out.append("Other numeric text (not attached to a bar/point/sector): " + "; ".join(
                f"{t['text']!r} at ({_c(t)[0]:.0f},{_c(t)[1]:.0f})" for t in self.free_numbers[:max_texts]))
        words = [t for t in self.texts if t.get("value") is None]
        if words:
            out.append("Other text (OCR, reading order): " + "; ".join(repr(t["text"]) for t in words[:max_texts]))
        for n in self.notes:
            out.append(f"Note: {n}")
        return "\n".join(out)


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return "?"
    if v == 0:
        return "0"
    digits = max(0, 3 - int(math.floor(math.log10(abs(v)))))
    s = f"{v:.{min(digits, 4)}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _mark_desc(m: Mark) -> str:
    parts = [f"x={m.cx:.0f}, y={m.cy:.0f}", f"color {m.color}"]
    if m.category:
        parts.append(f"category {m.category!r}")
    if m.kind == "bar" and m.hi is not None:
        parts.append(f"base {_fmt(m.lo)}, end {_fmt(m.hi)} (axis {m.axis})")
    elif m.kind == "point" and m.hi is not None:
        parts.append(f"value {_fmt(m.hi)} (axis {m.axis})")
    if m.label:
        parts.append(f"printed label {m.label!r}")
    return ", ".join(parts)


def _c(t) -> tuple[float, float]:
    b = t["bbox"]
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


# ---------------------------------------------------------------- renk adları
def color_name(bgr) -> str:
    hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if v < 50:
        return "black"
    if s < 25:
        return "white" if v > 215 else "gray"
    if h < 8 or h >= 170:
        return "red"
    if h < 20:
        return "orange" if v > 150 else "brown"
    if h < 34:
        return "yellow"
    if h < 85:
        return "green"
    if h < 100:
        return "cyan"
    if h < 131:
        return "blue"
    if h < 156:
        return "purple"
    return "pink"


# ---------------------------------------------------------------- metin ve eksenler
def numeric_value(text: str) -> Optional[float]:
    t = text.replace("−", "-").replace("–", "-").strip()
    if not _NUMERIC.match(t):
        return None
    m = re.search(r"-?\s*(\d{1,3}(,\d{3})+|\d+)(\.\d+)?", t)
    if not m:
        return None
    try:
        v = float(m.group(0).replace(",", "").replace(" ", ""))
    except ValueError:
        return None
    if t.startswith("(") and t.endswith(")"):
        v = -v
    return v


def _fit(points: list) -> tuple[float, float, float]:
    v = np.array([p[0] for p in points], float)
    x = np.array([p[1] for p in points], float)
    a, b = np.polyfit(x, v, 1)
    pred = a * x + b
    ss_res = float(((v - pred) ** 2).sum())
    ss_tot = float(((v - v.mean()) ** 2).sum()) or 1e-9
    return float(a), float(b), 1.0 - ss_res / ss_tot


def find_axes(nums: list[dict], W: int, H: int) -> list[Axis]:
    axes: list[Axis] = []
    used_sets: list[frozenset] = []

    def try_group(group: list[dict], orient: str):
        if len(group) < 3:
            return
        pos = [(_c(t)[1] if orient == "y" else _c(t)[0]) for t in group]
        vals = [t["value"] for t in group]
        if len(set(vals)) < 3 or len(set(round(p) for p in pos)) < 3:
            return
        a, b, r2 = _fit(list(zip(vals, pos)))
        if r2 < 0.995 or (orient == "y" and a >= 0) or (orient == "x" and a <= 0):
            return
        key = frozenset(id(t) for t in group)
        if any(key <= s or s <= key for s in used_sets):
            return
        used_sets.append(key)
        cross = (max(t["bbox"][2] for t in group) if orient == "y"
                 else float(np.median([_c(t)[1] for t in group])))
        axes.append(Axis(orient, a, b, r2, list(zip(vals, pos)), cross, min(pos), max(pos)))

    tol_x = max(8.0, 0.012 * W)
    for key in (2, 0):  # sağa hizalı (çoğu sol eksen), sonra sola hizalı (sağ eksenler)
        for g in _cluster(nums, lambda t: t["bbox"][key], tol_x):
            try_group(sorted(g, key=lambda t: _c(t)[1]), "y")
    tol_y = max(6.0, 0.01 * H)
    for g in _cluster(nums, lambda t: _c(t)[1], tol_y):
        try_group(sorted(g, key=lambda t: _c(t)[0]), "x")
    return axes


def _cluster(items: list, key, tol: float) -> list[list]:
    items = sorted(items, key=key)
    groups: list[list] = []
    for it in items:
        if groups and abs(key(it) - key(groups[-1][-1])) <= tol:
            groups[-1].append(it)
        else:
            groups.append([it])
    return groups


# ---------------------------------------------------------------- öğe tespiti
def _background(img: np.ndarray) -> np.ndarray:
    """Arka plan rengi: görselin KENAR şeridindeki en sık renk. (Tüm görselin en sık rengi büyük bir
    pasta diliminde arka planı yenebiliyor: chart_25'te mavi dilim seçiliyordu.)"""
    h, w = img.shape[:2]
    m = max(2, int(0.03 * min(h, w)))
    border = np.concatenate([img[:m].reshape(-1, 3), img[-m:].reshape(-1, 3),
                             img[:, :m].reshape(-1, 3), img[:, -m:].reshape(-1, 3)])
    q = border // 16
    vals, counts = np.unique(q, axis=0, return_counts=True)
    mode = vals[counts.argmax()]
    sel = np.all(q == mode, axis=1)
    return border[sel].mean(axis=0)


def _color_clusters(img: np.ndarray, fg: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Ön plan piksellerini Lab'da k-means ile kümele; benzer merkezleri birleştir.
    -> (piksel başına küme etiketi, -1 = arka plan; küme merkezleri BGR)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    idx = np.flatnonzero(fg.reshape(-1))
    labels = np.full(lab.shape[0], -1, np.int32)
    if len(idx) < 50:
        return labels.reshape(fg.shape), np.zeros((0, 3), np.uint8)
    rng = np.random.default_rng(0)
    sample = lab[rng.choice(idx, size=min(len(idx), 20000), replace=False)]
    k = min(k, len(sample))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(0)
    _, _, centers = cv2.kmeans(sample, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    # yakın merkezleri birleştir (aynı rengin gölgeleri)
    merged: list[np.ndarray] = []
    for c in centers:
        for j, m in enumerate(merged):
            if np.linalg.norm(c - m) < 8:  # 14 soluk grafiklerde (chart_25) kırmızıyı maviye katıyordu
                merged[j] = (m + c) / 2
                break
        else:
            merged.append(c)
    centers = np.array(merged, np.float32)
    d = ((lab[idx, None, :] - centers[None, :, :]) ** 2).sum(-1)
    labels[idx] = d.argmin(1)
    bgr = cv2.cvtColor(centers.reshape(-1, 1, 3).clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).reshape(-1, 3)
    return labels.reshape(fg.shape), bgr


def detect_marks(img: np.ndarray) -> tuple[list[Mark], list[Pie]]:
    """Çubuk, nokta ve pastaları WORK_SIDE ölçeğinde bul; koordinatları orijinale çevir."""
    H, W = img.shape[:2]
    s = min(1.0, WORK_SIDE / max(H, W))
    small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    h, w = small.shape[:2]
    bg = _background(small)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(np.uint8([[bg]]), cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    fg = (np.linalg.norm(lab - bg_lab, axis=2) > 12).astype(np.uint8)
    kopen = max(3, round(min(h, w) * 0.006))
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (kopen, kopen))
    labels, centers = _color_clusters(small, fg)
    inv = 1.0 / s
    marks: list[Mark] = []
    # çizgi grafiklerinde noktalar çizgiyle birleşik: daha büyük yuvarlak çekirdekle açınca çizgi kopar,
    # nokta kalır. İki geçiş: normal (çubuklar + ayrık noktalar) ve büyük çekirdek (çizgili noktalar).
    se_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kopen + 1, 2 * kopen + 1))
    for k, c in enumerate(centers):
        name = color_name(c)
        raw = (labels == k).astype(np.uint8) * 255
        for pass_no, kernel in ((0, se), (1, se_big)):
            mask = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
            n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, n):
                x, y, bw, bh, area = st[i]
                if area < kopen * kopen * 2 or area > 0.25 * w * h:
                    continue
                fill = area / float(bw * bh)
                box = [x * inv, y * inv, (x + bw) * inv, (y + bh) * inv]
                if (pass_no == 0 and fill >= 0.85 and min(bw, bh) >= 2 * kopen
                        and not (name == "white" and area > 0.02 * w * h)):
                    marks.append(Mark("bar", name, box))
                elif 0.6 <= fill < 0.9 and 0.75 <= bw / bh <= 1.33 and 4 <= max(bw, bh) <= 0.05 * min(h, w):
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    if not any(m.kind == "point" and math.dist((m.cx, m.cy), (cx, cy)) < max(bw, bh) * inv
                               for m in marks):
                        marks.append(Mark("point", name, box))
    pies = _detect_pies(small, fg, labels, centers, inv)
    if pies:  # pasta içindeki parçaları çubuk/nokta sayma
        marks = [m for m in marks if not any(math.dist((m.cx, m.cy), p.center) < p.radius for p in pies)]
    return marks, pies


def _detect_pies(small, fg, labels, centers, inv) -> list[Pie]:
    h, w = small.shape[:2]
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pies = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.03 * w * h:
            continue
        per = cv2.arcLength(c, True)
        circ = 4 * math.pi * area / (per * per) if per else 0
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if circ < 0.8 or area / (math.pi * r * r) < 0.8:
            continue
        disk = np.zeros((h, w), np.uint8)
        cv2.circle(disk, (int(cx), int(cy)), int(r * 0.97), 1, -1)
        inside = (disk > 0) & (labels >= 0)
        donut = inside.sum() < 0.85 * disk.sum()
        counts = np.bincount(labels[inside], minlength=len(centers)).astype(float)
        total = counts.sum()
        if total <= 0:
            continue
        sectors = [Sector(color_name(centers[k]), counts[k] / total) for k in range(len(centers))
                   if counts[k] / total >= 0.015]
        norm = sum(s.share for s in sectors) or 1.0
        for sct in sectors:
            sct.share /= norm
        # dilim ağırlık merkezleri (etiket eşleme için), orijinal koordinatta
        for sct, k in zip(sectors, [k for k in range(len(centers)) if counts[k] / total >= 0.015]):
            ys, xs = np.nonzero(inside & (labels == k))
            sct._centroid = (xs.mean() * inv, ys.mean() * inv)  # type: ignore[attr-defined]
        pies.append(Pie([cx * inv, cy * inv], r * inv, bool(donut), sectors))
    return pies


# ---------------------------------------------------------------- birleştirme
def _attach(facts: ChartFacts, nums_free: list[dict]) -> None:
    W, H = facts.size
    # 1) eksen atama ve değerler
    y_axes = [(i, a) for i, a in enumerate(facts.axes, 1) if a.orient == "y"]
    x_axes = [(i, a) for i, a in enumerate(facts.axes, 1) if a.orient == "x"]
    for m in facts.marks:
        span = None
        if y_axes:
            # yalnızca SOLUNDAKİ en yakın dikey eksen (çok panelli panolarda başka panelin ekseni
            # alınmasın). Hiç sol eksen yoksa (yalnızca sağ eksenli grafik) en yakın eksen.
            left = [(i, a) for i, a in y_axes if a.cross <= m.box[0] + 0.02 * W]
            has_left_anywhere = any(a.cross < 0.5 * W for _, a in y_axes)
            cands = left if (left or has_left_anywhere) else y_axes
            if cands:
                i, a = min(cands, key=lambda t: abs(m.cx - t[1].cross))
                rng = a.hi - a.lo
                # öğe, eksen etiketlerinin kapsadığı aralıkta (±%15) olmalı: lejant kareleri vb. elenir
                top, bottom = (m.box[1], m.box[3]) if m.kind == "bar" else (m.cy, m.cy)
                if a.lo - 0.15 * rng <= top and bottom <= a.hi + 0.15 * rng:
                    span = (i, a)
        if span:
            i, a = span
            m.axis = i
            if m.kind == "bar":
                m.lo, m.hi = a.value(m.box[3]), a.value(m.box[1])
            else:
                m.hi = a.value(m.cy)
        elif x_axes and m.kind == "bar":
            i, a = min(x_axes, key=lambda t: abs(m.cy - t[1].cross))
            m.axis = i
            m.lo, m.hi = a.value(m.box[0]), a.value(m.box[2])
    # 2) sayısal etiketleri öğelere bağla
    for t in nums_free:
        tx, ty = _c(t)
        th = t["bbox"][3] - t["bbox"][1]
        best, best_d = None, 1e18
        for m in facts.marks:
            if m.kind == "bar":
                inside_x = m.box[0] - th <= tx <= m.box[2] + th
                dy = 0 if m.box[1] <= ty <= m.box[3] else min(abs(ty - m.box[1]), abs(ty - m.box[3]))
                inside_y = m.box[1] - th <= ty <= m.box[3] + th
                dx = 0 if m.box[0] <= tx <= m.box[2] else min(abs(tx - m.box[0]), abs(tx - m.box[2]))
                d = dy if inside_x and dy <= 2.5 * th else (dx if inside_y and dx <= 2.5 * th else 1e18)
            else:
                d = math.dist((tx, ty), (m.cx, m.cy))
                d = d if d <= 4 * th else 1e18
            if d < best_d and m.label is None:
                best, best_d = m, d
        if best is not None:
            best.label = t["text"]
            continue
        attached = False
        for p in facts.pies:
            if math.dist((tx, ty), p.center) < p.radius * 1.25:
                s = min(p.sectors, key=lambda s: math.dist((tx, ty), getattr(s, "_centroid", p.center)))
                if s.value_label is None:
                    s.value_label = t["text"]
                    attached = True
                    break
        if not attached:
            facts.free_numbers.append(t)
    # 3) kategori etiketleri (sayısal olmayan metin), dikey öğeler için altta, yatay için solda
    words = [t for t in facts.texts if t.get("value") is None]
    axis_bottom = {i: a.hi for i, a in y_axes}
    for m in facts.marks:
        horizontal = m.axis is not None and facts.axes[m.axis - 1].orient == "x"
        best, best_d = None, 1e18
        for t in words:
            tx, ty = _c(t)
            if horizontal:
                if tx >= m.box[0] or abs(ty - m.cy) > max(m.box[3] - m.box[1], 0.02 * H):
                    continue
                d = m.box[0] - tx
            else:
                floor = axis_bottom.get(m.axis, m.box[3]) if m.kind == "point" else m.box[3]
                if ty < floor - 0.01 * H or abs(tx - m.cx) > max(m.box[2] - m.box[0], 0.03 * W):
                    continue
                d = (ty - floor) + 2 * abs(tx - m.cx)
            if d < best_d:
                best, best_d = t, d
        if best is not None:
            m.category = best["text"]
    for p in facts.pies:
        for s in p.sectors:
            c = getattr(s, "_centroid", None)
            if c is None:
                continue
            ang = math.atan2(c[1] - p.center[1], c[0] - p.center[0])
            best, best_d = None, 1e18
            for t in words:
                tx, ty = _c(t)
                r = math.dist((tx, ty), p.center)
                if r < 0.3 * p.radius or r > 1.8 * p.radius:
                    continue
                da = abs((math.atan2(ty - p.center[1], tx - p.center[0]) - ang + math.pi) % (2 * math.pi) - math.pi)
                if da < best_d and da < math.radians(40):
                    best, best_d = t, da
            if best is not None:
                s.label = best["text"]
    # okuma sırası
    facts.marks.sort(key=lambda m: (m.axis or 0, round(m.cx / max(1.0, 0.01 * W)), m.cy))


def extract(img: np.ndarray) -> ChartFacts:
    H, W = img.shape[:2]
    up = 2.0 if max(H, W) < 900 else min(1.0, OCR_SIDE / max(H, W))
    lines = run_ocr(img, upscale=up, min_conf=0.4)
    for t in lines:
        t["value"] = numeric_value(t["text"])
    facts = ChartFacts(size=[W, H], texts=lines)
    nums = [t for t in lines if t["value"] is not None]
    facts.axes = find_axes(nums, W, H)
    on_axis = {id(t) for ax in facts.axes for t in nums
               if any(abs(t["value"] - v) < 1e-9 and abs((_c(t)[1] if ax.orient == "y" else _c(t)[0]) - p) < 1
                      for v, p in ax.labels)}
    facts.marks, facts.pies = detect_marks(img)
    _attach(facts, [t for t in nums if id(t) not in on_axis])
    if not facts.axes and any(m.kind == "bar" for m in facts.marks):
        facts.notes.append("no numeric axis recognized; bar values are only available from printed labels")
    return facts
