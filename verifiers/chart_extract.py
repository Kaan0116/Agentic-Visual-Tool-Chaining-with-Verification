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
_NUM_TXT = re.compile(r"\d+(?:\.\d+)?")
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
    unit: Optional[str] = None   # None = sayısal; "month" | "day" = tarih ekseni (değer = ilk tick'ten bu yana)
    ticks: list = field(default_factory=list)  # tarih eksenlerinde tick metinleri (konum sırasıyla)
    dropped: list = field(default_factory=list)  # uydurmadan atılan (OCR'ın bozduğu) etiketler

    def value(self, pos: float) -> float:
        return self.a * pos + self.b

    def describe(self, i: int) -> str:
        where = f"labels right edge x={self.cross:.0f}" if self.orient == "y" else f"labels at y={self.cross:.0f}"
        orient = "vertical" if self.orient == "y" else "horizontal"
        if self.unit:
            ticks = ", ".join(repr(t) for t in self.ticks)
            return (f"Axis {i} ({orient} DATE axis, {where}): ticks {ticks}; values on this axis are {self.unit}s "
                    f"after {self.ticks[0]!r} (linear fit R^2={self.r2:.4f})")
        vals = ", ".join(_fmt(v) for v, _ in sorted(self.labels, key=lambda t: t[1]))
        extra = f"; ignored misread labels {self.dropped}" if self.dropped else ""
        return f"Axis {i} ({orient} value axis, {where}): tick labels {vals} (linear fit R^2={self.r2:.4f}){extra}"


@dataclass
class Mark:
    kind: str                # "bar" | "point" | "line" (işaretçisiz çizginin kategori konumundaki değeri)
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

    def number_sources(self, axis_err_frac: float = 0.01, pie_abs_pp: float = 1.0) -> list[tuple[float, float]]:
        """Olgulardaki DEĞER sayıları ve tahmini mutlak hataları: [(değer, hata)]. Ayrıntı: tagged_sources."""
        return [(v, e) for v, e, _ in self.tagged_sources(axis_err_frac, pie_abs_pp)]

    def tagged_sources(self, axis_err_frac: float = 0.01, pie_abs_pp: float = 1.0) -> list[tuple[float, float, str]]:
        """Olgulardaki DEĞER sayıları, tahmini mutlak hataları ve kaynağı: [(değer, hata, tür)].

        Piksel koordinatları, görsel boyutu, yarıçap ve R² bilerek dışarıda: hesapta kullanılan her sayı
        bunlardan birine dayanmalı (literals_grounded). Hata:
          - basılı etiketler, OCR metnindeki sayılar, tick değerleri: 0 (okunan metin)
          - eksenden okunan değerler: axis_err_frac x eksen aralığı (sürelerde iki kenar: 2x). Tick'leri ardışık
            tam sayı olan eksenlerde (ay/hafta/gün numarası gibi SIRA eksenleri) en az yarım birim: etiket
            hücrenin ortasını mı kenarını mı gösteriyor bilinmez, "10. ayın sonu" 10.5 diye okunur
          - pasta payları: pie_abs_pp yüzde puanı (kesir yazımında /100)
        Tür: "tick" (eksen etiketi), "mark" (eksenden okunan öğe değeri), "label" (bir öğeye/dilime BAĞLI basılı
        etiket), "pie" (ölçülen pay), "text" (hiçbir öğeye bağlanmamış OCR metni: hangi öğeye ait olduğu
        doğrulanmamıştır; bkz. ChartVerifier).
        Değerler to_text'teki yazımla aynı yuvarlanır ki ifadedeki sayı birebir eşleşsin."""
        src: list[tuple[float, float, str]] = []

        def nums(text):
            return [float(m.group(0)) for m in _NUM_TXT.finditer(str(text or "").replace(",", ""))]

        def fmt(v):
            return float(_fmt(v))

        ax_err = {}
        for i, ax in enumerate(self.axes, 1):
            vals = [v for v, _ in ax.labels]
            ax_err[i] = axis_err_frac * (max(vals) - min(vals)) if len(vals) >= 2 else 0.0
            if ax.unit is None and is_ordinal_ticks(vals):
                ax_err[i] = max(ax_err[i], 0.5)
            src += [(fmt(v), 0.0, "tick") for v in vals]
            for t in ax.ticks:
                src += [(x, 0.0, "tick") for x in nums(t)]
        for m in self.marks:
            e = ax_err.get(m.axis, 0.0)
            for v in (m.lo, m.hi):
                if v is not None:
                    src.append((fmt(v), e, "mark"))
            if m.kind == "bar" and m.lo is not None and m.hi is not None:
                src.append((fmt(abs(m.hi - m.lo)), 2 * e, "mark"))
            src += [(x, 0.0, "label") for x in nums(m.label)]
            src += [(x, 0.0, "label") for x in nums(m.category)]
        for p in self.pies:
            for sct in p.sectors:
                src.append((round(100 * sct.share, 1), pie_abs_pp, "pie"))
                src.append((round(sct.share, 3), pie_abs_pp / 100, "pie"))
                src += [(x, 0.0, "label") for x in nums(sct.label) + nums(sct.value_label)]
        for t in self.texts:
            src += [(x, 0.0, "text") for x in nums(t.get("text"))]
        return src

    @property
    def supported(self) -> bool:
        """Hesaplanabilecek bir şey var mı: değerli/etiketli öğe, pasta, ya da (sayım soruları için) şekil."""
        return bool(self.marks or self.pies)

    def to_text(self, max_marks: int = 150, max_texts: int = 80) -> str:
        W, H = self.size
        out = [f"Image {W}x{H} px. Facts extracted with OpenCV + OCR (no human check). Axis-derived values "
               f"are estimates (typically within 1-3% of the axis range); printed data labels are exact."]
        for i, ax in enumerate(self.axes, 1):
            out.append(ax.describe(i))
        shapes = [m for m in self.marks if m.kind in ("bar", "point")]
        if shapes:  # sayma soruları için: değeri olmasa da tüm tespit edilen şekiller
            cnt: dict = {}
            for m in shapes:
                cnt[(m.color, m.kind)] = cnt.get((m.color, m.kind), 0) + 1
            out.append("Detected shapes by color (all, including unlabeled ones; small markers count as points): "
                       + ", ".join(f"{n} {c} {k}s" for (c, k), n in sorted(cnt.items(), key=lambda t: -t[1])))
        # değeri ve etiketi olmayan öğeler (lejant kareleri, yazı lekeleri) LLM'e gürültüden başka bir şey vermez
        useful = [m for m in self.marks if m.hi is not None or m.label]
        bars = [m for m in useful if m.kind == "bar"]
        pts = [m for m in useful if m.kind == "point"]
        lines = [m for m in useful if m.kind == "line"]
        if bars:
            out.append(f"Bars ({len(bars)}), in reading order. 'base' = value at the bar's start edge "
                       f"(bottom for vertical bars, left for horizontal bars), 'end' = value at the far edge:")
            for k, m in enumerate(bars[:max_marks], 1):
                out.append(f"  bar {k}: " + _mark_desc(m, self.axes))
        if pts:
            out.append(f"Points / line markers ({len(pts)}), left to right:")
            for k, m in enumerate(pts[:max_marks], 1):
                out.append(f"  point {k}: " + _mark_desc(m, self.axes))
        if lines:
            out.append(f"Line values read where each line crosses a category label position ({len(lines)}):")
            for k, m in enumerate(lines[:max_marks], 1):
                out.append(f"  line value {k}: " + _mark_desc(m, self.axes))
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


def is_ordinal_ticks(vals: list) -> bool:
    """Tick değerleri ardışık tam sayılar mı (1, 2, 3, ...: ay/hafta/gün numarası gibi sıra ekseni)? OCR bir-iki
    etiketi kaçırmış olabilir: en az 4 etiket, hepsi tam sayı, farkların çoğu tam 1."""
    v = sorted(float(x) for x in vals)
    if len(v) < 4 or any(abs(x - round(x)) > 1e-6 for x in v):
        return False
    diffs = [round(b - a) for a, b in zip(v, v[1:])]
    return min(diffs) >= 1 and sum(d == 1 for d in diffs) >= 0.7 * len(diffs)


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return "?"
    if v == 0:
        return "0"
    digits = max(0, 3 - int(math.floor(math.log10(abs(v)))))
    s = f"{v:.{min(digits, 4)}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _mark_desc(m: Mark, axes: Optional[list] = None) -> str:
    parts = [f"x={m.cx:.0f}, y={m.cy:.0f}", f"color {m.color}"]
    if m.category:
        parts.append(f"category {m.category!r}")
    ax = axes[m.axis - 1] if (axes and m.axis) else None
    if m.kind == "bar" and m.hi is not None:
        if ax is not None and ax.unit:
            parts.append(f"from {_fmt(m.lo)} to {_fmt(m.hi)} {ax.unit}s after {ax.ticks[0]!r}, "
                         f"duration {_fmt(abs(m.hi - m.lo))} {ax.unit}s (axis {m.axis})")
        else:
            parts.append(f"base {_fmt(m.lo)}, end {_fmt(m.hi)} (axis {m.axis})")
    elif m.kind in ("point", "line") and m.hi is not None:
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


def find_axes(nums: list[dict], W: int, H: int, value_key: str = "value", unit: Optional[str] = None) -> list[Axis]:
    """Hizalı etiket gruplarından doğrusal eksenler. Bir etiket OCR tarafından bozulmuşsa (ör. "1,500" ->
    "1540"; chart_61) grup tümden reddedilmez: o etiket atılarak tekrar denenir (en az 3 etiket kalmalı)."""
    axes: list[Axis] = []
    used_sets: list[frozenset] = []

    def accept(group, orient, a, b, r2, dropped):
        pos = [(_c(t)[1] if orient == "y" else _c(t)[0]) for t in group]
        key = frozenset(id(t) for t in group)
        if any(key <= s or s <= key for s in used_sets):
            return
        used_sets.append(key)
        cross = (max(t["bbox"][2] for t in group) if orient == "y"
                 else float(np.median([_c(t)[1] for t in group])))
        order = sorted(range(len(group)), key=lambda k: pos[k])
        axes.append(Axis(orient, a, b, r2, [(group[k][value_key], pos[k]) for k in order], cross, min(pos), max(pos),
                         unit=unit, ticks=[group[k]["text"] for k in order] if unit else [],
                         dropped=[t["text"] for t in dropped]))

    def fit_ok(group, orient):
        if len(group) < 3:
            return None
        pos = [(_c(t)[1] if orient == "y" else _c(t)[0]) for t in group]
        vals = [t[value_key] for t in group]
        if len(set(vals)) < 3 or len(set(round(p) for p in pos)) < 3:
            return None
        a, b, r2 = _fit(list(zip(vals, pos)))
        if (orient == "y" and a >= 0) or (orient == "x" and a <= 0):
            return None
        return a, b, r2

    def residual_outlier(group, orient, f):
        """Tek bir etiket doğrudan belirgin sapıyorsa (OCR hatası) onu atınca kalanlar neredeyse kusursuz mu?
        R² bunu yakalamaz: 0/500/1000/1540/2000 dizisinde R² 0.9996 ama eksen ~%1 kayar."""
        if len(group) < 4:
            return None
        pos = [(_c(t)[1] if orient == "y" else _c(t)[0]) for t in group]
        vals = [t[value_key] for t in group]
        span = (max(vals) - min(vals)) or 1.0
        res = [abs(v - (f[0] * p_ + f[1])) for v, p_ in zip(vals, pos)]
        k = int(np.argmax(res))
        rest = group[:k] + group[k + 1:]
        g = fit_ok(rest, orient)
        if not g:
            return None
        res2 = [abs(t[value_key] - (g[0] * (_c(t)[1] if orient == "y" else _c(t)[0]) + g[1])) for t in rest]
        if res[k] > 0.01 * span and max(res2) < 0.002 * span:
            return k, g
        return None

    def try_group(group: list[dict], orient: str):
        f = fit_ok(group, orient)
        if f and f[2] >= 0.995:
            out = residual_outlier(group, orient, f)
            if out:
                k, g = out
                accept(group[:k] + group[k + 1:], orient, *g, dropped=[group[k]])
            else:
                accept(group, orient, *f, dropped=[])
            return
        if len(group) >= 4:  # bir etiketi atarak dene: kalanlar neredeyse kusursuz doğru olmalı
            best = None
            for k in range(len(group)):
                rest = group[:k] + group[k + 1:]
                g = fit_ok(rest, orient)
                if g and g[2] >= 0.999 and (best is None or g[2] > best[1][2]):
                    best = (k, g)
            if best:
                k, g = best
                accept(group[:k] + group[k + 1:], orient, *g, dropped=[group[k]])

    tol_x = max(8.0, 0.012 * W)
    for key in (2, 0):  # sağa hizalı (çoğu sol eksen), sonra sola hizalı (sağ eksenler)
        for g in _cluster(nums, lambda t: t["bbox"][key], tol_x):
            try_group(sorted(g, key=lambda t: _c(t)[1]), "y")
    tol_y = max(6.0, 0.01 * H)
    for g in _cluster(nums, lambda t: _c(t)[1], tol_y):
        try_group(sorted(g, key=lambda t: _c(t)[0]), "x")
    return axes


_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def date_ordinal(text: str) -> Optional[tuple[float, str]]:
    """Tarih benzeri tick etiketi -> (sıra değeri, birim). "2017.5"/"2017-05"/"2017年5月" -> ay;
    "2020-03-15"/"3/15" -> gün; "Jan"/"January 2020" -> ay. Düz yıllar ("2015") sayısal eksende kalır."""
    import datetime as dt

    t = text.strip().replace("．", ".")
    m = re.fullmatch(r"((?:19|20)\d\d)\s*[.\-/年]\s*(\d{1,2})\s*月?", t)
    if m and 1 <= int(m.group(2)) <= 12:
        return int(m.group(1)) * 12 + int(m.group(2)) - 1, "month"
    m = re.fullmatch(r"((?:19|20)\d\d)[.\-/](\d{1,2})[.\-/](\d{1,2})", t)
    if m:
        try:
            return float(dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).toordinal()), "day"
        except ValueError:
            return None
    m = re.fullmatch(r"(\d{1,2})\s*[/.\-月]\s*(\d{1,2})\s*日?", t)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        mo, d = (a, b) if a <= 12 else (b, a)
        try:
            return float(dt.date(2001, mo, d).toordinal()), "day"
        except ValueError:
            return None
    m = re.fullmatch(r"([A-Za-z]{3,9})\.?\s*('?\d{2,4})?", t)
    if m and m.group(1)[:3].lower() in _MONTHS:
        y = m.group(2)
        year = (int(y.strip("'")) + (2000 if len(y.strip("'")) == 2 else 0)) if y else 0
        return year * 12 + _MONTHS[m.group(1)[:3].lower()] - 1, "month"
    return None


def find_date_axes(texts: list[dict], W: int, H: int) -> list[Axis]:
    """Tarih etiketli eksenler (Gantt şemaları, zaman serileri). Değer = ilk tick'ten bu yana geçen birim."""
    out = []
    for unit in ("month", "day"):
        cands = []
        for t in texts:
            d = date_ordinal(t["text"])
            if d and d[1] == unit:
                cands.append({**t, "_ord": d[0]})
        if len(cands) < 3:
            continue
        base = min(c["_ord"] for c in cands)
        for c in cands:
            c["_rel"] = c["_ord"] - base
        for ax in find_axes(cands, W, H, value_key="_rel", unit=unit):
            first = min(ax.labels, key=lambda vp: vp[1])[0]  # değerleri ilk tick'e göre yeniden sıfırla
            ax.b -= first
            ax.labels = [(v - first, p) for v, p in ax.labels]
            out.append(ax)
    return out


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


def detect_marks(img: np.ndarray) -> tuple[list[Mark], list[Pie], dict]:
    """Çubuk, nokta ve pastaları WORK_SIDE ölçeğinde bul; koordinatları orijinale çevir.
    Üçüncü değer: çizgi takibi için renk kümeleri (ctx)."""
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
    if not pies:
        # çok düşük kontrastlı pastalar (koyu zeminde koyu dilimler, chart_2): daha hassas ön plan eşiğiyle
        # yeniden dene. Yalnızca pasta için; çubuk/nokta tespiti JPEG gürültüsünden etkilenmesin diye değil.
        fg_low = (np.linalg.norm(lab - bg_lab, axis=2) > 5).astype(np.uint8)
        labels_low, centers_low = _color_clusters(small, fg_low)
        pies = _detect_pies(small, fg_low, labels_low, centers_low, inv)
        # renkleri ayırt edilemiyorsa (chart_2: 8 koyu dilim 2 "black" dilime birleşti) paylar yanıltıcı olur
        pies = [p for p in pies if len({s.color for s in p.sectors}) == len(p.sectors)
                and not any(s.color in ("black", "gray") for s in p.sectors)]
    if pies:  # pasta içindeki parçaları çubuk/nokta sayma
        marks = [m for m in marks if not any(math.dist((m.cx, m.cy), p.center) < p.radius for p in pies)]
    return marks, pies, {"labels": labels, "centers": centers, "inv": inv}


def _detect_pies(small, fg, labels, centers, inv) -> list[Pie]:
    h, w = small.shape[:2]
    # etiket çizgileri ve yazılar pastaya yapışınca daire testi düşüyor (chart_5): önce ince yapıları at
    k_open = max(5, int(0.02 * min(h, w)) | 1)
    opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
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
        elif x_axes and m.kind == "bar" and (m.box[2] - m.box[0]) > (m.box[3] - m.box[1]):
            # yatay eksen yalnızca yatay (eni boyundan büyük) çubuklar için: chart_61'de dikey çubuklar ay
            # adlarından oluşan tarih eksenine bağlanıp "Gantt çubuğu" sanılıyordu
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


def _on_axis(t: dict, ax: Axis, W: int, H: int) -> bool:
    pos = _c(t)[1] if ax.orient == "y" else _c(t)[0]
    if not any(abs(pos - p) < 1 for _, p in ax.labels):
        return False
    if ax.orient == "y":
        return abs(t["bbox"][2] - ax.cross) <= max(8.0, 0.012 * W) or abs(t["bbox"][0] - ax.cross) <= 0.2 * W
    return abs(_c(t)[1] - ax.cross) <= max(6.0, 0.01 * H)


def _trace_lines(facts: ChartFacts, ctx: dict) -> None:
    """İşaretçisiz çizgi grafikleri: her kategori etiketinin x konumunda çizginin y'sini oku (chart_61 "May")."""
    W, H = facts.size
    labels, centers, inv = ctx["labels"], ctx["centers"], ctx["inv"]
    if labels is None or not len(centers):
        return
    y_axes = sorted([(i, a) for i, a in enumerate(facts.axes, 1) if a.orient == "y" and not a.unit],
                    key=lambda t: t[1].cross)
    for n, (i, ax) in enumerate(y_axes):
        x_lo = ax.cross
        x_hi = y_axes[n + 1][1].cross - 0.05 * W if n + 1 < len(y_axes) else W
        rng = ax.hi - ax.lo
        y_top, y_bot = ax.lo - 0.05 * rng, ax.hi + 0.05 * rng
        cats = [t for t in facts.texts if x_lo < _c(t)[0] < x_hi and ax.hi < _c(t)[1] < ax.hi + 0.12 * H
                and not _on_axis(t, ax, W, H)]
        if len(cats) < 3:
            continue
        s = 1.0 / inv
        r0, r1 = max(0, int(y_top * s)), min(labels.shape[0], int(y_bot * s) + 1)
        max_run = max(2, int(0.04 * (r1 - r0)))
        for k, c in enumerate(centers):
            name = color_name(c)
            if name in ("white",):
                continue
            found = []
            for t in cats:
                cx = _c(t)[0]
                if any(m.kind == "point" and m.color == name and abs(m.cx - cx) < 0.01 * W for m in facts.marks):
                    continue  # işaretçi zaten değer veriyor
                col = int(cx * s)
                ys = np.nonzero((labels[r0:r1, max(0, col - 1):col + 2] == k).any(axis=1))[0]
                if not len(ys):
                    continue
                runs = np.split(ys, np.nonzero(np.diff(ys) > 1)[0] + 1)
                if len(runs) != 1 or len(runs[0]) > max_run:
                    continue  # çizgi değil (çubuk gövdesi, ızgara, yazı)
                y = (r0 + runs[0].mean()) * inv
                found.append(Mark("line", name, [cx - 2, y - 2, cx + 2, y + 2], axis=i, hi=ax.value(y),
                                  category=t["text"]))
            vals = [m.hi for m in found]
            if len(found) >= 3 and len(found) >= 0.6 * len(cats) and np.std(vals) > 0.01 * abs(ax.a * rng):
                facts.marks.extend(found)


_GLUED_DATE = re.compile(r"(?:19|20)\d\d[.\-/](?:1[0-2]|0?[1-9])(?=(?:19|20)\d\d|\D|$)")
_NOISE = "~·•‧∙|"


def _tokens(text: str) -> Optional[list[tuple[str, int, int]]]:
    """Satırı (parça, başlangıç, bitiş) listesine böl; her parça sayı ya da tarih olmalı, yoksa None.
    Boşluksuz yapışık tarihler de ayrılır: "2018.32018.4" -> "2018.3", "2018.4"."""
    out = []
    for m in re.finditer(r"\S+", text):
        part, start = m.group(0).strip(_NOISE), m.start() + (len(m.group(0)) - len(m.group(0).lstrip(_NOISE)))
        if not part:
            continue
        if numeric_value(part) is not None or date_ordinal(part):
            out.append((part, start, start + len(part)))
            continue
        glued = list(_GLUED_DATE.finditer(part))
        if len(glued) >= 2 and "".join(g.group(0) for g in glued) == part:
            out += [(g.group(0), start + g.start(), start + g.end()) for g in glued]
            continue
        return None
    return out


def split_tick_lines(lines: list[dict]) -> list[dict]:
    """OCR yakın tick etiketlerini tek satırda birleştirebiliyor ("2017.6 2017.7 2017.8" ya da boşluksuz
    "2018.32018.4", chart_13). Satırdaki TÜM parçalar sayı veya tarih ise satırı parçalara böl; x konumu
    karakter sırasıyla orantılı tahmin edilir."""
    out = []
    for l in lines:
        toks = _tokens(l["text"])
        if not toks or len(toks) < 2:
            out.append(l)
            continue
        x1, y1, x2, y2 = l["bbox"]
        n = max(1, len(l["text"]))
        for part, i, j in toks:
            out.append({**l, "text": part, "bbox": [x1 + (x2 - x1) * i / n, y1, x1 + (x2 - x1) * j / n, y2],
                        "split": True})
    return out


def reread_tick_bands(img: np.ndarray, lines: list[dict]) -> list[dict]:
    """Tam görsel OCR'ı sıkışık tick dizilerini bozabiliyor ("1811111111", chart_13). Çok rakamlı ama sayı/tarih
    olarak ayrıştırılamayan satırların bulunduğu SATIR şeridini 2x büyütüp yeniden oku; o satırları değiştir."""
    H, W = img.shape[:2]
    bad = [l for l in lines if sum(ch.isdigit() for ch in l["text"]) >= 6 and not _tokens(l["text"])]
    if not bad:
        return lines
    out = list(lines)
    for b in bad:
        if b not in out:
            continue
        cy = (b["bbox"][1] + b["bbox"][3]) / 2
        h = b["bbox"][3] - b["bbox"][1]
        row = [l for l in out if abs((l["bbox"][1] + l["bbox"][3]) / 2 - cy) <= 0.6 * h]
        x1 = max(0, int(min(l["bbox"][0] for l in row)) - 10)
        x2 = min(W, int(max(l["bbox"][2] for l in row)) + 10)
        y1, y2 = max(0, int(cy - 1.2 * h)), min(H, int(cy + 1.2 * h))
        new = run_ocr(img[y1:y2, x1:x2], upscale=2.0, min_conf=0.4)
        if not new or not any(_tokens(n["text"]) for n in new):
            continue
        for n in new:
            n["bbox"] = [n["bbox"][0] + x1, n["bbox"][1] + y1, n["bbox"][2] + x1, n["bbox"][3] + y1]
            n["reread"] = True
        out = [l for l in out if l not in row] + new
    return out


def extract(img: np.ndarray) -> ChartFacts:
    H, W = img.shape[:2]
    up = 2.0 if max(H, W) < 900 else min(1.0, OCR_SIDE / max(H, W))
    raw = run_ocr(img, upscale=up, min_conf=0.0)  # tek OCR geçişi
    # güvenli satırlar + bozuk tick bandı adayları (düşük güvenli ama çok rakamlı: "1811111111")
    lines = [l for l in raw if l["conf"] >= 0.4 or sum(ch.isdigit() for ch in l["text"]) >= 6]
    lines = reread_tick_bands(img, lines)
    lines = split_tick_lines([l for l in lines if l["conf"] >= 0.4 or l.get("reread")])
    for t in lines:
        t["value"] = numeric_value(t["text"])
    facts = ChartFacts(size=[W, H], texts=lines)
    nums = [t for t in lines if t["value"] is not None]
    num_axes = find_axes(nums, W, H)
    date_axes = find_date_axes(lines, W, H)
    # aynı etiketlerden hem sayısal hem tarih ekseni çıktıysa ("2017.5".."2017.9") tarih ekseni kazanır
    num_axes = [a for a in num_axes if not any(
        d.orient == a.orient and abs(d.cross - a.cross) < 0.02 * max(W, H) and not (a.hi < d.lo or d.hi < a.lo)
        for d in date_axes)]
    facts.axes = num_axes + date_axes
    on_axis = {id(t) for ax in facts.axes for t in lines if _on_axis(t, ax, W, H)}
    facts.marks, facts.pies, ctx = detect_marks(img)
    _attach(facts, [t for t in nums if id(t) not in on_axis])
    _trace_lines(facts, ctx)
    if not facts.axes and any(m.kind == "bar" for m in facts.marks):
        facts.notes.append("no numeric axis recognized; bar values are only available from printed labels")
    return facts
