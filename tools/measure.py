"""Ölçüm araçları: read_chart, count_objects. Çıktı "bakılacak görsel" değil, güvenilirlik beyanlı SAYIDIR.

Neden: dev koşularında kalan hataların en büyük grubu hassas değer isteyen grafik soruları (şıklar %1-3 arayla)
ve yoğun sayımlar (şıklar ~%7 arayla). Planner araç çıktısını gözle yeniden okuyordu; counting_37'de araç
"toplam alan / tek nesne alanı = 281" (gold 287) dediği halde planner bunu "kaba" bulup kullanmadı. Bu araçlar
her sayının yanına ölçülmüş bir hata payı / tutarlılık etiketi koyar ki planner neye güvenebileceğini bilsin.

read_chart: verifiers/chart_extract.py'deki çıkarıcıyı (OpenCV + OCR) KULLANIR, değiştirmez; üstüne:
  - çubuk yönü (dikey/yatay) çubuk kalınlıklarının tutarlılığından seçilir ve değer o yöndeki eksenden okunur
    (çıkarıcı dikey ekseni öncelediği için yıl etiketli yatay çubuklarda değeri yıl ekseninden okuyabiliyordu);
  - çubuk uçları tam çözünürlükte, kenar yumuşatma payı hesaba katılarak alt piksel hassasiyetle bulunur;
  - tick etiketleri ızgara çizgilerine oturtulur (bazı grafiklerde etiket çizginin ÜSTÜNDE durur: merkezi
    tick konumu sanmak ~7 px kaydırıyordu);
  - hata payı ölçülür: eksen uydurma artığı + kenar belirsizliği; basılı veri etiketi olan çubuklarda eksen
    okuması etiketle karşılaştırılır ve fark hata payına katılır;
  - eksen yoksa ama en az iki çubukta basılı etiket varsa ölçek etiketlerden kurulur (ortak taban varsayımıyla);
  - noktalarda hem x hem y değeri ve aynı renkli noktalar için doğrusal eğilim;
  - görsel eğik / dönük görünüyorsa ya da eksen kalibre edilemediyse bunu AÇIKÇA söyler, değer uydurmaz.

count_objects: birkaç bağımsız bölütleme (eşik varyantları, uyarlamalı eşik, renk maskesi) x birkaç sayım
yöntemi (bileşen, iki seviyede watershed, uzaklık dönüşümü tepe sayısı, toplam alan / tek nesne alanı).
Sayıyı yalnızca ARALIK olarak ve yöntemlerin uyumuna göre etiketle verir: "consistent" (dar aralık), "rough",
"unreliable". Kalabalık/fotoğraf sahnelerinde "unreliable" demek aracın görevidir.
"""
from __future__ import annotations

import math
import re
import statistics
from typing import Optional

import cv2
import numpy as np

from common.types import Observation, Tool
from tools._cv import (COLORS, HSV_RANGES, as_bgr, as_gray, boolean, clamp_box, ensure_binary, enum, is_binary,
                       line_thickness, num, put_label)
from tools._frame import fbox

MAX_TEXT = 760          # planner bir gözlemin ~800 karakterini görür (agent.max_obs_chars); metin buna sığmalı


# ====================================================================== ortak
def _fmt(v: Optional[float], err: Optional[float] = None) -> str:
    """Değeri hata payının anlamlı basamağına göre yaz (hata 0.3 ise 1 ondalık)."""
    if v is None:
        return "?"
    if err is not None and err > 0:
        d = max(0, min(4, -int(math.floor(math.log10(err))) + 1))
    else:
        d = max(0, min(4, 3 - int(math.floor(math.log10(abs(v))))) if v else 0)
    s = f"{v:.{d}f}"
    return s


def _ferr(err: float) -> str:
    if err <= 0:
        return "0"
    d = max(0, min(4, -int(math.floor(math.log10(err))) + 1))
    return f"{err:.{d}f}".rstrip("0").rstrip(".") if "." in f"{err:.{d}f}" else f"{err:.{d}f}"


def _crop_region(image: np.ndarray, x1, y1, x2, y2) -> tuple[np.ndarray, tuple[int, int], list[str]]:
    if None in (x1, y1, x2, y2):
        return image, (0, 0), []
    h, w = image.shape[:2]
    (a, b, c, d), notes = clamp_box(x1, y1, x2, y2, w, h, min_size=8)
    return image[b:d, a:c], (a, b), notes


# ====================================================================== read_chart
def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(as_bgr(img), cv2.COLOR_BGR2LAB).astype(np.float32)


def _gridlines(lab: np.ndarray, bg: np.ndarray, axis_orient: str, span: tuple[int, int, int, int]) -> list[float]:
    """İnce, uzun ızgara çizgilerinin konumları (alt piksel ağırlık merkezi). axis_orient 'y' -> yatay çizgiler
    (satır konumu), 'x' -> dikey çizgiler (sütun konumu). span = aranacak bölge (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = span
    reg = lab[y1:y2, x1:x2]
    if reg.size == 0 or min(reg.shape[:2]) < 8:
        return []
    if axis_orient == "x":
        reg = reg.transpose(1, 0, 2)
    diff = (np.linalg.norm(reg - bg, axis=2) > 10).astype(np.uint8) * 255
    L = reg.shape[1]
    k = max(15, int(0.12 * L))
    longh = cv2.morphologyEx(diff, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    thick = cv2.morphologyEx(longh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 6)))
    thin = cv2.subtract(longh, thick)
    prof = (thin > 0).mean(axis=1)
    rows = np.flatnonzero(prof >= 0.2)
    out = []
    if rows.size:
        for grp in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
            wts = prof[grp]
            out.append(float((grp * wts).sum() / wts.sum()) + 0.5 + (y1 if axis_orient == "y" else x1))
    return out


class _Scale:
    """Konum -> değer: değer = a * konum + b; hata modeli konum başına px_err ve sabit cal_err."""

    def __init__(self, a: float, b: float, cal_err: float, source: str, ticks: list, axis_idx: Optional[int],
                 orient: str, note: str = ""):
        self.a, self.b, self.cal_err, self.source = a, b, cal_err, source
        self.ticks, self.axis_idx, self.orient, self.note = ticks, axis_idx, orient, note
        self.grid: list = []      # ızgaraya oturtulduysa çizgi konumları (piksel)

    def value(self, pos: float) -> float:
        return self.a * pos + self.b

    def err(self, px_err: float) -> float:
        return self.cal_err + abs(self.a) * px_err


def _calibrate_axis(ax, lab: np.ndarray, bg: np.ndarray, W: int, H: int, idx: int, texts: list) -> _Scale:
    """Ekseni (chart_extract.Axis) ölçeğe çevir; mümkünse tick etiketlerini ızgara çizgilerine oturt."""
    vals = [v for v, _ in ax.labels]
    pos = [p for _, p in ax.labels]
    a, b = ax.a, ax.b
    resid = [abs(v - (a * p + b)) for v, p in zip(vals, pos)]
    # etiket kutusu yüksekliği (konum belirsizliğinin ölçeği)
    heights = [t["bbox"][3] - t["bbox"][1] if ax.orient == "y" else t["bbox"][2] - t["bbox"][0] for t in texts
               if any(abs(((t["bbox"][1] + t["bbox"][3]) / 2 if ax.orient == "y" else (t["bbox"][0] + t["bbox"][2]) / 2)
                          - p) < 1 for p in pos)]
    lab_h = float(np.median(heights)) if heights else 10.0
    note = ""
    # ızgara çizgileri: dikey eksende etiketlerin sağındaki, yatay eksende üstündeki çizim alanı
    if ax.orient == "y":
        span = (int(min(W - 1, ax.cross + 4)), int(max(0, ax.lo - 0.6 * (ax.hi - ax.lo) / max(1, len(pos) - 1))),
                W, int(min(H, ax.hi + lab_h * 2)))
    else:
        span = (int(max(0, ax.lo - lab_h * 2)), 0, int(min(W, ax.hi + lab_h * 2)), int(max(1, ax.cross - lab_h / 2)))
    lines = _gridlines(lab, bg, ax.orient, span) if ax.unit is None else []
    snapped = None
    if len(lines) >= 3 and len(pos) >= 3:
        step = abs(pos[-1] - pos[0]) / max(1, len(pos) - 1)
        offs = []
        for p in pos:
            d = min(lines, key=lambda q: abs(q - p))
            offs.append(d - p)
        offs = np.array(offs)
        ok = np.abs(offs) <= min(max(1.2 * lab_h, 4.0), 0.45 * step)
        if ok.sum() >= max(3, int(math.ceil(0.7 * len(pos)))) and float(np.std(offs[ok])) <= 1.5:
            sp = [p + o for p, o, k in zip(pos, offs, ok) if k]
            sv = [v for v, k in zip(vals, ok) if k]
            a2, b2 = np.polyfit(sp, sv, 1)
            res2 = [abs(v - (a2 * p + b2)) for v, p in zip(sv, sp)]
            if max(res2) <= abs(a2) * 1.0 + 1e-9:   # çizgiler değerlerle tam doğrusal (en çok 1 px sapma)
                snapped = (float(a2), float(b2), res2, float(np.median(offs[ok])))
    if snapped:
        a, b, res2, off = snapped
        cal = float(max(res2)) + abs(a) * 0.5
        if abs(off) >= 2:
            note = f"tick labels sit {abs(off):.0f} px {'above' if (off > 0) == (ax.orient == 'y') else 'beside'} their gridlines; calibrated on the gridlines"
        else:
            note = "calibrated on gridlines"
        src = "axis+grid"
    else:
        # etiket merkezi = tick varsayımı: artık + etiket boyunun %10'u kadar (en az 1 px) belirsizlik. Dev'de
        # ızgarasız eksenlerde ölçülen hata (chart_55, 87, 95: 0.01-0.17 birim) bu payın 1/3'ünden küçüktü;
        # etiketin çizginin üstünde durduğu biçim ızgaraya oturtma ile ayrıca ele alınıyor
        cal = float(max(resid)) + abs(a) * max(1.0, 0.1 * lab_h)
        src = "axis"
    sc = _Scale(float(a), float(b), cal, src, sorted(vals), idx, ax.orient, note)
    if snapped:
        sc.grid = lines
    return sc


def _edge_profile(lab: np.ndarray, box: list, vertical: bool) -> Optional[tuple[float, float, np.ndarray]]:
    """Çubuğun uzunluk yönündeki iki ucunu alt piksel hassasiyetle bul. Çubuk rengine benzerlik profili
    (kenar yumuşatmalı satırlar kısmi değer alır) 0.5 eşiğinden geçirilir. -> (başlangıç, bitiş, renk)"""
    H, W = lab.shape[:2]
    x1, y1, x2, y2 = box
    if not vertical:   # yatay çubuk: transpoze edip aynı kod
        lab = lab.transpose(1, 0, 2)
        x1, y1, x2, y2 = y1, x1, y2, x2
        H, W = W, H
    bw = x2 - x1
    c1, c2 = int(round(x1 + 0.3 * bw)), int(round(x2 - 0.3 * bw))
    if c2 <= c1:
        c1, c2 = int(math.floor((x1 + x2) / 2)), int(math.floor((x1 + x2) / 2)) + 1
    m = max(4, int(0.25 * (y2 - y1)) + 4)
    r1, r2 = max(0, int(y1) - m), min(H, int(math.ceil(y2)) + m)
    strip = lab[r1:r2, max(0, c1):min(W, c2)]
    if strip.size == 0:
        return None
    core = lab[int(y1 + 0.35 * (y2 - y1)):int(math.ceil(y2 - 0.35 * (y2 - y1))) + 1, max(0, c1):min(W, c2)]
    if core.size == 0:
        return None
    col = np.median(core.reshape(-1, 3), axis=0)
    d = np.linalg.norm(strip - col, axis=2).mean(axis=1)     # satır başına ortalama renk uzaklığı
    mid = int(round((y1 + y2) / 2)) - r1
    mid = min(max(mid, 0), len(d) - 1)

    def walk(step: int) -> Optional[float]:
        """mid satırından step yönünde yürü; ilk belirgin farklı satır j. Satır kapsaması f = 1 - d / d_dış;
        kenar = mid satırının sınırından itibaren kapsamaların toplamı (kenar yumuşatmalı satır kısmi sayılır)."""
        i = mid
        while 0 <= i + step < len(d):
            j = i + step
            if d[j] > 12:
                k = j + step
                d_out = max(d[j], d[k]) if 0 <= k < len(d) else d[j]
                rows = range(mid + step, j + step, step)
                cov = float(sum(np.clip(1 - d[r] / d_out, 0, 1) for r in rows))
                return (mid - cov) if step < 0 else (mid + 1 + cov)
            i = j
        return None

    top, bot = walk(-1), walk(+1)
    if top is None or bot is None:
        return None
    return top + r1, bot + r1, col


def _bar_orientation(bars: list, axes: list) -> Optional[str]:
    """'v' dikey, 'h' yatay çubuk. Çubuk kalınlığı (dikeyde en) tutarlıdır, uzunluk değişir."""
    has_y = any(a.orient == "y" and a.unit is None for a in axes)
    has_x = any(a.orient == "x" for a in axes)

    def biggest_cluster(vals: list, tol: float) -> int:
        v = np.array(vals, float)
        return max((int((np.abs(v - x) <= tol).sum()) for x in v), default=0)

    if len(bars) >= 3:
        # ortak taban: dikey çubukların alt kenarları, yatay çubukların sol kenarları aynı hizadadır
        tol = 2.5
        nv = biggest_cluster([m.box[3] for m in bars], tol)
        nh = biggest_cluster([m.box[0] for m in bars], tol)
        if nv >= 3 and nv >= 1.5 * nh:
            return "v"
        if nh >= 3 and nh >= 1.5 * nv:
            return "h"
        ws = np.array([m.box[2] - m.box[0] for m in bars], float)
        hs = np.array([m.box[3] - m.box[1] for m in bars], float)
        cvw, cvh = ws.std() / max(1e-6, ws.mean()), hs.std() / max(1e-6, hs.mean())
        if cvw < 0.6 * cvh:
            return "v"
        if cvh < 0.6 * cvw:
            return "h"
    if has_y and not has_x:
        return "v"
    if has_x and not has_y:
        return "h"
    if bars:
        return "v" if np.median([m.box[3] - m.box[1] for m in bars]) >= np.median([m.box[2] - m.box[0] for m in bars]) else "h"
    return None


def _text_center(t) -> tuple[float, float]:
    b = t["bbox"]
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _legend(facts, used: set, lab: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """Lejant girdileri: küçük kare/yuvarlak işaret + hemen sağındaki metin -> [(Lab rengi, seri adı)].
    Renk ADI değil ölçülen renk kullanılır: iki farklı mavi ("blue" ve lacivert) aynı adı alıyordu (chart_95)."""
    out = []
    words = [t for t in facts.texts if t.get("value") is None]
    for m in facts.marks:
        if id(m) in used:
            continue
        w, h = m.box[2] - m.box[0], m.box[3] - m.box[1]
        if not (0.4 <= w / max(h, 1e-6) <= 2.5) or max(w, h) > 0.06 * max(facts.size):
            continue
        best = None
        for t in words:
            tx1, ty1, tx2, ty2 = t["bbox"]
            cy = (ty1 + ty2) / 2
            if abs(cy - m.cy) <= max(h, ty2 - ty1) * 0.8 and 0 <= tx1 - m.box[2] <= 3 * max(w, h) + 6:
                if best is None or tx1 < best["bbox"][0]:
                    best = t
        if best is None:
            continue
        cx, cy = int(round(m.cx)), int(round(m.cy))
        r = max(1, int(min(w, h) / 4))
        patch = lab[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].reshape(-1, 3)
        if patch.size and not any(nm_ == best["text"] for _, nm_ in out):
            out.append((np.median(patch, axis=0), best["text"]))
    return out


def _series_names(items: list, legend: list) -> None:
    """Her öğeye (Lab rengi '_lab' anahtarında) en yakın lejant girdisinin adını ver (Lab uzaklığı < 20).
    Lejantsız ve aynı adı taşıyan farklı renkleri 'dark'/'light' ile ayır."""
    for it in items:
        c = it.get("_lab")
        if c is None:
            continue
        if legend:
            d, name = min(((float(np.linalg.norm(c - lc)), n) for lc, n in legend), key=lambda t: t[0])
            if d < 20:
                it["series"] = name
    by_name: dict = {}
    for it in items:
        if it.get("_lab") is not None and "series" not in it:
            by_name.setdefault(it["color"], []).append(it)
    for name, group in by_name.items():
        Ls = np.array([g["_lab"][0] for g in group])
        if len(group) >= 2 and Ls.max() - Ls.min() > 40:   # aynı ad, belirgin farklı açıklık: iki ayrı seri
            mid = (Ls.max() + Ls.min()) / 2
            for g in group:
                g["color"] = ("light " if g["_lab"][0] > mid else "dark ") + name


def _category(m, words: list, vertical: bool, base_pos: float, W: int, H: int) -> Optional[str]:
    best, bd = None, 1e18
    for t in words:
        tx, ty = _text_center(t)
        if vertical:
            if abs(tx - m.cx) > max(0.6 * (m.box[2] - m.box[0]), 0.02 * W) or ty < base_pos - 2 or ty > base_pos + 0.15 * H:
                continue
            d = (ty - base_pos) + 2 * abs(tx - m.cx)
        else:
            if abs(ty - m.cy) > max(0.6 * (m.box[3] - m.box[1]), 0.015 * H) or tx > base_pos + 2 or tx < base_pos - 0.45 * W:
                continue
            d = (base_pos - tx) + 2 * abs(ty - m.cy)
        if d < bd:
            best, bd = t, d
    return best["text"] if best is not None else None


def _num(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    mm = re.search(r"-?\d+(?:[.,]\d+)*", s.replace(" ", ""))
    if not mm:
        return None
    t = mm.group(0)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", t):
        t = t.replace(",", "")
    else:
        t = t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


MAX_REREADS = 3   # chart_extract.reread_tick_bands sınırı: her yeniden okuma bir OCR geçişi (yoğun yükte saniyeler)


def _extract(img: np.ndarray):
    """verifiers.chart_extract.extract ile aynı adımlar, tek farkla: sıkışık tick bandı yeniden okumaları
    MAX_REREADS ile sınırlı (chart_87'de 19 bant yeniden okunuyordu: paralel koşu yükünde 20 sn aracı aşıyor).
    chart_extract'in kendi fonksiyonlarını çağırır; mantık orada kalır."""
    import verifiers.chart_extract as ce

    H, W = img.shape[:2]
    up = 2.0 if max(H, W) < 900 else min(1.0, ce.OCR_SIDE / max(H, W))
    raw = ce.run_ocr(img, upscale=up, min_conf=0.0)
    lines = [l for l in raw if l["conf"] >= 0.4 or sum(ch.isdigit() for ch in l["text"]) >= 6]
    bad = [l for l in lines if sum(ch.isdigit() for ch in l["text"]) >= 6 and not ce._tokens(l["text"])]
    bad.sort(key=lambda l: -sum(ch.isdigit() for ch in l["text"]))
    held = bad[MAX_REREADS:]
    held_ids = {id(l) for l in held}
    lines = ce.reread_tick_bands(img, [l for l in lines if id(l) not in held_ids]) + held
    lines = ce.split_tick_lines([l for l in lines if l["conf"] >= 0.4 or l.get("reread")])
    for t in lines:
        t["value"] = ce.numeric_value(t["text"])
    facts = ce.ChartFacts(size=[W, H], texts=lines)
    nums = [t for t in lines if t["value"] is not None]
    num_axes = ce.find_axes(nums, W, H)
    date_axes = ce.find_date_axes(lines, W, H)
    num_axes = [a for a in num_axes if not any(
        d.orient == a.orient and abs(d.cross - a.cross) < 0.02 * max(W, H) and not (a.hi < d.lo or d.hi < a.lo)
        for d in date_axes)]
    # düzensiz adımlı "eksenler" (aynı hizadaki veri etiketleri, chart_82: 49% 51% 60%) atılır
    num_axes = [a for a in num_axes if _regular_ticks([v for v, _ in a.labels])]
    facts.axes = num_axes + date_axes
    on_axis = {id(t) for ax in facts.axes for t in lines if ce._on_axis(t, ax, W, H)}
    facts.marks, facts.pies, ctx = ce.detect_marks(img)
    ce._attach(facts, [t for t in nums if id(t) not in on_axis])
    ce._trace_lines(facts, ctx)
    return facts


def _regular_ticks(vals: list) -> bool:
    """Gerçek eksen tick'leri eşit adımlıdır (OCR bazılarını kaçırmışsa adımın tam katları). Aynı satıra denk
    gelen veri etiketleri (49%, 51%, 60%) böyle değildir: sahte eksen."""
    v = sorted(set(float(x) for x in vals))
    if len(v) < 3:
        return False
    d = np.diff(v)
    step = float(d.min())
    if step <= 0:
        return False
    k = d / step
    return bool(np.all(np.abs(k - np.round(k)) <= 0.05) and k.max() <= 4)


def _mode_color(lab: np.ndarray) -> np.ndarray:
    """En sık renk (Lab, 6 birimlik nicemle)."""
    px = lab.reshape(-1, 3)
    if len(px) > 200_000:
        px = px[:: len(px) // 200_000 + 1]
    q = np.round(px / 6)
    vals, counts = np.unique(q, axis=0, return_counts=True)
    return px[np.all(q == vals[counts.argmax()], axis=1)].mean(axis=0)


def _tick_step(ax) -> float:
    pos = sorted(p for _, p in ax.labels)
    return (pos[-1] - pos[0]) / max(1, len(pos) - 1)


def chart_reading(image: np.ndarray) -> dict:
    """read_chart'ın çekirdeği (aracı sarmalamadan test/deney için). Koordinatlar verilen görselin pikseli."""
    from tools.quality import dominant_skew

    img = as_bgr(image)
    H, W = img.shape[:2]
    facts = _extract(img)
    lab = _lab(img)
    border = np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3), lab[:, :3].reshape(-1, 3),
                             lab[:, -3:].reshape(-1, 3)])
    bg_border = _mode_color(border)
    bg_plot = _mode_color(lab)          # çizim alanı zemini çoğunlukla görselin en sık rengidir

    warnings: list[str] = []
    skew = dominant_skew(as_gray(img))
    if skew is not None:
        warnings.append(f"the chart looks tilted by about {abs(skew):.0f} deg: level it first (rotate angle={skew:.1f}), "
                        f"axis readings on a tilted chart are not valid")
    # yazı yönü: uzun metin kutularının çoğu dikeyse grafik 90 derece dönük olabilir
    longs = [t for t in facts.texts if len(re.sub(r"\W", "", t["text"])) >= 4]
    tall = [t for t in longs if (t["bbox"][3] - t["bbox"][1]) > 1.5 * (t["bbox"][2] - t["bbox"][0])]
    if len(longs) >= 3 and len(tall) >= 0.5 * len(longs):
        warnings.append("most text runs vertically: the chart is probably rotated by 90 deg; fix the orientation "
                        "first (check_orientation)")
    if len(facts.texts) <= 2 and not facts.pies:
        warnings.append("almost no text could be read (rotated, mirrored, noisy or blurred?)")

    scales: dict[int, _Scale] = {i: _calibrate_axis(ax, lab, bg_plot, W, H, i, facts.texts)
                                 for i, ax in enumerate(facts.axes, 1)}

    # --- çubuklar: zemin renginde "çubuklar" (ızgara hücreleri) çubuk değildir
    bars = []
    for m in facts.marks:
        if m.kind != "bar":
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in m.box)
        core = lab[y1 + (y2 - y1) // 4: y2 - (y2 - y1) // 4 + 1, x1 + (x2 - x1) // 4: x2 - (x2 - x1) // 4 + 1]
        if core.size:
            c = np.median(core.reshape(-1, 3), axis=0)
            if min(np.linalg.norm(c - bg_border), np.linalg.norm(c - bg_plot)) < 8:
                continue
        bars.append(m)
    # nokta işaretçisiyle aynı yerde duran küçük kare "çubuk" işaretçinin kendisidir
    # yazı kutusunun içindeki "işaretçiler" harf parçasıdır (o, 0, 8 ...)
    def in_text(m) -> bool:
        return any(t["bbox"][0] <= m.cx <= t["bbox"][2] and t["bbox"][1] <= m.cy <= t["bbox"][3] for t in facts.texts)

    pts_marks = [m for m in facts.marks if m.kind == "point" and not in_text(m)]
    # lejant işaretçisi: hemen sağında hizalı bir metin olan tek işaretçi (veri noktası sayılmaz)
    legend_ids = set()
    for m in pts_marks:
        sz = max(m.box[2] - m.box[0], m.box[3] - m.box[1])
        for t in facts.texts:
            if t.get("value") is None and abs(_text_center(t)[1] - m.cy) <= 0.8 * max(sz, t["bbox"][3] - t["bbox"][1]) \
                    and 0 <= t["bbox"][0] - m.box[2] <= 3 * sz + 6:
                legend_ids.add(id(m))
                break
    pts_marks = [m for m in pts_marks if id(m) not in legend_ids]
    bars = [b for b in bars if not any(abs(b.cx - p.cx) < 3 and abs(b.cy - p.cy) < 3 for p in pts_marks)]

    def legend_like(m) -> bool:
        """Küçük, kareye yakın, hemen sağında hizalı metin olan işaret: lejant."""
        w, h = m.box[2] - m.box[0], m.box[3] - m.box[1]
        if not (0.4 <= w / max(h, 1e-6) <= 2.5) or max(w, h) > 0.05 * max(W, H):
            return False
        return any(t.get("value") is None and abs(_text_center(t)[1] - m.cy) <= 0.8 * max(h, t["bbox"][3] - t["bbox"][1])
                   and 0 <= t["bbox"][0] - m.box[2] <= 3 * max(w, h) + 6 for t in facts.texts)

    bars = [b for b in bars if not legend_like(b)]
    orient = _bar_orientation(bars, facts.axes)
    vertical = orient == "v"
    want = "y" if vertical else "x"

    def axis_texts(ax) -> set:
        ids = set()
        for t in facts.texts:
            c = _text_center(t)[1] if ax.orient == "y" else _text_center(t)[0]
            if any(abs(c - p) < 1 for _, p in ax.labels):
                ids.add(id(t))
        return ids

    out_bars, used, used_axes = [], set(), set()
    for m in bars:
        sc = None
        cands = [(i, a) for i, a in enumerate(facts.axes, 1) if a.orient == want and a.unit is None]
        if vertical and cands:
            left = [(i, a) for i, a in cands if a.cross <= m.box[0] + 0.02 * W] or cands
            i, a = min(left, key=lambda t: abs(m.cx - t[1].cross))
            st = _tick_step(a)
            # y aşağı doğru artar: a.lo en üstteki etiket. Uç en çok bir tick adımı taşabilir
            if a.lo - 1.0 * st <= m.box[1] and m.box[3] <= a.hi + 0.35 * st:
                sc = scales[i]
        elif cands:
            below = [(i, a) for i, a in cands if a.cross >= m.cy] or cands
            i, a = min(below, key=lambda t: abs(m.cy - t[1].cross))
            st = _tick_step(a)
            if a.lo - 0.35 * st <= m.box[0] and m.box[2] <= a.hi + 1.0 * st:
                sc = scales[i]
        prof = _edge_profile(lab, m.box, vertical)
        if prof is None:
            continue
        p0, p1, bar_lab = prof
        start, end = (p1, p0) if vertical else (p0, p1)   # başlangıç: dikeyde alt kenar, yatayda sol kenar
        rec = {"color": m.color, "_lab": bar_lab, "box": [round(v, 1) for v in m.box], "start_px": round(start, 2),
               "end_px": round(end, 2), "label": m.label, "_mark": m}
        if sc is not None and sc.grid and min(abs(start - g) for g in sc.grid) <= 2.0 \
                and min(abs(end - g) for g in sc.grid) <= 2.0:
            continue   # iki ucu da ızgara çizgisinde: iki çizgi arasındaki zemin hücresi (chart_70)
        if sc is not None:
            rec.update(axis=sc.axis_idx, base=sc.value(start), end=sc.value(end), err=sc.err(0.5))
            used_axes.add(sc.axis_idx)
        elif cands or (m.label is None):
            # bir değer ekseni var ama çubuk onun aralığında değil (lejant karesi vb.) ya da hiçbir şey okunmuyor
            if cands:
                continue
        out_bars.append(rec)
        used.add(id(m))
    # ortak taban: çubukların en sık başlangıç kenarı
    base_pos = None
    if out_bars:
        st = np.array([b["start_px"] for b in out_bars])
        best = max(st, key=lambda s: int((np.abs(st - s) <= 2).sum()))
        if int((np.abs(st - best) <= 2).sum()) >= max(2, 0.2 * len(st)):
            base_pos = float(np.median(st[np.abs(st - best) <= 2]))
    for b in out_bars:
        b["on_base"] = base_pos is not None and abs(b["start_px"] - base_pos) <= 2
    value_axis_ids = set()
    for i in used_axes:
        value_axis_ids |= axis_texts(facts.axes[i - 1])
    for b in out_bars:
        m = b["_mark"]
        bp = base_pos if base_pos is not None else b["start_px"]
        words = [t for t in facts.texts if id(t) not in value_axis_ids and t["text"] != m.label]
        b["category"] = _category(m, words, vertical, bp, W, H)
    # basılı veri etiketlerini çubuklara YENİDEN bağla: çıkarıcının bağlaması ilk gelen çubuğu seçiyor, ince
    # gruplanmış çubuklarda komşuya kayıyordu (chart_97). Etiket, çubuğun ucunun hemen ötesinde (ya da içinde)
    # ve çubuk kalınlığı içinde hizalı olmalı; adaylar puana göre sıralanıp bire bir atanır.
    pairs = []
    for t in facts.texts:
        if _num(t["text"]) is None or id(t) in value_axis_ids:
            continue
        tx, ty = _text_center(t)
        th = (t["bbox"][3] - t["bbox"][1]) if vertical else (t["bbox"][2] - t["bbox"][0])
        for k, bb in enumerate(out_bars):
            x1, y1, x2, y2 = bb["box"]
            inside = x1 <= tx <= x2 and y1 <= ty <= y2
            if vertical:
                perp = abs(tx - (x1 + x2) / 2) - 0.5 * (x2 - x1)
                d = (bb["end_px"] - ty) if bb["end_px"] <= bb["start_px"] else (ty - bb["end_px"])
            else:
                perp = abs(ty - (y1 + y2) / 2) - 0.5 * (y2 - y1)
                d = (tx - bb["end_px"]) if bb["end_px"] >= bb["start_px"] else (bb["end_px"] - tx)
            if perp > 2:
                continue
            if inside:
                pairs.append((max(perp, 0) + 0.5 * th, id(t), k, t["text"]))
            elif -0.5 * th <= d <= 2.5 * th + 4:
                pairs.append((max(perp, 0) + abs(d), id(t), k, t["text"]))
    for bb in out_bars:
        bb["label"] = None
    done_t, done_b = set(), set()
    for sc_, tid, k, txt in sorted(pairs):
        if tid in done_t or k in done_b:
            continue
        out_bars[k]["label"] = txt
        done_t.add(tid)
        done_b.add(k)
    # basılı etiketler: eksen okumasıyla karşılaştır (etiket uç değeri ya da segment uzunluğu olabilir);
    # çelişen etiket yanlış çubuğa bağlanmıştır: listeden çıkar
    checks, loose_labels, signed = [], [], []
    for b in out_bars:
        lv = _num(b["label"])
        if lv is None or "end" not in b:
            continue
        dv = min([b["end"], b["end"] - b["base"]], key=lambda v: abs(v - lv))
        if "%" in (b["label"] or "") and abs(dv - lv) > 0.1 * abs(lv) + b["err"]:
            continue   # yüzde etiketi başka bir ölçeğe (ikinci eksene) ait olabilir
        if abs(dv - lv) <= 0.1 * max(abs(lv), 1e-9) + b["err"]:
            checks.append(abs(dv - lv))
            signed.append((b["axis"], lv - dv))
        else:
            loose_labels.append(b["label"])
            b["label"] = None
    # en az 3 basılı etiket eksen okumasından SİSTEMATİK olarak farklıysa (etiket merkezi / tick kayması)
    # okumaları o farkın medyanı kadar düzelt; kalan dağılım hata payı olur (chart_97: hepsi ~20 düşük)
    offset_note = None
    if len(signed) >= 3:
        ax_i = statistics.mode([a for a, _ in signed])
        ds = np.array([d for a, d in signed if a == ax_i])
        if len(ds) >= 3:
            off = float(np.median(ds))
            spread = float(np.max(np.abs(ds - off)))
            if abs(off) > spread / 2 and abs(off) > 0.25 * abs(scales[ax_i].a):
                for b in out_bars:
                    if b.get("axis") == ax_i:
                        b["base"] += off
                        b["end"] += off
                        b["err"] = spread + abs(scales[ax_i].a) * 1.0
                        b["offset_corrected"] = True
                checks = [abs(d - off) for d in ds]
                offset_note = (f"readings shifted by {'+' if off > 0 else ''}{_fmt(off, spread or None)} so that they "
                               f"match the {len(ds)} printed labels (residual <= {_ferr(spread)})")
    if checks:
        worst = max(checks)
        for b in out_bars:
            if "err" in b:
                b["err"] = max(b["err"], worst)
    # taban kontrolü: çubukların çoğu ortak bir tabandan başlıyor ve eksen 0'ı kapsıyorsa taban 0 okunmalı;
    # okunmuyorsa ölçek kaymıştır (eğik/yanlış eşlenmiş etiket): fark hata payına eklenir ve söylenir
    base_note = None
    on_base = [b for b in out_bars if "end" in b and base_pos is not None and abs(b["start_px"] - base_pos) <= 2]
    if on_base and len(on_base) >= 0.5 * len([b for b in out_bars if "end" in b]):
        ax_i = statistics.mode([b["axis"] for b in on_base])
        sc0 = scales.get(ax_i)
        if sc0 is not None and sc0.ticks and min(sc0.ticks) <= 0 <= max(sc0.ticks) and not offset_note:
            z = sc0.value(base_pos)
            e0 = max(b["err"] for b in on_base)
            if abs(z) > e0:
                base_note = f"the bars' common base line reads {_fmt(z, e0)} instead of 0, so the scale is off by about that much"
                for b in out_bars:
                    if b.get("axis") == ax_i:
                        b["err"] = max(b["err"], abs(z))
    # eksen yoksa: basılı etiketlerden ölçek (değer = a * uç + c; tabanı ortak, en az 2 etiketli çubuk)
    label_scale = None
    if out_bars and not any("end" in b for b in out_bars):
        pts = [(b["end_px"], _num(b["label"])) for b in out_bars if _num(b["label"]) is not None
               and (base_pos is None or abs(b["start_px"] - base_pos) <= 2)]
        if base_pos is not None and len(pts) >= 2 and len({round(p) for p, _ in pts}) >= 2:
            P = np.array([p for p, _ in pts] + [base_pos]); V = np.array([v for _, v in pts] + [0.0])
            a, c = np.polyfit(P, V, 1)
            res = np.abs(V - (a * P + c))
            span = float(V.max() - V.min()) or 1.0
            if res.max() <= 0.02 * span + abs(a) * 1.5:
                cal = float(res.max()) + abs(a) * 0.5
                label_scale = _Scale(float(a), float(c), cal, "printed labels", [], None, want,
                                     f"fits {len(pts)} printed labels and a zero base line within ±{_ferr(cal)}")
                for b in out_bars:
                    if abs(b["start_px"] - base_pos) <= 2:
                        b.update(base=label_scale.value(b["start_px"]), end=label_scale.value(b["end_px"]),
                                 err=label_scale.err(0.5), axis=None)
    # ölçek yoksa: etiketli çubuklarda uzunluk / değer oranı ne kadar sabit? (oranların güvenilirliği)
    proportionality = None
    if not any("end" in b for b in out_bars):
        ks = []
        for b in out_bars:
            lv = _num(b["label"])
            ln = abs(b["end_px"] - b["start_px"])
            if b["on_base"] and lv and lv > 0 and ln >= 8:
                ks.append(lv / ln)
        if len(ks) >= 2:
            kk = np.array(ks)
            proportionality = (float((kk.max() - kk.min()) / np.median(kk)), len(ks))
    # --- noktalar: x ve y değeri
    pts_out = []
    for m in pts_marks:
        ys = [(i, a) for i, a in enumerate(facts.axes, 1) if a.orient == "y" and a.unit is None]
        xs = [(i, a) for i, a in enumerate(facts.axes, 1) if a.orient == "x" and a.unit is None]
        rec = {"color": m.color, "center": [round(m.cx, 1), round(m.cy, 1)], "label": m.label}
        if ys:
            left = [(i, a) for i, a in ys if a.cross <= m.cx] or ys
            i, a = min(left, key=lambda t: abs(m.cx - t[1].cross))
            st = _tick_step(a)
            if a.lo - st <= m.cy <= a.hi + 0.35 * st:
                rec.update(y=scales[i].value(m.cy), y_err=scales[i].err(1.0), y_axis=i)
        if xs:
            below = [(i, a) for i, a in xs if a.cross >= m.cy] or xs
            i, a = min(below, key=lambda t: abs(m.cy - t[1].cross))
            st = _tick_step(a)
            if a.lo - 0.35 * st <= m.cx <= a.hi + st:
                rec.update(x=scales[i].value(m.cx), x_err=scales[i].err(1.0), x_axis=i)
        if "y" in rec or m.label:
            pts_out.append(rec)
            used_axes |= {rec.get("y_axis"), rec.get("x_axis")} - {None}
    trends = []
    by_color: dict = {}
    for p in pts_out:
        if "x" in p and "y" in p:
            by_color.setdefault(p["color"], []).append(p)
    for c, ps in by_color.items():
        if len(ps) >= 5:
            X = np.array([p["x"] for p in ps]); Y = np.array([p["y"] for p in ps])
            if np.ptp(X) > 0:
                keep = np.ones(len(X), bool)
                for _ in range(2):   # aykırı noktaları (lejant, etiket parçası) iki turda at
                    a, b_ = np.polyfit(X[keep], Y[keep], 1)
                    res = np.abs(Y - (a * X + b_))
                    mad = float(np.median(res[keep])) or 1e-9
                    keep = res <= max(4 * 1.4826 * mad, 1e-9)
                    if keep.sum() < 5:
                        keep[:] = True
                        break
                a, b_ = np.polyfit(X[keep], Y[keep], 1)
                Yk = Y[keep]
                r2 = 1 - ((Yk - (a * X[keep] + b_)) ** 2).sum() / max(1e-9, ((Yk - Yk.mean()) ** 2).sum())
                trends.append({"color": c, "n": int(keep.sum()), "n_out": int((~keep).sum()), "slope": float(a),
                               "intercept": float(b_), "r2": float(r2)})
    # --- pastalar
    pies = []
    for p in facts.pies:
        secs = [{"color": s.color, "share_pct": round(100 * s.share, 1), "label": s.label,
                 "printed": s.value_label} for s in sorted(p.sectors, key=lambda s: -s.share)]
        pies.append({"donut": p.donut, "center": [round(v) for v in p.center], "radius": round(p.radius),
                     "sectors": secs, "err_pp": 1.0})
    legend = _legend(facts, used, lab)
    if len(legend) >= 2:      # tek girdili lejant her öğede tekrar edip metni şişirir
        _series_names(out_bars, legend)
    else:
        _series_names(out_bars, [])
    for b in out_bars:
        b.pop("_lab", None)
    legend = {n: [round(float(v), 1) for v in c] for c, n in legend}
    for b in out_bars:
        b.pop("_mark", None)
    printed = [t["text"] for t in facts.free_numbers] + loose_labels
    calibrated = any("end" in b for b in out_bars) or any("y" in p for p in pts_out) or bool(pies)
    if pies:
        ctype = "donut chart" if all(p["donut"] for p in pies) else "pie chart"
    elif any("end" in b for b in out_bars):
        ctype = ("vertical" if vertical else "horizontal") + " bar chart"
    elif any("y" in p for p in pts_out):
        ctype = "line/scatter chart (markers)"
    elif out_bars:
        ctype = ("vertical" if vertical else "horizontal") + " bars without a readable value scale"
    else:
        ctype = "unrecognized (no bars, markers or pie found)"
    if not calibrated:
        warnings.append("no value scale could be calibrated (needs >= 3 readable, aligned tick labels, or printed "
                        "labels on >= 2 bars)")
    if base_note:
        warnings.append(base_note)
    notes = [offset_note] if offset_note else []
    marker_counts: dict = {}
    for m in pts_marks:
        marker_counts[m.color] = marker_counts.get(m.color, 0) + 1
    return {"chart_type": ctype, "size": [W, H], "calibrated": calibrated, "scales": scales,
            "marker_counts": marker_counts, "notes": notes, "proportionality": proportionality,
            "used_axes": sorted(used_axes), "label_scale": label_scale, "bars": out_bars, "points": pts_out,
            "trends": trends, "pies": pies, "legend": legend, "printed_numbers": printed, "label_checks": checks,
            "warnings": warnings}


def _scale_desc(s: _Scale, i: int) -> str:
    where = "vertical" if s.orient == "y" else "horizontal"
    if s.source == "printed labels":
        return f"no readable axis; scale built from printed bar labels ({s.note})"
    t = s.ticks
    tk = ", ".join(_fmt(v) for v in t) if len(t) <= 5 else f"{_fmt(t[0])}..{_fmt(t[-1])} ({len(t)} ticks)"
    return f"axis {i} ({where}) {tk}" + (f", {s.note}" if s.note else "")


def chart_text(r: dict, color: Optional[str] = None, max_chars: int = MAX_TEXT) -> tuple[str, int]:
    """Planner'a gösterilen sıkı metin. -> (metin, listelenmeyen öğe sayısı)"""
    parts = [f"read_chart: {r['chart_type']}."]
    if r["warnings"]:
        parts.append(("NOT RELIABLE: " if not r["calibrated"] else "WARNING: ") + "; ".join(r["warnings"]) + ".")
    for i in r["used_axes"]:
        parts.append(_scale_desc(r["scales"][i], i) + ".")
    if r["label_scale"] is not None:
        parts.append(_scale_desc(r["label_scale"], 0) + ".")
    leg = r["legend"]

    def nm(c, it=None):
        return it["series"] if it is not None and it.get("series") else c

    sections: list[tuple[str, list[str]]] = []
    for n in r.get("notes") or []:
        parts.append(n[0].upper() + n[1:] + ".")
    scaled = [b for b in r["bars"] if (color is None or b["color"].split()[-1] == color) and "end" in b]
    if scaled:
        items = []
        for b in scaled:
            cat = f"'{b['category']}' " if b.get("category") else ""
            e = b["err"]
            v = (_fmt(b["end"], e) if abs(b["base"]) <= max(e, 1e-9) * 1.5 else
                 f"{_fmt(b['base'], e)} to {_fmt(b['end'], e)} (length {_fmt(b['end'] - b['base'], e)})")
            lab = f" [printed {b['label']}]" if b.get("label") else ""
            items.append(f"{cat}{nm(b['color'], b)} {v}{lab}")
        errs = [b["err"] for b in scaled]
        hdr = (f"Bars (values ±{_ferr(max(errs))}, measured bound" +
               (f"; matches {len(r['label_checks'])} printed labels within {_ferr(max(r['label_checks']))}"
                if r["label_checks"] else "") + ")")
        sections.append((hdr + ": ", items))
    else:
        # ölçek yok: çubuk uzunlukları piksel olarak (oranlar için); tabandan başlayanlar önce
        raw = [b for b in r["bars"] if (color is None or b["color"].split()[-1] == color) and b.get("on_base")
               and abs(b["end_px"] - b["start_px"]) >= 8] if not r["pies"] else []
        if len(raw) >= 2:
            items = []
            for b in raw:
                cat = f"'{b['category']}' " if b.get("category") else ""
                lab = f" [printed {b['label']}]" if b.get("label") else ""
                items.append(f"{cat}{nm(b['color'], b)} {abs(b['end_px'] - b['start_px']):.1f} px{lab}")
            prop = r.get("proportionality")
            pnote = (f"; lengths of {prop[1]} labelled bars are proportional to their printed values within "
                     f"{prop[0]:.1%}, so ratios carry about that error" if prop else
                     "; proportionality to values is unchecked")
            sections.append((f"Bar lengths from the common base line, in pixels (±0.5 px edge error{pnote}): ", items))
    pts = [p for p in r["points"] if color is None or p["color"].split()[-1] == color]
    if pts:
        items = []
        for p in pts:
            xs = f"x={_fmt(p['x'], p['x_err'])} " if "x" in p else ""
            ys = f"y={_fmt(p['y'], p['y_err'])}" if "y" in p else ""
            lab = f" [printed {p['label']}]" if p.get("label") else ""
            items.append(f"{nm(p['color'])} {xs}{ys}{lab}".strip())
        e = max([p.get("y_err", 0) for p in pts] or [0])
        trend = "".join(f" {t['color']} markers ({t['n']}" + (f", {t['n_out']} outliers dropped" if t["n_out"] else "")
                        + f") fit y = {t['slope']:.4g}*x + {t['intercept']:.4g} (R^2 {t['r2']:.3f})." for t in r["trends"] if color is None or t["color"].split()[-1] == color)
        sections.append((f"Markers" + (f" (y ±{_ferr(e)})" if e else "") + ":" + trend + " ", items))
    for p in r["pies"]:
        items = [f"{nm(s['color'])} {s['share_pct']:.1f}%" + (f" '{s['label']}'" if s["label"] else "")
                 + (f" [printed {s['printed']}]" if s["printed"] else "")
                 for s in p["sectors"] if color is None or s["color"].split()[-1] == color]
        sections.append((f"{'Donut' if p['donut'] else 'Pie'} sectors (share of drawn area ±1 pp; sector-to-label "
                         f"matching is by position): ", items))
    if r.get("marker_counts") and not any("end" in b for b in r["bars"]):
        mc = sorted(r["marker_counts"].items(), key=lambda kv: -kv[1])
        parts.append("Round markers found by color (legend and text excluded): " + ", ".join(f"{c} {n}" for c, n in mc) + ".")
    if r["printed_numbers"]:
        sections.append(("Printed numbers not attached to any element: ", r["printed_numbers"][:12]))
    text = " ".join(parts)
    rest = 0
    for hdr, items in sections:
        shown = []
        for it in items:
            if len(text) + len(hdr) + sum(len(s) + 2 for s in shown) + len(it) + 70 > max_chars:
                rest += 1
                continue
            shown.append(it)
        if shown:
            text += " " + hdr + "; ".join(shown) + "."
    if rest:
        text += f" (+{rest} more: call again with color=... or a region box)"
    return text, rest


def _round_floats(o, nd=4):
    if isinstance(o, float):
        return float(f"{o:.{nd}g}")
    if isinstance(o, dict):
        return {k: _round_floats(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_round_floats(v, nd) for v in o]
    return o


class ReadChart(Tool):
    name = "read_chart"
    description = ("MEASURE a chart's data (OpenCV + OCR, no guessing): chart type, axis calibration from the tick "
                   "labels, and each bar / line marker / pie sector with its color, category and value ± a "
                   "measured error bound; printed data labels; linear trend of markers. Run it on the upright, "
                   "cleaned chart (fix rotation/mirroring/noise first): it says NOT RELIABLE when the chart looks "
                   "rotated or no axis could be calibrated. Optional color filter or region box to focus.")
    output_frames = {"region": "box"}
    params_schema = {
        "type": "object",
        "properties": {
            "color": enum("only list elements of this color", ["any"] + [c for c in HSV_RANGES], "any"),
            "x1": num("optional region to read: left edge, pixels", frame="x"),
            "y1": num("optional region: top edge, pixels", frame="y"),
            "x2": num("optional region: right edge (exclusive), pixels", frame="x"),
            "y2": num("optional region: bottom edge (exclusive), pixels", frame="y"),
            "annotate": boolean("return a view with the measured elements numbered (shown to you only)", True),
        },
    }

    def run(self, image: np.ndarray, color: str = "any", x1=None, y1=None, x2=None, y2=None,
            annotate: bool = True) -> Observation:
        img, (ox, oy), notes = _crop_region(as_bgr(image), x1, y1, x2, y2)
        r = chart_reading(img)
        col = None if color in (None, "any") else color
        text, rest = chart_text(r, col)
        if notes:
            text += " Note: " + "; ".join(notes) + "."
        data = {"chart_type": r["chart_type"], "calibrated": r["calibrated"], "n_bars": len(r["bars"]),
                "n_points": len(r["points"]), "n_sectors": sum(len(p["sectors"]) for p in r["pies"])}
        if ox or oy:
            data["region"] = [ox, oy, ox + img.shape[1], oy + img.shape[0]]
        # ayrıntı: planner metni görür; yapılandırılmış veri iz kaydında / verifier'larda
        data["_detail"] = _round_floats({
            "warnings": r["warnings"],
            "scales": {str(i): {"a": s.a, "b": s.b, "err": s.cal_err, "source": s.source, "ticks": s.ticks,
                                "orient": s.orient, "note": s.note} for i, s in r["scales"].items()},
            "label_scale": (None if r["label_scale"] is None else
                            {"a": r["label_scale"].a, "b": r["label_scale"].b, "err": r["label_scale"].cal_err}),
            "bars": r["bars"], "points": r["points"], "trends": r["trends"], "pies": r["pies"],
            "legend": r["legend"], "printed_numbers": r["printed_numbers"], "offset": [ox, oy]})
        out = None
        if annotate and (r["bars"] or r["points"]):
            out = as_bgr(img).copy()
            t = line_thickness(out)
            k = 0
            for b in r["bars"]:
                if col and b["color"].split()[-1] != col:
                    continue
                k += 1
                bx = [int(round(v)) for v in b["box"]]
                cv2.rectangle(out, (bx[0], bx[1]), (bx[2], bx[3]), COLORS["magenta"], t)
                if "end" in b:
                    put_label(out, _fmt(b["end"], b["err"]), (bx[0], bx[1] - 3), COLORS["magenta"])
            for p in r["points"]:
                if col and p["color"].split()[-1] != col:
                    continue
                c = (int(p["center"][0]), int(p["center"][1]))
                cv2.circle(out, c, 3 * t + 2, COLORS["magenta"], t)
            data["_display_only"] = True
        return Observation(text=text, image=out, data=data)


# ====================================================================== count_objects
COUNT_MAX_SIDE = 1600
CONSISTENT_SPREAD = 0.15   # (en büyük - en küçük) / medyan: şıklar ~%7 arayla, bu aralık en çok ~2 şık kapsar
ROUGH_SPREAD = 0.35
LIKELY_MARGIN = 0.05        # tüm yöntemlerin aynı biçimde kaçırdığı/birleştirdiği nesneler için pay (VARSAYIM;
                            # dev'de pirinç: yöntemler 113-116, gerçek 117). Sayım verifier'ının bandıyla aynı


def _open(mask: np.ndarray, k: int = 3) -> np.ndarray:
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def _segmentations(img: np.ndarray, color: Optional[str], polarity: str) -> list[tuple[str, np.ndarray]]:
    """Bağımsız ön plan maskeleri (nesneler beyaz)."""
    if is_binary(as_gray(img)) and img.ndim == 2 or (img.ndim == 3 and is_binary(as_gray(img))
                                                     and np.array_equal(img[..., 0], img[..., 1])):
        m, _ = ensure_binary(as_gray(img))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return [("mask", m), ("mask eroded 1px", cv2.erode(m, k)), ("mask dilated 1px", cv2.dilate(m, k))]
    bgr = as_bgr(img)
    out = []
    if color and color in HSV_RANGES:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        for name, ds, dv in (("color", 0, 0), ("color strict", 30, 30), ("color loose", -25, -25)):
            m = np.zeros(hsv.shape[:2], np.uint8)
            for lo, hi in HSV_RANGES[color]:
                lo2 = (lo[0], int(np.clip(lo[1] + ds, 0, 255)), int(np.clip(lo[2] + dv, 0, 255)))
                m |= cv2.inRange(hsv, np.array(lo2, np.uint8), np.array(hi, np.uint8))
            out.append((f"{name}:{color}", _open(m)))
        return out
    gray = cv2.GaussianBlur(as_gray(bgr), (5, 5), 0)
    t, light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if polarity == "auto":
        polarity = "light" if (light > 0).mean() <= 0.5 else "dark"
    lo_cls = gray[gray <= t]
    hi_cls = gray[gray > t]
    gap = float((hi_cls.mean() if hi_cls.size else 255) - (lo_cls.mean() if lo_cls.size else 0))
    d = max(4.0, 0.15 * gap)
    for name, tt in (("otsu", t), ("otsu-", t - d), ("otsu+", t + d)):
        _, m = cv2.threshold(gray, tt, 255, cv2.THRESH_BINARY)
        if polarity == "dark":
            m = cv2.bitwise_not(m)
        out.append((f"{name}:{polarity}", _open(m)))
    # yerel (uyarlamalı) eşik: aydınlatma eşitsizliğine dayanıklı, bağımsız bir bölütleme
    blk = max(15, (min(gray.shape) // 8) | 1)
    mode = cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
    c = 0.1 * gap if polarity == "dark" else -0.1 * gap
    am = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, mode, blk, c)
    out.append((f"adaptive:{polarity}", _open(am)))
    return out


def count_estimates(mask: np.ndarray) -> dict:
    """Bir maskeden yöntem başına sayım: bileşen, iki seviyede watershed, toplam alan / tek nesne alanı.
    Tek nesne alanı: watershed'in BÖLMEDİĞİ, kenara değmeyen bileşenlerin medyanı (kenarda kesik nesneler ve
    kırıntılar dışarıda; büyük tekleri dışlayan bir boy süzgeci yok, o yüzden dağılım kaymıyor).
    (Uzaklık dönüşümü tepe sayımı denendi: uzun nesnelerde (pirinç) nesne başına 2 tepe verdi, çıkarıldı.)"""
    from tools.analysis import _label_stats, _split_touching

    H, W = mask.shape[:2]
    noise = max(15.0, mask.size * 2e-5)       # kırıntı eşiği: sayılan nesneler görselin ~%0.002'sinden büyük
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    fg = float((mask > 0).mean())
    est: dict = {"fg_fraction": round(fg, 4)}
    areas = st[1:, cv2.CC_STAT_AREA].astype(float)
    big = areas >= noise
    if not big.any():
        return est
    med = float(np.median(areas[big]))
    keep = areas >= max(noise, 0.25 * med)
    est["components"] = int(keep.sum())
    ws = {}
    for lvl in (0.5, 0.7):
        labels, _ = _split_touching(mask, lvl)
        ws[lvl] = labels
        sa = np.array([s_[4] for s_ in _label_stats(labels)], float)
        sa = sa[sa >= noise]
        if sa.size:
            est[f"watershed_{lvl}"] = int((sa >= 0.25 * float(np.median(sa))).sum())
    # bileşen başına watershed parça sayısı (0.7 seviyesi, kırıntı boyu üstü parçalar)
    wl = ws[0.7]
    pair = np.stack([lab.ravel(), wl.ravel()], 1)
    pair = pair[(pair[:, 0] > 0) & (pair[:, 1] > 0)]
    parts_per = np.zeros(n, int)
    if pair.size:
        up, cnt = np.unique(pair, axis=0, return_counts=True)
        up = up[cnt >= noise]
        np.add.at(parts_per, up[:, 0], 1)
    x, y, w_, h_ = st[1:, 0], st[1:, 1], st[1:, 2], st[1:, 3]
    border = (x <= 0) | (y <= 0) | (x + w_ >= W) | (y + h_ >= H)
    single = keep & ~border & (parts_per[1:] == 1)
    sa = areas[single]
    if sa.size >= 3:
        wmed = float(np.sort(sa)[np.searchsorted(np.cumsum(np.sort(sa)), 0.5 * sa.sum())])  # alan ağırlıklı medyan
        sa = sa[sa >= 0.25 * wmed]
    if sa.size >= 3:
        one = float(np.median(sa))
        est["single_area"] = round(one, 1)
        est["single_cv"] = round(float(sa.std() / max(1e-9, sa.mean())), 3)
        est["n_singles"] = int(sa.size)
        giant = keep & (areas > 30 * one)
        if giant.any():
            est["ignored_large_regions"] = int(giant.sum())
            est["ignored_large_fraction"] = round(float(areas[giant].sum()) / mask.size, 3)
        est["area_ratio"] = int(round(float(areas[keep & ~giant].sum()) / one))
    else:
        est["single_area"] = None
    return est


METHODS = ("components", "watershed_0.5", "watershed_0.7", "area_ratio")


def count_summary(img: np.ndarray, color: Optional[str] = None, polarity: str = "auto") -> dict:
    """count_objects'in çekirdeği: tüm bölütleme x yöntem sayımları, aralık ve güvenilirlik etiketi."""
    h, w = img.shape[:2]
    s = min(1.0, COUNT_MAX_SIDE / max(h, w))
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    per, vals, reasons = {}, [], []
    for name, m in _segmentations(small, color, polarity):
        e = count_estimates(m)
        per[name] = e
        fg = e["fg_fraction"]
        if not (0.002 <= fg <= 0.6):
            e["skipped"] = f"foreground {fg:.1%} of the image"
            continue
        for k in METHODS:
            if e.get(k):
                vals.append((name, k, int(e[k])))
    out = {"per_mask": per, "estimates": [f"{n}/{k}={v}" for n, k, v in vals]}
    if not vals:
        out.update(label="unreliable", lo=None, hi=None, median=None,
                   reason="no usable segmentation (objects not separable by brightness/color)")
        return out
    nums = [v for _, _, v in vals]
    med = float(statistics.median(nums))
    lo, hi = min(nums), max(nums)
    spread = (hi - lo) / med if med else float("inf")
    n_masks = len({n for n, _, _ in vals})
    out.update(lo=lo, hi=hi, median=med, spread=round(spread, 3), n_estimates=len(nums), n_segmentations=n_masks,
               likely=[int(math.floor(lo * (1 - LIKELY_MARGIN) - 1)), int(math.ceil(hi * (1 + LIKELY_MARGIN) + 1))])
    cvs = [e.get("single_cv") for e in per.values() if e.get("single_cv") is not None and "skipped" not in e]
    if med < 3:
        reasons.append("fewer than 3 objects found")
    if n_masks < 2:
        reasons.append("only one usable segmentation")
    if not any(k == "area_ratio" for _, k, _ in vals):
        reasons.append("no clean single object to calibrate the size, so merged objects cannot be checked")
    if cvs and min(cvs) > 0.35:
        reasons.append("object sizes vary a lot")
    gi = [e.get("ignored_large_fraction", 0) for e in per.values() if "skipped" not in e]
    if gi and max(gi) >= 0.02:
        reasons.append(f"a large connected region ({max(gi):.0%} of the image) was not counted (background or a "
                       f"pile? crop to the objects with a region box)")
    if spread <= CONSISTENT_SPREAD and not reasons:
        label = "consistent"
    elif spread <= ROUGH_SPREAD and med >= 3:
        label = "rough"
    else:
        label = "unreliable"
    out.update(label=label, reason="; ".join(reasons))
    return out


class CountObjects(Tool):
    name = "count_objects"
    description = ("MEASURE a count with a reliability label. Runs several independent segmentations (3 thresholds "
                   "+ adaptive, or 3 color masks, or your binary mask) x 4 counting methods (components, watershed "
                   "at 2 levels, total area / one-object area) and reports the count ONLY as a range: CONSISTENT "
                   "(all agree within 15%), ROUGH, or UNRELIABLE (do not use). Works for separate similar blobs on "
                   "a plain background, not for people/animals in photos.")
    output_frames = {"region": "box"}
    params_schema = {
        "type": "object",
        "properties": {
            "color": enum("objects' color (named HSV range); 'any' = use brightness instead", ["any"] + list(HSV_RANGES),
                          "any"),
            "polarity": enum("brightness mode: objects darker or lighter than the background; auto = minority side",
                             ["auto", "dark", "light"], "auto"),
            "x1": num("optional region to count in: left edge, pixels", frame="x"),
            "y1": num("optional region: top edge, pixels", frame="y"),
            "x2": num("optional region: right edge (exclusive), pixels", frame="x"),
            "y2": num("optional region: bottom edge (exclusive), pixels", frame="y"),
            "annotate": boolean("return a view of the main segmentation with numbered objects (shown to you only)",
                                True),
        },
    }

    def run(self, image: np.ndarray, color: str = "any", polarity: str = "auto", x1=None, y1=None, x2=None,
            y2=None, annotate: bool = True) -> Observation:
        img, (ox, oy), notes = _crop_region(image, x1, y1, x2, y2)
        col = None if color in (None, "any") else color
        r = count_summary(img, col, polarity)
        if r["median"] is None:
            text = f"count_objects: UNRELIABLE - {r['reason']}. Do not use a tool count here."
        else:
            rng = f"{r['lo']}-{r['hi']}" if r["lo"] != r["hi"] else f"{r['lo']}"
            n = r["n_estimates"]
            if r["label"] == "consistent":
                lk = r["likely"]
                text = (f"count_objects: CONSISTENT {rng} ({n} estimates from {r['n_segmentations']} segmentations "
                        f"agree within {r['spread']:.0%}; median {r['median']:g}). Likely true count {lk[0]}-{lk[1]} "
                        f"(5% allowance for objects that every method misses or merges the same way).")
            elif r["label"] == "rough":
                lk = r["likely"]
                text = (f"count_objects: ROUGH {rng} (median {r['median']:g}; {n} estimates disagree by "
                        f"{r['spread']:.0%}). It only rules out options outside {lk[0]}-{lk[1]}; it cannot choose "
                        f"between options inside that range (do not pick the one nearest the median).")
            else:
                text = (f"count_objects: UNRELIABLE {rng} (estimates disagree by {r['spread']:.0%}"
                        + (f"; {r['reason']}" if r["reason"] else "") + "): do not use this count.")
            if r["label"] != "unreliable" and r["reason"]:
                text += f" Caveat: {r['reason']}."
            by_m: dict = {}
            for e in r["estimates"]:
                k, v = e.split("/", 1)[1].split("=")
                by_m.setdefault(k, []).append(int(v))
            text += " Per method (min-max over segmentations): " + ", ".join(
                f"{k} {min(v)}-{max(v)}" if min(v) != max(v) else f"{k} {v[0]}" for k, v in by_m.items()) + "."
        if notes:
            text += " Note: " + "; ".join(notes) + "."
        data = {"label": r["label"], "range": [r["lo"], r["hi"]], "likely": r.get("likely"), "median": r["median"],
                "spread": r.get("spread")}
        if ox or oy:
            data["region"] = [ox, oy, ox + img.shape[1], oy + img.shape[0]]
        data["_detail"] = r
        out = None
        if annotate and r["median"] is not None:
            name = next(iter(r["per_mask"]))
            h, w = img.shape[:2]
            s = min(1.0, COUNT_MAX_SIDE / max(h, w))
            small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
            m = dict(_segmentations(small, col, polarity))[name]
            out = as_bgr(small).copy()
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, COLORS["magenta"], line_thickness(out))
            data["_display_only"] = True
        return Observation(text=text[:1200], image=out, data=data)
