"""Sayma ve ölçme araçları: count_components, find_contours, detect_shapes.

Hepsi sayıyı/ölçüleri Observation.data'ya, işaretlenmiş görseli (annotate=True) Observation.image'a koyar.
İşaretlenmiş görsel YALNIZCA GÖSTERİM içindir (data["_display_only"]): döngü onu planner'a gösterir ama çalışma
görselini değiştirmez. Önceden ek açıklamalı renkli görsel çalışma görseli oluyordu; ikinci bir count_components
onu Otsu'yla yeniden eşikleyip anlamsız sayılar veriyordu (counting_37: maske 21 blob, ek açıklamadan 1-2).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Optional

import cv2
import numpy as np

from common.types import Observation, Tool
from tools._cv import (COLORS, area_summary, as_bgr, as_gray, bbox_of, boolean, ensure_binary, enum, is_binary,
                       line_thickness, num, odd, put_label)
from tools._frame import flen, len_unit

MAX_LISTED = 300  # data'da listelenen en fazla nesne


def _auto_min_area(img: np.ndarray) -> int:
    return int(max(10, img.shape[0] * img.shape[1] * 2e-5))


def _note(*notes: Optional[str]) -> str:
    ns = [n for n in notes if n]
    return (" Note: " + "; ".join(ns) + ".") if ns else ""


def _split_touching(mask: np.ndarray, split: float) -> tuple[np.ndarray, int]:
    """Mesafe dönüşümü + watershed ile birbirine değen nesneleri ayır. -> (etiket görseli, etiket sayısı)."""
    n, labels = cv2.connectedComponents(mask, connectivity=8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    # her bileşenin kendi maksimumuna göre eşikle: büyük ve küçük nesneler birlikte korunur
    maxes = np.zeros(n, np.float32)
    np.maximum.at(maxes, labels.ravel(), dist.ravel())
    sure_fg = ((dist >= split * maxes[labels]) & (mask > 0)).astype(np.uint8) * 255
    n_markers, markers = cv2.connectedComponents(sure_fg, connectivity=8)
    markers = markers + 1
    unknown = cv2.subtract(mask, sure_fg)
    markers[unknown > 0] = 0
    markers = cv2.watershed(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))
    markers[markers <= 1] = 0  # -1 sınır, 1 arka plan
    markers[mask == 0] = 0
    return markers, n_markers


def _label_stats(labels: np.ndarray) -> list[tuple]:
    """Etiket görüntüsündeki her etiket (>0) için (x, y, w, h, alan, cx, cy), tek geçişte.
    Etiket başına labels == i taraması O(etiket x piksel) idi: 600 blob / 12 MP ~10 sn."""
    W = labels.shape[1]
    flat = labels.ravel()
    nz = np.flatnonzero(flat > 0)
    if nz.size == 0:
        return []
    lab = flat[nz]
    order = np.argsort(lab, kind="stable")
    lab, pos = lab[order], nz[order]
    ys, xs = np.divmod(pos, W)
    starts = np.concatenate([[0], np.flatnonzero(np.diff(lab)) + 1])
    cnt = np.diff(np.concatenate([starts, [lab.size]]))
    x0, x1 = np.minimum.reduceat(xs, starts), np.maximum.reduceat(xs, starts)
    y0, y1 = np.minimum.reduceat(ys, starts), np.maximum.reduceat(ys, starts)
    sx, sy = np.add.reduceat(xs, starts), np.add.reduceat(ys, starts)
    return [(int(x0[k]), int(y0[k]), int(x1[k] - x0[k] + 1), int(y1[k] - y0[k] + 1), int(cnt[k]),
             float(sx[k] / cnt[k]), float(sy[k] / cnt[k])) for k in range(len(starts))]


class CountComponents(Tool):
    name = "count_components"
    description = ("Count separate white blobs in a binary mask (connected components), e.g. after threshold or "
                   "color_mask; non-binary input is auto-thresholded with Otsu. Filters blobs by area in pixels. "
                   "split_touching=true separates touching/overlapping objects with a distance-transform watershed. "
                   "Returns the count, areas and boxes, and an image with numbered boxes to check what was counted.")
    output_frames = {"objects[].bbox": "box", "objects[].center": "pt"}
    params_schema = {
        "type": "object",
        "properties": {
            "min_area": num("ignore blobs smaller than this many pixels (default: auto, ~0.002% of the image)",
                            0, 10_000_000, integer=True),
            "max_area": num("ignore blobs larger than this many pixels (0 = no limit)", 0, 100_000_000, 0,
                            integer=True),
            "split_touching": boolean("separate touching objects (watershed)", False),
            "split_level": num("watershed: core size as a fraction of each blob's max thickness; "
                               "higher = splits more", 0.1, 0.95, 0.6),
            "annotate": boolean("return an image with numbered boxes (shown to you; the working image stays the input mask)", True),
        },
    }

    def run(self, image: np.ndarray, min_area: Optional[int] = None, max_area: int = 0,
            split_touching: bool = False, split_level: float = 0.6, annotate: bool = True) -> Observation:
        mask, note = ensure_binary(image)
        if min_area is None:
            min_area = _auto_min_area(mask)
        if split_touching:
            labels, _ = _split_touching(mask, split_level)
            stats = _label_stats(labels)
        else:
            n, _, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
            stats = [(int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3]), int(st[i, 4]),
                      float(cen[i, 0]), float(cen[i, 1])) for i in range(1, n)]
        kept, small, large = [], 0, 0
        for s in stats:
            if s[4] < min_area:
                small += 1
            elif max_area and s[4] > max_area:
                large += 1
            else:
                kept.append(s)
        kept.sort(key=lambda s: (round(s[6] / max(1, mask.shape[0] / 20)), s[5]))  # satır satır, soldan sağa
        areas = [s[4] for s in kept]
        filt = f"; ignored {small} smaller than {min_area} px" if small else ""
        filt += f"; ignored {large} larger than {max_area} px" if large else ""
        text = (f"{len(kept)} components ({area_summary(areas)}){filt}"
                f"{' [touching objects split]' if split_touching else ''}.")
        total_area = int(sum(areas))
        text = text[:-1] + f"; total white area {total_area} px."
        if areas and max(areas) > 4 * float(np.median(areas)):
            text += (" Some blobs are >4x the median area (merged objects?); "
                     + ("" if split_touching else "consider split_touching=true or erode, or ")
                     + "estimate count = total white area / area of ONE object (from a blob that is clearly a "
                       "single object).")
        text += _note(note)
        data = {"count": len(kept), "min_area": int(min_area), "ignored_small": small, "ignored_large": large,
                "median_area": float(np.median(areas)) if areas else 0.0, "total_area": total_area,
                "objects": [{"bbox": bbox_of(*s[:4]), "area": s[4], "center": [round(s[5]), round(s[6])]}
                            for s in kept[:MAX_LISTED]]}
        out = None
        if annotate:
            out = as_bgr(mask).copy()
            t = line_thickness(out)
            for i, s in enumerate(kept, 1):
                cv2.rectangle(out, (s[0], s[1]), (s[0] + s[2], s[1] + s[3]), COLORS["red"], t)
                if len(kept) <= MAX_LISTED:
                    put_label(out, str(i), (s[0], s[1] - 2), COLORS["red"])
        if out is not None:
            data["_display_only"] = True
        return Observation(text=text, image=out, data=data)


class FindContours(Tool):
    name = "find_contours"
    description = ("Find object outlines in a binary mask (non-binary input is auto-thresholded) and measure each: "
                   "area, perimeter, bounding box, circularity (1 = circle), share of the total area, and vertex "
                   "count if approx_epsilon > 0 (3 = triangle, 4 = rectangle...). Use it to count shapes, compare "
                   "bar heights or pie-sector areas. Returns an image with the contours drawn and numbered.")
    output_frames = {"objects[].bbox": "box", "objects[].center": "pt"}
    params_schema = {
        "type": "object",
        "properties": {
            "mode": enum("'external' = outer outlines only; 'all' = also holes/nested outlines", ["external", "all"],
                         "external"),
            "min_area": num("ignore contours smaller than this many pixels (default: auto)", 0, 10_000_000,
                            integer=True),
            "max_area": num("ignore contours larger than this many pixels (0 = no limit)", 0, 100_000_000, 0,
                            integer=True),
            "approx_epsilon": num("polygon approximation tolerance as a fraction of the perimeter "
                                  "(0 = off, 0.02 typical)", 0, 0.2, 0),
            "annotate": boolean("return an image with the contours drawn (shown to you; the working image stays the input mask)", True),
        },
    }

    def run(self, image: np.ndarray, mode: str = "external", min_area: Optional[int] = None, max_area: int = 0,
            approx_epsilon: float = 0, annotate: bool = True) -> Observation:
        mask, note = ensure_binary(image)
        if min_area is None:
            min_area = _auto_min_area(mask)
        retr = cv2.RETR_EXTERNAL if mode == "external" else cv2.RETR_LIST
        contours, _ = cv2.findContours(mask, retr, cv2.CHAIN_APPROX_SIMPLE)
        items, small, large = [], 0, 0
        for c in contours:
            a = float(cv2.contourArea(c))
            if a < min_area:
                small += 1
                continue
            if max_area and a > max_area:
                large += 1
                continue
            p = float(cv2.arcLength(c, True))
            x, y, w, h = cv2.boundingRect(c)
            m = cv2.moments(c)
            cx, cy = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] else (x + w / 2, y + h / 2)
            it = {"area": round(a, 1), "perimeter": round(p, 1), "bbox": bbox_of(x, y, w, h),
                  "center": [round(cx), round(cy)],
                  "circularity": round(4 * math.pi * a / (p * p), 3) if p else 0.0, "_c": c}
            if approx_epsilon > 0:
                it["vertices"] = int(len(cv2.approxPolyDP(c, approx_epsilon * p, True)))
            items.append(it)
        items.sort(key=lambda d: -d["area"])
        total = sum(d["area"] for d in items) or 1.0
        for d in items:
            d["share"] = round(d["area"] / total, 4)
        areas = [d["area"] for d in items]
        filt = f"; ignored {small} smaller than {min_area} px" if small else ""
        filt += f"; ignored {large} larger than {max_area} px" if large else ""
        text = f"{len(items)} contours ({area_summary(areas)}){filt}."
        if items:
            top = ", ".join(f"#{i} {d['area']:.0f}px ({d['share']:.1%})" for i, d in enumerate(items[:6], 1))
            text += f" Largest: {top}."
        if approx_epsilon > 0 and items:
            hist = Counter(d["vertices"] for d in items)
            text += " Vertex counts: " + ", ".join(f"{k}:{v}" for k, v in sorted(hist.items())) + "."
        text += _note(note)
        out = None
        if annotate:
            out = as_bgr(mask).copy()
            t = line_thickness(out)
            cv2.drawContours(out, [d["_c"] for d in items], -1, COLORS["green"], t)
            if len(items) <= MAX_LISTED:
                for i, d in enumerate(items, 1):
                    put_label(out, str(i), tuple(d["center"]), COLORS["red"])
        objects = [{k: v for k, v in d.items() if k != "_c"} for d in items[:MAX_LISTED]]
        data = {"count": len(items), "min_area": int(min_area), "ignored_small": small, "ignored_large": large,
                "total_area": round(total if items else 0.0, 1), "objects": objects}
        if out is not None:
            data["_display_only"] = True
        return Observation(text=text, image=out, data=data)


class DetectShapes(Tool):
    name = "detect_shapes"
    description = ("Hough transform. shape='circle': find round objects (coins, cells, dots, pie charts); "
                   "lower 'sensitivity' finds more (and more false) circles. shape='line': find straight segments "
                   "(chart axes, grid lines, bar edges), optionally only horizontal or vertical. Radii and lengths are "
                   "in pixels; 0 = automatic. Returns the shapes and an image with them drawn.")
    description_norm1000 = ("Hough transform. shape='circle': find round objects (coins, cells, dots, pie charts); "
                            "lower 'sensitivity' finds more (and more false) circles. shape='line': find straight "
                            "segments (chart axes, grid lines, bar edges), optionally only horizontal or vertical. "
                            "Radii, distances and lengths are 0-1000 of the image's shorter side; 0 = automatic. "
                            "Returns the shapes (0-1000 coordinates) and an image with them drawn.")
    output_frames = {"circles[]": "circle", "lines[].p1": "pt", "lines[].p2": "pt", "lines[].length": "len"}
    params_schema = {
        "type": "object",
        "properties": {
            "shape": enum("what to detect", ["circle", "line"], "circle"),
            "min_radius": num("circle: smallest radius in px (0 = auto)", 0, 5000, 0, integer=True, frame="len"),
            "max_radius": num("circle: largest radius in px (0 = auto)", 0, 5000, 0, integer=True, frame="len"),
            "min_dist": num("circle: min distance between centers in px (0 = auto)", 0, 5000, 0, integer=True,
                            frame="len"),
            "sensitivity": num("circle: accumulator threshold (lower = more circles)", 5, 200, 30),
            "min_length": num("line: shortest segment in px (0 = auto, 1/10 of the shorter side)", 0, 10000, 0,
                              integer=True, frame="len"),
            "max_gap": num("line: max gap in px to join collinear pieces", 0, 500, 5, integer=True, frame="len"),
            "orientation": enum("line: keep only this direction (5 degree tolerance)",
                                ["any", "horizontal", "vertical"], "any"),
            "annotate": boolean("return an image with the shapes drawn (shown to you; the working image stays the input image)", True),
        },
        "required": ["shape"],
    }

    def run(self, image: np.ndarray, shape: str = "circle", min_radius: int = 0, max_radius: int = 0,
            min_dist: int = 0, sensitivity: float = 30, min_length: int = 0, max_gap: int = 5,
            orientation: str = "any", annotate: bool = True) -> Observation:
        gray = as_gray(image)
        out = as_bgr(image).copy() if annotate else None
        t = line_thickness(gray)
        side = min(gray.shape[:2])
        if shape == "circle":
            blurred = cv2.medianBlur(gray, odd(max(3, side // 200)))
            md = min_dist or max(4, (min_radius * 2) if min_radius else side // 20)
            circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=md, param1=100,
                                       param2=sensitivity, minRadius=int(min_radius), maxRadius=int(max_radius))
            found = [] if circles is None else [[int(round(x)), int(round(y)), int(round(r))]
                                                for x, y, r in circles.reshape(-1, circles.shape[-1])[:, :3]]
            found.sort(key=lambda c: (c[1], c[0]))
            if out is not None:
                for i, (x, y, r) in enumerate(found, 1):
                    cv2.circle(out, (x, y), r, COLORS["green"], t)
                    if len(found) <= MAX_LISTED:
                        put_label(out, str(i), (x - r // 2, y), COLORS["red"])
            radii = [c[2] for c in found]
            rtxt = f", radius {flen(min(radii))}-{flen(max(radii))}{len_unit()}" if radii else ""
            return Observation(text=f"{len(found)} circles{rtxt} (min_dist={flen(md)}{len_unit()}, "
                                    f"sensitivity={sensitivity:g}).",
                               image=out, data={"count": len(found), "circles": found[:MAX_LISTED],
                                                "_display_only": out is not None})
        # line
        # Zaten bir kenar haritası mı (seyrek beyaz çizgiler)? Beyaz arka planlı siyah-beyaz bir çizim de
        # 0/255'tir ama kenar haritası değildir: Hough'a doğrudan verilirse yüzlerce sahte çizgi bulur.
        edge_map = is_binary(gray) and float((gray > 0).mean()) < 0.3
        edges = gray if edge_map else cv2.Canny(gray, 50, 150)
        ml = min_length or max(10, side // 10)
        segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(10, ml // 2), minLineLength=ml,
                               maxLineGap=max_gap)
        found = []
        # OpenCV 4: (N, 1, 4), OpenCV 5: (N, 4) -> ikisi de (N, 4)
        for x1, y1, x2, y2 in ([] if segs is None else segs.reshape(-1, 4)):
            ang = math.degrees(math.atan2(-(int(y2) - int(y1)), int(x2) - int(x1))) % 180
            if orientation == "horizontal" and min(ang, 180 - ang) > 5:
                continue
            if orientation == "vertical" and abs(ang - 90) > 5:
                continue
            found.append({"p1": [int(x1), int(y1)], "p2": [int(x2), int(y2)], "angle": round(ang, 1),
                          "length": round(math.hypot(int(x2) - int(x1), int(y2) - int(y1)), 1)})
        found.sort(key=lambda d: -d["length"])
        if out is not None:
            for d in found[:MAX_LISTED]:
                cv2.line(out, tuple(d["p1"]), tuple(d["p2"]), COLORS["red"], t)
        desc = "" if orientation == "any" else f" {orientation}"
        longest = f", longest {flen(found[0]['length'])}{len_unit()}" if found else ""
        return Observation(text=f"{len(found)}{desc} line segments (min_length={flen(ml)}{len_unit()}{longest}).",
                           image=out,
                           data={"count": len(found), "lines": found[:100], "_display_only": out is not None})
