"""Ajanın kullandığı araç zincirini VTC-Bench'in referans zinciriyle (data/VTC-Bench_GTToolChain.tsv,
model_tools_gt sütunu) karşılaştırır.

  python -m eval.toolchain_analysis runs/v1_dev_full_n6
  python -m eval.toolchain_analysis runs/v1_dev_full_n6 --csv     # item bazında <koşu>/toolchain.csv

İki taraf da ortak bir "araç ailesi" sözlüğüne çevrilir (VTC-Bench araç adları ile bizim araç + parametreler
birebir aynı değil; ör. bizim `enhance(method=equalize)` = VTC-Bench "Histogram Eq"). Karşılaştırma küme
düzeyindedir (sıra yok): recall = referans ailelerden ajanın kullandıkları, precision = ajanın ailelerinden
referansta olanlar, Jaccard. Yalnızca hatasız araç adımları sayılır. `ocr` aracının VTC-Bench'te karşılığı
yoktur: ayrı sütunda sayılır, precision'a girmez.

Rapor için soru: "referans zincire yakın araç seçen ajan daha mı sık doğru?" -> Jaccard'a göre gruplu doğruluk.

v4: koşu kategoriye göre araç setiyle yapıldıysa (meta.tools_allowed, config agent.tools_by_category), izinli
araçlarla ulaşılamayan referans aileler "eksik" sayılmaz: recall/Jaccard yalnızca ulaşılabilir aileler üzerinden
hesaplanır, ulaşılamayanlar "izin dışı" sütununda ayrı raporlanır.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from typing import Optional

from eval.metrics import CATEGORY_ORDER, pct
from eval.runs import NON_TOOL, load_run, run_dir

# VTC-Bench araç adı (küçük harf) -> aile
GT_FAMILY = {
    "crop": "crop", "zoom in": "resize", "resize": "resize",
    "rotate": "rotate", "flip": "flip",
    "convert color": "color_convert", "color filter": "color_filter",
    "binarize": "threshold", "morphology": "morphology", "watershed": "watershed",
    "adjust brightness": "contrast", "histogram eq": "contrast",
    "blur": "smooth", "denoise": "smooth", "sharpen": "sharpen",
    "edge detect": "edges", "circle detect": "circle_detect", "line detect": "line_detect",
    "draw contours": "contours", "measure area": "contours", "approximate polygon": "contours",
    "draw line": "draw", "draw circle": "draw", "template match": "template_match",
}


def agent_families(tool: str, params: dict) -> list[str]:
    """Bizim bir araç adımımızın karşılık geldiği aile(ler)."""
    p = params or {}
    if tool == "crop":
        return ["crop"]
    if tool == "resize":
        return ["resize"]
    if tool == "rotate":
        out = []
        if str(p.get("flip", "none")) != "none":
            out.append("flip")
        try:
            if float(p.get("angle", 0) or 0) % 360 != 0:
                out.append("rotate")
        except (TypeError, ValueError):
            out.append("rotate")
        return out or ["rotate"]
    if tool == "convert_color":
        return ["color_convert"]
    if tool == "color_mask":
        return ["color_filter"]
    if tool == "threshold":
        return ["threshold"]
    if tool == "morphology":
        return ["morphology"]
    if tool == "enhance":
        return ["contrast"]
    if tool == "filter":
        return ["sharpen"] if p.get("method") == "sharpen" else ["smooth"]
    if tool == "edge_detect":
        return ["edges"]
    if tool == "detect_shapes":
        return ["line_detect"] if p.get("shape") == "line" else ["circle_detect"]
    if tool in ("find_contours",):
        return ["contours"]
    if tool == "count_components":
        return ["contours", "watershed"] if p.get("split_touching") else ["contours"]
    if tool == "draw":
        return ["draw"]
    if tool == "ocr":
        return ["ocr"]
    return [tool]


# Bir aracın parametreye göre karşılık gelebileceği TÜM aileler (izinli araç setinin kapsamı için)
TOOL_FAMILIES = {
    "crop": {"crop"}, "resize": {"resize"}, "rotate": {"rotate", "flip"}, "convert_color": {"color_convert"},
    "color_mask": {"color_filter"}, "threshold": {"threshold"}, "morphology": {"morphology"},
    "enhance": {"contrast"}, "filter": {"smooth", "sharpen"}, "edge_detect": {"edges"},
    "detect_shapes": {"line_detect", "circle_detect"}, "find_contours": {"contours"},
    "count_components": {"contours", "watershed"}, "draw": {"draw"}, "ocr": {"ocr"},
}


def reachable_families(allowed) -> Optional[set[str]]:
    """İzinli araçlarla ulaşılabilen aileler; allowed None ise None (= sınır yok)."""
    if allowed is None:
        return None
    out: set[str] = set()
    for t in allowed:
        out |= TOOL_FAMILIES.get(t, {t})
    return out


def gt_families(names: list[str]) -> set[str]:
    out = set()
    for n in names or []:
        key = n.strip().lower()
        out.add(GT_FAMILY.get(key, key.replace(" ", "_")))
    return out


def item_row(rec: dict) -> Optional[dict]:
    gt_names = rec["item"].meta.get("gt_toolchain")
    if not gt_names:
        return None
    gt_all = gt_families(gt_names)
    reach = reachable_families((rec.get("meta") or {}).get("tools_allowed"))
    gt = gt_all if reach is None else gt_all & reach
    unavailable = set() if reach is None else gt_all - reach
    used, n_ocr = set(), 0
    for s in rec["steps"]:
        if s.get("tool") in NON_TOOL or s.get("error"):
            continue
        for f in agent_families(s.get("tool", ""), s.get("params") or {}):
            if f == "ocr":
                n_ocr += 1
            else:
                used.add(f)
    inter = gt & used
    union = gt | used
    return {
        "item_id": rec["item_id"], "category": rec["category"], "correct": rec["correct"],
        "gt": sorted(gt), "used": sorted(used), "n_ocr_calls": n_ocr,
        "recall": len(inter) / len(gt) if gt else float("nan"),
        "precision": len(inter) / len(used) if used else float("nan"),
        "jaccard": len(inter) / len(union) if union else float("nan"),
        "missed": sorted(gt - used), "extra": sorted(used - gt),
        "unavailable": sorted(unavailable), "restricted": reach is not None,
    }


def _mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(rows: list[dict]) -> str:
    out = ["| kategori | n | recall | precision | Jaccard | araçsız | izin dışı aile (ort.) | "
           "doğruluk (Jaccard ≥ 0.3) | doğruluk (Jaccard < 0.3) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for cat in list(CATEGORY_ORDER) + ["all"]:
        rs = [r for r in rows if cat == "all" or r["category"] == cat]
        if not rs:
            continue
        hi = [r["correct"] for r in rs if (r["jaccard"] == r["jaccard"]) and r["jaccard"] >= 0.3]
        lo = [r["correct"] for r in rs if not ((r["jaccard"] == r["jaccard"]) and r["jaccard"] >= 0.3)]
        out.append(f"| {cat} | {len(rs)} | {pct(_mean(r['recall'] for r in rs))} | "
                   f"{pct(_mean(r['precision'] for r in rs))} | {pct(_mean(r['jaccard'] for r in rs))} | "
                   f"{pct(_mean(1.0 if not r['used'] and not r['n_ocr_calls'] else 0.0 for r in rs))} | "
                   f"{_mean(len(r.get('unavailable') or []) for r in rs):.2f} | "
                   f"{pct(_mean(map(float, hi)))} (n={len(hi)}) | {pct(_mean(map(float, lo)))} (n={len(lo)}) |")
    for cat in CATEGORY_ORDER:
        rs = [r for r in rows if r["category"] == cat]
        if not rs:
            continue
        missed = Counter(f for r in rs for f in r["missed"]).most_common(5)
        extra = Counter(f for r in rs for f in r["extra"]).most_common(5)
        out.append(f"\n**{cat}** - en sık eksik aile: {missed or '-'}; referansta olmayan en sık aile: {extra or '-'}")
        unav = Counter(f for r in rs for f in r.get("unavailable") or []).most_common(5)
        if any(r.get("restricted") for r in rs):
            out.append(f"  izinli araç setinde olmayan referans aileler (eksik sayılmadı): {unav or '-'}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--csv", action="store_true", help="item bazında <koşu>/toolchain.csv yaz")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    d = run_dir(args.run)
    rows = [r for r in (item_row(rec) for rec in load_run(d)) if r]
    if not rows:
        print(f"{d}: referans zinciri olan item yok (data/VTC-Bench_GTToolChain.tsv var mı?)")
        return 1
    print(f"## Araç zinciri karşılaştırması: {d.name} ({len(rows)} item)\n")
    print(summarize(rows))
    if args.csv:
        path = d / "toolchain.csv"
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({k: ", ".join(v) if isinstance(v, list) else v for k, v in r.items()})
        print(f"\n-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
