"""Ölçüm gürültüsü: AYNI ayarla tekrarlanan koşuların (ör. baseline x k) soru bazında cevap değişim oranı.

  python -m eval.noise runs/v4_dev_baseline runs/v4_dev_baseline_r2 runs/v4_dev_baseline_r3
  python -m eval.noise --glob "v4_dev_baseline*"

Neden: v3'te aynı prompt/seed ile iki baseline koşusu 71 sorunun 14'ünde farklı cevap verdi (Ollama'nın paralel
istek işlemesi sayısal olarak deterministik değil). İki kol arasındaki birkaç soruluk fark bu gürültüden
büyük değilse anlamlı sayılmamalı. Tekrarlar LLM disk önbelleğini kullanmamalı (baseline.run_baseline
--no-cache; kaggle/run_dev_parallel.sh REPEAT=k bunu yapar), yoksa tekrar = kopya olur.

Rapor (kategori başına + tümü; yalnızca tüm koşularda bulunan ortak item'lar):
  - değişen item oranı: en az iki koşunun farklı (normalize) cevap verdiği item'lar
  - çift bazında değişim oranı: koşu çiftleri üzerinden ortalama "farklı cevap" oranı
  - doğruluk: koşu başına, en düşük-en yüksek aralık; "doğruluğu değişen" item sayısı
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

from common.config import resolve_path
from eval.metrics import CATEGORY_ORDER, format_table, pct
from eval.normalize import normalize_answer
from eval.runs import load_run, run_dir


def _key(r: dict) -> str:
    """Karşılaştırma için cevap: şıklı soruda harf, değilse normalize metin."""
    opts = r["item"].meta.get("options") if r.get("item") is not None else None
    a = str(r["final_answer"] or "").strip()
    if opts and len(a) == 1 and a.upper() in opts:
        return a.upper()
    return normalize_answer(a)


def answer_change(runs: list[list[dict]]) -> list[dict]:
    """runs: her biri load_run çıktısı. -> kategori başına satırlar."""
    by = [{r["item_id"]: r for r in rs} for rs in runs]
    common = sorted(set.intersection(*(set(b) for b in by))) if by else []
    cats = [c for c in CATEGORY_ORDER if any(by[0][i]["category"] == c for i in common)]
    rows = []
    for cat in cats + ["all"]:
        ids = [i for i in common if cat == "all" or by[0][i]["category"] == cat]
        if not ids:
            continue
        answers = {i: [_key(b[i]) for b in by] for i in ids}
        correct = {i: [bool(b[i]["correct"]) for b in by] for i in ids}
        changed = sum(1 for i in ids if len(set(answers[i])) > 1)
        corr_changed = sum(1 for i in ids if len(set(correct[i])) > 1)
        pairs = list(itertools.combinations(range(len(by)), 2))
        pair_rate = (sum(sum(answers[i][a] != answers[i][b] for i in ids) / len(ids) for a, b in pairs) / len(pairs)
                     if pairs else float("nan"))
        accs = [sum(correct[i][k] for i in ids) / len(ids) for k in range(len(by))]
        rows.append({"category": cat, "n": len(ids), "runs": len(by), "changed": changed,
                     "changed_share": changed / len(ids), "pair_change": pair_rate,
                     "correct_changed": corr_changed, "acc_min": min(accs), "acc_max": max(accs),
                     "accs": " / ".join(pct(a) for a in accs)})
    return rows


NOISE_COLS = [("category", "kategori"), ("n", "n"), ("runs", "koşu"), ("changed", "cevabı değişen item"),
              ("changed_share", "oran"), ("pair_change", "çift başına değişim"),
              ("correct_changed", "doğruluğu değişen item"), ("accs", "koşu doğrulukları")]


def format_noise(rows: list[dict]) -> str:
    fixed = [{**r, "changed_share": pct(r["changed_share"]), "pair_change": pct(r["pair_change"])} for r in rows]
    return format_table(fixed, NOISE_COLS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="aynı ayarla tekrarlanmış koşu klasörleri (en az 2)")
    ap.add_argument("--glob", default=None, help="runs/ altında desen, ör. 'v4_dev_baseline*'")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    dirs = [run_dir(p) for p in args.runs]
    if args.glob:
        dirs += [p for p in sorted(resolve_path("runs").glob(args.glob)) if p.is_dir()]
    dirs = list(dict.fromkeys(Path(d) for d in dirs))
    if len(dirs) < 2:
        print("En az iki koşu gerekli (aynı ayarla tekrarlanmış).")
        return 1
    rows = answer_change([load_run(d) for d in dirs])
    print(f"## Ölçüm gürültüsü: {', '.join(d.name for d in dirs)}\n")
    print(format_noise(rows))
    allr = next((r for r in rows if r["category"] == "all"), None)
    if allr:
        print(f"\nAynı ayarla {allr['runs']} koşu, {allr['n']} soru: {allr['changed']} soruda cevap değişti, "
              f"{allr['correct_changed']} soruda doğruluk değişti; doğruluk {pct(allr['acc_min'])} - "
              f"{pct(allr['acc_max'])}. Kollar arasındaki bundan küçük farklar gürültü olabilir.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
