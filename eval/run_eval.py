"""Bir koşu klasörünü (ajan veya baseline) okuyup metrik tablosunu basar ve CSV'ye yazar.

  python -m eval.run_eval runs/baseline_dev
  python -m eval.run_eval runs/agent_dev --compare runs/baseline_dev     # + eşleştirilmiş karşılaştırma
  python -m eval.run_eval runs/agent_dev --split dev                     # yalnızca dev item'ları
  python -m eval.run_eval runs/agent_dev --compare runs/baseline_dev --judge   # + LLM judge (VTC-Bench yöntemi)

--judge: kuralın yanlış dediği cevaplar LLM judge'a da sorulur (eval/judge.py). Tabloda judge'lı doğruluk ile
katı (yalnız kural) doğruluk yan yana durur; judge'ın çevirdiği item'lar <koşu>/judge_flips.csv'ye yazılır.

Çıktı: <koşu>/metrics.csv (ve --compare ile <koşu>/compare_<diğer>.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from eval.judge import add_judge_args, judge_from_args
from eval.metrics import (COMPARE_COLS, FINAL_FROM_COLS, JUDGE_COLS, SUMMARY_COLS, compare, final_from_rows,
                          format_gate, format_table, gate_counterfactual, summarize, summarize_subgroups)
from eval.runs import load_run, run_dir


def split_ids(split: Optional[str]) -> Optional[set]:
    if not split or split == "all":
        return None
    from common.splits import load_split
    return set(load_split(split))


def write_csv(path: Path, rows: Sequence[dict]) -> Path:
    if not rows:
        return path
    keys = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in r.items()})
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--compare", default=None, help="karşılaştırılacak koşu (A); verilen koşu B olur")
    ap.add_argument("--split", default=None, choices=["dev", "test", "all"])
    ap.add_argument("--no-write", action="store_true")
    add_judge_args(ap)
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    ids = split_ids(args.split)
    judge = judge_from_args(args)
    d = run_dir(args.run)
    recs = load_run(d, ids, judge)
    if not recs:
        print(f"{d}: değerlendirilecek item yok")
        return 1
    rows = summarize(recs)
    cols = SUMMARY_COLS[:5] + JUDGE_COLS + SUMMARY_COLS[5:] if judge else SUMMARY_COLS
    print(f"## {d.name}  ({len(recs)} item{', judge=' + judge.model if judge else ''})\n")
    print(format_table(rows, cols))
    ff = final_from_rows(recs)
    if ff:
        print("\nFinal cevabın kaynağı (taslak = araçsız ilk bakış; kept_draft = kapı planner'ı geri aldı):\n")
        print(format_table(ff, FINAL_FROM_COLS))
        print("\n" + format_gate(gate_counterfactual(recs)) + " (kural ile, aynı koşu içinde)")
    sub_rows = summarize_subgroups(recs)
    if sub_rows:
        print("\nAlt gruplar (OCR: Çince/Japonca/Korece karakterli sorular ayrı):\n")
        print(format_table(sub_rows, SUMMARY_COLS[:6] + [("no_tool_share", "araçsız cevap")]))
    if judge:
        flips = [r for r in recs if r["correct"] and not r["correct_strict"]]
        failed = [r for r in recs if (r.get("judge") or {}).get("judge_failed")]
        print(f"\nJudge {len(flips)} cevabı yanlıştan doğruya çevirdi (elle kontrol edin); "
              f"{len(failed)} kararda judge çıktısı okunamadı (yanlış sayıldı). Yeni judge çağrısı: "
              f"{judge.n_calls}, ${judge.cost_usd:.4f}")
        for r in flips[:15]:
            print(f"  {r['item_id']}: tahmin={r['final_answer']!r}  gold={r['gold']!r}")
        if not args.no_write:
            write_csv(d / "judge_flips.csv", [{"item_id": r["item_id"], "category": r["category"],
                                               "prediction": r["final_answer"], "gold": r["gold"],
                                               "judge_mode": r["judge"].get("judge_mode"),
                                               "judge_raw": r["judge"].get("judge_raw")} for r in flips])
    if not args.no_write:
        print(f"\n-> {write_csv(d / 'metrics.csv', rows)}")

    if args.compare:
        b = run_dir(args.compare)
        base = load_run(b, ids, judge)
        cmp_rows = compare(base, recs)
        missing = len({r['item_id'] for r in recs} ^ {r['item_id'] for r in base})
        print(f"\n## Karşılaştırma  A={b.name}  B={d.name}  (ortak item'lar; {missing} item yalnız birinde)\n")
        print(format_table(cmp_rows, COMPARE_COLS))
        if not args.no_write:
            print(f"\n-> {write_csv(d / f'compare_{b.name}.csv', cmp_rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
