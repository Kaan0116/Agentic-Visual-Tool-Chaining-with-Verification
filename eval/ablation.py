"""Ablation: (a) baseline, (b) araçlı ajan verifier'sız, (c) tam sistem, (d) farklı max_steps.

Koşu adları:  <tag>_<split>_baseline,  <tag>_<split>_noverif_n<N>,  <tag>_<split>_full_n<N>

1) Koşuları başlat (önce maliyet tahmini basar; gerçek API için --yes gerekir):
     python -m eval.ablation run --split dev --tag v1 --steps 2 4 6 8
     python -m eval.ablation run --split dev --tag smoke --steps 2 4 --limit 2 --provider mock
   Yarıda kalırsa aynı komut devam eder (biten item'lar atlanır). LLM disk önbelleği açıksa (cache_dir)
   verifier'sız koşu, tam sistemin ilk cevaba kadarki planner çağrılarını önbellekten alır.
2) Tablo:
     python -m eval.ablation table --split dev --tag v1
     python -m eval.ablation table --runs baseline=runs/b full_n6=runs/f noverif_n6=runs/nv
   Çıktı: runs/ablation_<tag>_<split>.md ve .csv. Satırlar yalnızca TÜM koşularda bulunan ortak item'lar
   üzerinden hesaplanır (eşleştirilmiş karşılaştırma). McNemar p: baseline'a karşı; "verifier katkısı"
   satırları aynı N'de full ile noverif karşılaştırmasıdır. --judge: LLM judge'lı puanlama (eval/judge.py);
   katı (yalnız kural) doğruluk ayrı sütunda kalır.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from common.config import resolve_path
from eval.judge import add_judge_args, judge_from_args
from eval.metrics import CATEGORY_ORDER, bootstrap_ci, compare, format_table, mcnemar, pct
from eval.runs import load_run


def run_names(tag: str, split: str, steps: list[int]) -> dict[str, str]:
    names = {"baseline": f"{tag}_{split}_baseline"}
    for n in steps:
        names[f"noverif_n{n}"] = f"{tag}_{split}_noverif_n{n}"
        names[f"full_n{n}"] = f"{tag}_{split}_full_n{n}"
    return names


def cmd_run(args) -> int:
    from agent.run import main as agent_main
    from baseline.run_baseline import main as baseline_main
    from eval.cost_report import main as cost_main

    common = ["--split", args.split]
    if args.limit:
        common += ["--limit", str(args.limit)]
    if args.categories:
        common += ["--categories", *args.categories]
    over = []
    if args.provider:
        over += ["--provider", args.provider]
    if args.model:
        over += ["--model", args.model]
    agent_over = ["--min-tool-calls", str(args.min_tool_calls)] if args.min_tool_calls is not None else []

    est = ["--dry-run", *common] + (["--model", args.model] if args.model else [])
    print("=" * 70)
    cost_main([*est, "--mode", "baseline"])
    for n in args.steps:
        print()
        cost_main([*est, "--mode", "agent", "--max-steps", str(n)])
        print()
        cost_main([*est, "--mode", "agent", "--max-steps", str(n), "--no-verifier"])
    print("=" * 70)
    if args.provider != "mock" and not args.yes:
        print("Gerçek API ile çalışacak. Tahmini gördüyseniz --yes ile tekrar çalıştırın.")
        return 2

    names = run_names(args.tag, args.split, args.steps)
    rc = baseline_main([*common, *over, "--run-id", names["baseline"]])
    for n in args.steps:
        rc |= agent_main([*common, *over, *agent_over, "--max-steps", str(n), "--run-id", names[f"full_n{n}"]])
        rc |= agent_main([*common, *over, *agent_over, "--max-steps", str(n), "--no-verifier",
                          "--run-id", names[f"noverif_n{n}"]])
    print(f"\nTablo: python -m eval.ablation table --split {args.split} --tag {args.tag}")
    return rc


def _parse_runs(args) -> dict[str, Path]:
    runs_dir = resolve_path("runs")
    if args.runs:
        out = {}
        for spec in args.runs:
            label, _, path = spec.partition("=")
            out[label] = Path(path)
        return out
    prefix = f"{args.tag}_{args.split}_"
    found = {p.name[len(prefix):]: p for p in sorted(runs_dir.glob(prefix + "*")) if p.is_dir()}

    def order(label):
        kind, _, n = label.partition("_n")
        return (0 if kind == "baseline" else 1, int(n) if n.isdigit() else 0, 0 if kind == "noverif" else 1)
    return {k: found[k] for k in sorted(found, key=order)}


def build_table(runs: dict[str, Path], judge=None) -> tuple[list[dict], list[dict], int]:
    recs = {label: {r["item_id"]: r for r in load_run(p, judge=judge)} for label, p in runs.items()}
    common = set.intersection(*(set(v) for v in recs.values())) if recs else set()
    common = sorted(common)
    base_label = "baseline" if "baseline" in recs else None
    rows = []
    for label, by_id in recs.items():
        rs = [by_id[i] for i in common]
        corr = [r["correct"] for r in rs]
        lo, hi = bootstrap_ci([float(c) for c in corr])
        row = {"config": label, "n": len(rs), "accuracy": sum(corr) / max(1, len(rs)), "ci_low": lo, "ci_high": hi,
               "accuracy_strict": sum(r["correct_strict"] for r in rs) / max(1, len(rs))}
        for cat in CATEGORY_ORDER:
            cr = [r["correct"] for r in rs if r["category"] == cat]
            row[f"acc_{cat}"] = sum(cr) / len(cr) if cr else float("nan")
        row["avg_steps"] = sum(r["n_steps"] for r in rs) / max(1, len(rs))
        row["avg_llm_calls"] = sum(r["n_calls"] for r in rs) / max(1, len(rs))
        row["cost_per_item"] = sum(r["cost_usd"] for r in rs) / max(1, len(rs))
        row["verified_share"] = sum(r["stopped_by"] == "verified" for r in rs) / max(1, len(rs))
        row["no_tool_share"] = sum(r.get("n_tool_ok", r["n_tool_calls"]) == 0 for r in rs) / max(1, len(rs))
        if base_label and label != base_label:
            m = mcnemar([recs[base_label][i]["correct"] for i in common], corr)
            row["p_vs_baseline"] = m["p_value"]
        else:
            row["p_vs_baseline"] = float("nan")
        rows.append(row)
    contrib = []
    for label in recs:
        if label.startswith("full_n") and f"noverif_n{label[6:]}" in recs:
            nv = [recs[f"noverif_n{label[6:]}"][i] for i in common]
            fu = [recs[label][i] for i in common]
            for c in compare(nv, fu):
                contrib.append({"N": label[6:], **c})
    return rows, contrib, len(common)


def chance_line(runs: dict[str, Path]) -> str:
    """Rastgele tahmin doğruluğu (çoktan seçmelide 1/şık), ilk koşunun item'ları üzerinden."""
    recs = load_run(next(iter(runs.values()))) if runs else []
    parts = []
    for cat in CATEGORY_ORDER + ("all",):
        rs = [r for r in recs if cat == "all" or r["category"] == cat]
        if rs:
            parts.append(f"{cat}={pct(sum(r['chance'] for r in rs) / len(rs))}")
    return "Şans tabanı (rastgele şık seçimi): " + ", ".join(parts)


ABL_COLS = [("config", "konfigürasyon"), ("n", "n"), ("accuracy", "doğruluk"), ("ci", "%95 CI"),
            ("accuracy_strict", "katı doğruluk"),
            ("acc_ocr", "OCR"), ("acc_counting", "Counting"), ("acc_chart", "Chart"),
            ("avg_steps", "ort. adım"), ("avg_llm_calls", "ort. LLM çağrısı"), ("cost_per_item", "$/soru"),
            ("verified_share", "verified oranı"), ("no_tool_share", "araçsız cevap"), ("p_vs_baseline", "McNemar p (baseline'a karşı)")]
CONTRIB_COLS = [("N", "N"), ("category", "kategori"), ("n", "n"), ("acc_base", "verifier'sız"),
                ("acc_other", "verifier'lı"), ("diff", "fark"), ("diff_ci", "fark %95 CI"),
                ("only_other_correct", "verifier düzeltti"), ("only_base_correct", "verifier bozdu"),
                ("mcnemar_p", "McNemar p")]


def _fmt(rows, cols):
    fixed = []
    for r in rows:
        r2 = dict(r)
        for k in ("acc_ocr", "acc_counting", "acc_chart", "verified_share"):
            if k in r2:
                r2[k] = pct(r2[k])
        if "p_vs_baseline" in r2:
            v = r2["p_vs_baseline"]
            r2["p_vs_baseline"] = "-" if v != v else f"{v:.3f}"
        fixed.append(r2)
    return format_table(fixed, cols)


def cmd_table(args) -> int:
    runs = _parse_runs(args)
    if not runs:
        print("Koşu bulunamadı. --tag/--split ya da --runs verin.")
        return 1
    judge = judge_from_args(args)
    rows, contrib, n_common = build_table(runs, judge)
    md = [f"# Ablation ({args.tag or 'custom'} / {args.split})", "",
          f"Ortak item sayısı: {n_common}. Puanlama: {'kural + LLM judge (' + judge.model + ')' if judge else 'kural'}. "
          f"Koşular: " + ", ".join(f"{k}={v}" for k, v in runs.items()), "",
          _fmt(rows, ABL_COLS), "", chance_line(runs)]
    if contrib:
        md += ["", "## Verifier katkısı (aynı N'de tam sistem - verifier'sız)", "", _fmt(contrib, CONTRIB_COLS)]
    text = "\n".join(md)
    print(text)
    if not args.no_write:
        out = resolve_path("runs") / f"ablation_{args.tag or 'custom'}_{args.split}"
        out.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
        with open(out.with_suffix(".csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n-> {out.with_suffix('.md')}  {out.with_suffix('.csv')}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    r.add_argument("--tag", required=True)
    r.add_argument("--steps", nargs="+", type=int, default=[2, 4, 6, 8])
    r.add_argument("--categories", nargs="+", default=None)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--provider", default=None)
    r.add_argument("--model", default=None)
    r.add_argument("--min-tool-calls", type=int, default=None, help="ajan koşularına aktarılır (agent.min_tool_calls)")
    r.add_argument("--yes", action="store_true", help="maliyet tahminini gördüm, gerçek API ile çalıştır")
    t = sub.add_parser("table")
    t.add_argument("--split", default="dev")
    t.add_argument("--tag", default=None)
    t.add_argument("--runs", nargs="+", default=None, help="etiket=klasör çiftleri")
    t.add_argument("--no-write", action="store_true")
    add_judge_args(t)
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    return cmd_run(args) if args.cmd == "run" else cmd_table(args)


if __name__ == "__main__":
    sys.exit(main())
