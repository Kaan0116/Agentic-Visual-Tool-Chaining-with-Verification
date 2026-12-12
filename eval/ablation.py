"""Ablation (v4): kollar AYNI OTURUMDA, aynı N ile koşulur ve aynı item'lar üzerinden karşılaştırılır.

Kollar (--arms ile seçilir; varsayılan hepsi):
  baseline             tek seferlik VLM
  agent_free           taslak + araçlar, verifier yok, kapı yok
  agent_verif_free     + verifier geri bildirimi, kapı yok         (verifier'ın geri bildirim etkisi)
  agent_verif_strict   + strict kapı (v3 varsayılanı)              (strict kapının etkisi)
  agent_verif_veto     + veto kapı                                 (veto kapının etkisi)
  agent_verif2_strict  strict + verifiers.second_look              (second look'un etkisi; bağımsız DEĞİL)
v3'teki "noverif / full" farkı verifier'ın değil kapının etkisini ölçüyordu (kapı yalnızca verifier açıkken
çalışır); kollar bu yüzden ayrıldı. Eski adlı koşular (full_n6, noverif_n6) tabloda okunmaya devam eder.

Koşu adları:  <tag>_<split>_baseline,  <tag>_<split>_<kol>_n<N>

1) Koşuları başlat (önce maliyet tahmini basar; gerçek API için --yes gerekir):
     python -m eval.ablation run --split dev --tag v4 --steps 6
     python -m eval.ablation run --split test --tag final --steps 6 --arms baseline agent_free agent_verif_strict
     python -m eval.ablation run --split dev --tag smoke --steps 2 --limit 1 --provider mock
   Yarıda kalırsa aynı komut devam eder (biten item'lar atlanır).
2) Tablo:
     python -m eval.ablation table --split dev --tag v4
     python -m eval.ablation table --runs baseline=runs/b agent_verif_strict_n6=runs/s
   Çıktı: runs/ablation_<tag>_<split>.md ve .csv. Satırlar yalnızca TÜM koşularda bulunan ortak item'lar
   üzerinden hesaplanır (eşleştirilmiş). McNemar p: baseline'a karşı. "Katkılar" bölümü komşu kolları
   karşılaştırır; kapılı kollar için kapının geri aldığı cevapların karşı-olgusal sayımı da basılır.
   --judge: LLM judge'lı puanlama (eval/judge.py); katı (yalnız kural) doğruluk ayrı sütunda kalır.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from common.config import resolve_path
from eval.judge import add_judge_args, judge_from_args
from eval.metrics import (CATEGORY_ORDER, bootstrap_ci, compare, final_from_compact, format_gate, format_table,
                          gate_counterfactual, mcnemar, pct)
from eval.runs import load_run

# kol -> agent.run bayrakları
ARMS: dict[str, list[str]] = {
    "agent_free": ["--no-verifier", "--change-policy", "free"],
    "agent_verif_free": ["--change-policy", "free"],
    "agent_verif_strict": ["--change-policy", "strict"],
    "agent_verif_veto": ["--change-policy", "veto"],
    "agent_verif2_strict": ["--change-policy", "strict", "--second-look"],
}
ALL_ARMS = ["baseline", *ARMS]
# Katkı satırları: (kol, karşılaştırıldığı kol, ne ölçer)
CONTRASTS = [
    ("agent_free", "baseline", "araçlar + taslak (verifier'sız)"),
    ("agent_verif_free", "agent_free", "verifier geri bildirimi"),
    ("agent_verif_strict", "agent_verif_free", "strict kapı"),
    ("agent_verif_veto", "agent_verif_free", "veto kapı"),
    ("agent_verif2_strict", "agent_verif_strict", "second look"),
    ("full", "noverif", "v3: tam sistem - verifier'sız (kapı + verifier birlikte)"),
]


def run_names(tag: str, split: str, steps: list[int], arms: list[str] = None) -> dict[str, str]:
    arms = list(arms or ALL_ARMS)
    names = {"baseline": f"{tag}_{split}_baseline"} if "baseline" in arms else {}
    for n in steps:
        for a in arms:
            if a != "baseline":
                names[f"{a}_n{n}"] = f"{tag}_{split}_{a}_n{n}"
    return names


def cmd_run(args) -> int:
    from agent.run import main as agent_main
    from baseline.run_baseline import main as baseline_main
    from eval.cost_report import main as cost_main

    arms = list(args.arms or ALL_ARMS)
    unknown = sorted(set(arms) - set(ALL_ARMS))
    if unknown:
        print(f"bilinmeyen kol(lar): {unknown}; geçerli: {ALL_ARMS}")
        return 2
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
    if args.config:
        over += ["--config", args.config]
    agent_over = ["--min-tool-calls", str(args.min_tool_calls)] if args.min_tool_calls is not None else []

    est = ["--dry-run", *common] + (["--model", args.model] if args.model else [])
    print("=" * 70)
    print(f"kollar: {arms} | N: {args.steps}")
    if "baseline" in arms:
        cost_main([*est, "--mode", "baseline"])
    for n in args.steps:
        for a in arms:
            if a == "baseline":
                continue
            print(f"\n[{a}, N={n}]")
            cost_main([*est, "--mode", "agent", "--max-steps", str(n)] + (["--no-verifier"] if "--no-verifier" in ARMS[a] else []))
    print("=" * 70)
    if args.provider != "mock" and not args.yes:
        print("Gerçek API ile çalışacak. Tahmini gördüyseniz --yes ile tekrar çalıştırın.")
        return 2

    names = run_names(args.tag, args.split, args.steps, arms)
    rc = 0
    if "baseline" in arms:
        rc |= baseline_main([*common, *over, "--run-id", names["baseline"]])
    for n in args.steps:
        for a in arms:
            if a == "baseline":
                continue
            rc |= agent_main([*common, *over, *agent_over, *ARMS[a], "--max-steps", str(n),
                              "--run-id", names[f"{a}_n{n}"]])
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

    return {k: found[k] for k in sorted(found, key=_order)}


def _split_label(label: str) -> tuple[str, str]:
    """'agent_verif_strict_n6' -> ('agent_verif_strict', '6'); 'baseline' -> ('baseline', '')."""
    kind, sep, n = label.rpartition("_n")
    return (kind, n) if sep and n.isdigit() else (label, "")


def _order(label: str):
    kind, n = _split_label(label)
    rank = {k: i for i, k in enumerate(ALL_ARMS + ["noverif", "full"])}
    return (0 if kind == "baseline" else 1, int(n) if n else 0, rank.get(kind, 99), label)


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
        row["final_from"] = final_from_compact(rs)
        if base_label and label != base_label:
            m = mcnemar([recs[base_label][i]["correct"] for i in common], corr)
            row["p_vs_baseline"] = m["p_value"]
        else:
            row["p_vs_baseline"] = float("nan")
        rows.append(row)
    contrib = []
    for label in recs:
        kind, n = _split_label(label)
        for arm, ref, what in CONTRASTS:
            if kind != arm:
                continue
            ref_label = ref if ref == "baseline" else f"{ref}_n{n}"
            if ref_label not in recs:
                continue
            a = [recs[ref_label][i] for i in common]
            b = [recs[label][i] for i in common]
            for c in compare(a, b):
                contrib.append({"N": n or "-", "contrast": f"{label} vs {ref_label}", "what": what, **c})
    return rows, contrib, len(common)


def gate_lines(runs: dict[str, Path], ids: set, judge=None) -> list[str]:
    """Kapılı kollar için karşı-olgusal sayım (kapı hangi cevapları geri aldı, kim haklıydı)."""
    out = []
    for label, p in runs.items():
        rs = [r for r in load_run(p, ids=ids) if (r.get("meta") or {}).get("final_from")]
        if not rs or not any((r.get("meta") or {}).get("final_from") == "kept_draft" for r in rs):
            continue
        out.append(f"- {label}: {format_gate(gate_counterfactual(rs))}")
    return out


def common_ids(runs: dict[str, Path]) -> list[str]:
    sets = [{r["item_id"] for r in load_run(p)} for p in runs.values()]
    return sorted(set.intersection(*sets)) if sets else []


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
            ("verified_share", "verified oranı"), ("no_tool_share", "araçsız cevap"),
            ("p_vs_baseline", "McNemar p (baseline'a karşı)"), ("final_from", "final kaynağı (doğruluk)")]
CONTRIB_COLS = [("N", "N"), ("what", "ne ölçer"), ("contrast", "B vs A"), ("category", "kategori"), ("n", "n"),
                ("acc_base", "A"), ("acc_other", "B"), ("diff", "B-A"), ("diff_ci", "fark %95 CI"),
                ("only_other_correct", "yalnız B doğru"), ("only_base_correct", "yalnız A doğru"),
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
        md += ["", "## Katkılar (komşu kollar, aynı N, ortak item'lar)", "", _fmt(contrib, CONTRIB_COLS)]
    gl = gate_lines(runs, set(common_ids(runs)))
    if gl:
        md += ["", "## Kapının geri aldığı cevaplar (karşı-olgusal, aynı koşu içinde, kural ile)", "", *gl]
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
    r.add_argument("--steps", nargs="+", type=int, default=[6])
    r.add_argument("--arms", nargs="+", default=None, help=f"koşulacak kollar (varsayılan hepsi): {ALL_ARMS}")
    r.add_argument("--config", default=None)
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
