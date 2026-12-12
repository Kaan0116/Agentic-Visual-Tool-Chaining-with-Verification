"""Verifier ölçümü (Hafta 5, B ve C): ajan trace'lerindeki HER verifier kararını, aday cevabın gold'a göre
doğru olup olmadığıyla karşılaştırır.

  python -m eval.verifier_stats runs/v1_dev_full_n6
  python -m eval.verifier_stats runs/v1_dev_full_n6 runs/v1_dev_full_n8 --examples 10

Tanımlar (kategori başına):
  doğru onay   = onay   & aday doğru        yanlış onay = onay & aday yanlış
  doğru ret    = ret    & aday yanlış       yanlış ret  = ret  & aday doğru
  doğrulanamadı (aday doğru / yanlış) ayrı sayılır: ret DEĞİLDİR, loop cevabı kabul eder.
  Oranlar: yanlış onay oranı = yanlış onay / yanlış adaylar; yanlış ret oranı = yanlış ret / doğru adaylar;
  kapsam = (onay + ret) / tüm kararlar. Ret öneri isabeti: önerilen cevap gold mu?
  Taslak (draft) kararları da sayılır ve ayrıca aşamaya göre raporlanır. Karar kaynağı (evidence.source):
  independent (bağımsız kontrol), trace_consistency (ajanın kendi araçları), second_look (aynı VLM; bağımsız değil).
Çıktı: <ilk koşu>/verifier_stats.md ve verifier_errors.csv (rapordaki hata örnekleri için).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict

from pathlib import Path

from eval.judge import add_judge_args, is_correct, judge_from_args
from eval.metrics import CATEGORY_ORDER, pct
from eval.runs import load_run, run_dir


def decision(v: dict) -> str:
    if v.get("ok"):
        return "accept"
    if (v.get("evidence") or {}).get("unverifiable"):
        return "unverifiable"
    if str(v.get("reason", "")).startswith("VERIFIER HATASI"):
        return "error"
    return "reject"


def collect(recs: list[dict], judge=None) -> list[dict]:
    out = []
    for r in recs:
        item = r["item"]
        store = judge.store_path(Path(r["trace_path"]).parent) if judge is not None and r.get("trace_path") else None
        for s in r["steps"]:
            v = s.get("verifier")
            # v3+: taslak (araçsız ilk bakış) da verifier'a gider; o kararlar da sayılır ("stage" sütunu)
            if s.get("tool") not in ("answer", "draft") or not v:
                continue
            cand = str((s.get("params") or {}).get("answer", ""))
            sug = v.get("suggested_answer")
            out.append({"item_id": r["item_id"], "category": r["category"], "stage": s.get("tool"),
                        "candidate": cand, "gold": item.answer,
                        "candidate_correct": is_correct(item, cand, judge, store), "decision": decision(v),
                        "suggested": sug, "suggested_correct": bool(sug) and is_correct(item, sug, judge, store),
                        # kararın kaynağı: bağımsız kontrol mü, ajanın kendi araç çıktılarıyla tutarlılık mı
                        "source": (v.get("evidence") or {}).get("source") or "independent",
                        "reason": str(v.get("reason", ""))[:300], "trace": r.get("trace_path", "")})
    return out


def table(decs: list[dict]) -> list[dict]:
    rows = []
    cats = [c for c in CATEGORY_ORDER if any(d["category"] == c for d in decs)]
    for cat in cats + ["all"]:
        ds = [d for d in decs if cat == "all" or d["category"] == cat]
        if not ds:
            continue
        c = defaultdict(int)
        for d in ds:
            c[(d["decision"], d["candidate_correct"])] += 1
        n_ok = sum(1 for d in ds if d["candidate_correct"])
        n_bad = len(ds) - n_ok
        rej = [d for d in ds if d["decision"] == "reject" and d["suggested"]]
        rows.append({
            "category": cat, "decisions": len(ds), "correct_candidates": n_ok, "wrong_candidates": n_bad,
            "true_accept": c[("accept", True)], "false_accept": c[("accept", False)],
            "true_reject": c[("reject", False)], "false_reject": c[("reject", True)],
            "unverifiable_correct": c[("unverifiable", True)], "unverifiable_wrong": c[("unverifiable", False)],
            "errors": c[("error", True)] + c[("error", False)],
            "false_accept_rate": c[("accept", False)] / n_bad if n_bad else float("nan"),
            "false_reject_rate": c[("reject", True)] / n_ok if n_ok else float("nan"),
            "accept_precision": (c[("accept", True)] / (c[("accept", True)] + c[("accept", False)])
                                 if c[("accept", True)] + c[("accept", False)] else float("nan")),
            "coverage": sum(1 for d in ds if d["decision"] in ("accept", "reject")) / len(ds),
            "suggestion_hits": f"{sum(d['suggested_correct'] for d in rej)}/{len(rej)}",
        })
    return rows


COLS = [("category", "kategori"), ("decisions", "karar"), ("true_accept", "doğru onay"),
        ("false_accept", "yanlış onay"), ("true_reject", "doğru ret"), ("false_reject", "yanlış ret"),
        ("unverifiable_correct", "doğrulanamadı (aday doğru)"), ("unverifiable_wrong", "doğrulanamadı (aday yanlış)"),
        ("false_accept_rate", "yanlış onay oranı"), ("false_reject_rate", "yanlış ret oranı"),
        ("accept_precision", "onay isabeti"), ("coverage", "kapsam"), ("suggestion_hits", "ret önerisi = gold")]


def to_markdown(rows: list[dict]) -> str:
    head = "| " + " | ".join(h for _, h in COLS) + " |"
    sep = "|" + "|".join("---" for _ in COLS) + "|"
    body = []
    for r in rows:
        cells = []
        for k, _ in COLS:
            v = r[k]
            cells.append(pct(v) if k.endswith("rate") or k in ("accept_precision", "coverage") else str(v))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *body])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--examples", type=int, default=8, help="basılacak verifier hatası örneği")
    ap.add_argument("--no-write", action="store_true")
    add_judge_args(ap)
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    judge = judge_from_args(args)
    decs = []
    for r in args.runs:
        decs += collect(load_run(r), judge)
    if not decs:
        print("Hiç verifier kararı yok (verifier'sız koşu mu?).")
        return 1
    rows = table(decs)
    md = f"# Verifier ölçümü: {', '.join(args.runs)}\n\n" + to_markdown(rows)
    by_source = {}
    for d in decs:
        if d["decision"] in ("accept", "reject"):
            by_source.setdefault(d["source"], []).append(d)
    stages = {d["stage"] for d in decs}
    if len(stages) > 1:
        md += "\n\n## Aşamaya göre (draft = araçsız taslak, answer = planner cevabı)\n\n"
        for st in sorted(stages):
            md += f"### {st}\n\n" + to_markdown(table([d for d in decs if d["stage"] == st])) + "\n\n"
    if len(by_source) > 1 or set(by_source) & {"trace_consistency", "second_look"}:
        md += "\n\n## Karar kaynağına göre (yalnız onay/ret)\n\n"
        for src, ds in sorted(by_source.items()):
            md += f"### {src}\n\n" + to_markdown(table(ds)) + "\n\n"
    errors = [d for d in decs if (d["decision"] == "accept" and not d["candidate_correct"])
              or (d["decision"] == "reject" and d["candidate_correct"])]
    if errors:
        md += "\n\n## Verifier hataları (örnekler)\n"
        for d in errors[: args.examples]:
            kind = "YANLIŞ ONAY" if d["decision"] == "accept" else "YANLIŞ RET"
            md += f"\n- **{d['item_id']}** {kind}: aday={d['candidate']!r} gold={d['gold']!r} — {d['reason'][:200]}"
    print(md)
    if not args.no_write:
        d0 = run_dir(args.runs[0])
        (d0 / "verifier_stats.md").write_text(md + "\n", encoding="utf-8")
        with open(d0 / "verifier_errors.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(decs[0].keys()))
            w.writeheader()
            w.writerows(errors)
        print(f"\n-> {d0 / 'verifier_stats.md'}  {d0 / 'verifier_errors.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
