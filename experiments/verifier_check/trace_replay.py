"""Kayıtlı ajan koşularındaki GERÇEK adayları (taslak + cevaplar) güncel verifier'lardan yeniden geçir.

gold_check betikleri sabit adaylar ve boş trace kullanır. Bu betik bir dev koşusunun trace'lerindeki her
verifier çağrısını (aday + o ana kadarki adımlar) yeniden üretir ve eski karar ile yeni kararı, adayın
doğruluğuyla (eval.normalize.answers_match) birlikte döker: kapsam ve isabet aynı adaylarda karşılaştırılır.
Ajan/planner çağrılmaz; yalnızca verifier'ların kendi LLM çağrıları yapılır (bölge, hesap).

    python -m experiments.verifier_check.trace_replay runs/h6_dev_agent_disp runs/h6_dev_agent_disp_r2 \
        --config configs/claude_small.yaml [--category ocr] [--tag after]

Yalnızca dev bölmesindeki item'lar işlenir (test koşusu verilirse item'lar atlanır).
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

from common.images import load_image
from common.llm import track_usage
from common.splits import load_split
from common.types import Item, Step
from eval.normalize import answers_match
from experiments.verifier_check import _setup

HERE = Path(__file__).parent


def outcome(v) -> str:
    """v: VerifyResult ya da trace'teki sözlük."""
    ok = v["ok"] if isinstance(v, dict) else v.ok
    ev = (v.get("evidence") if isinstance(v, dict) else v.evidence) or {}
    if ok:
        return "accept"
    return "unverifiable" if ev.get("unverifiable") else "reject"


def to_step(d: dict) -> Step:
    return Step(idx=d.get("idx", 0), thought="", tool=d.get("tool", ""), params=d.get("params") or {},
                observation_text=d.get("observation_text", ""), data=d.get("data") or {},
                image_path=d.get("image_path"), error=d.get("error"))


def grade(kind: str, correct: bool) -> str:
    if kind == "unverifiable":
        return "unverifiable"
    return ("right_" if (kind == "accept") == correct else "WRONG_") + kind


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    _setup.add_args(ap)
    ap.add_argument("--category", default=None)
    ap.add_argument("--tag", default="replay")
    args = ap.parse_args(argv)
    if args.split != "dev":
        raise SystemExit("trace_replay yalnızca dev bölmesinde çalışır")
    with _setup.session(args):
        return _main(args)


def _main(args):
    from verifiers.registry import get_verifier
    dev = set(load_split("dev"))
    rows, seen = [], {}
    with track_usage() as usage:
        for run in args.runs:
            for path in sorted(glob.glob(str(Path(run) / "*.json"))):
                d = json.loads(Path(path).read_text(encoding="utf-8"))
                if not isinstance(d, dict) or "item" not in d or d["item"]["id"] not in dev:
                    continue
                full = Item(**d["item"])
                if args.category and full.category != args.category:
                    continue
                verifier = get_verifier(full.category)
                if verifier is None:
                    continue
                # loop ile aynı gizleme: gold cevap ve referans araç zinciri verifier'a gitmez
                hidden = Item(id=full.id, image_path=full.image_path, question=full.question, answer="",
                              category=full.category,
                              meta={k: v for k, v in (full.meta or {}).items() if k != "gt_toolchain"})
                image = load_image(full.image_path)
                steps = d["result"]["steps"]
                for i, s in enumerate(steps):
                    old = s.get("verifier")
                    if not old or str(old.get("reason", "")).startswith("VERIFIER"):
                        continue
                    cand = (s.get("params") or {}).get("answer")
                    if cand is None:
                        continue
                    trace = [to_step(x) for x in steps[: i + 1]]
                    key = (full.id, str(cand), json.dumps([(t.tool, t.params, t.data) for t in trace],
                                                          sort_keys=True, default=str))
                    if key not in seen:  # aynı aday + aynı trace: aynı sonuç
                        seen[key] = verifier.verify(hidden, image, str(cand), trace)
                    new = seen[key]
                    correct = bool(answers_match(full, str(cand)))
                    row = {"run": Path(run).name, "id": full.id, "category": full.category, "candidate": cand,
                           "gold": full.answer, "correct": correct, "old": outcome(old), "new": outcome(new),
                           "old_reason": str(old.get("reason", ""))[:200], "new_reason": new.reason[:240],
                           "new_suggested": new.suggested_answer,
                           "new_source": (new.evidence or {}).get("source") or (new.evidence or {}).get("view")}
                    rows.append(row)
                    if row["old"] != row["new"] or row["new"] != "unverifiable":
                        print(f"{row['run']} {full.id} cand={cand!r} gold={full.answer!r} "
                              f"{grade(row['old'], correct)} -> {grade(row['new'], correct)} | {new.reason[:150]}",
                              flush=True)
    out = HERE / f"trace_replay_{args.tag}.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    for which in ("old", "new"):
        print(f"\n{which.upper()} decisions (per category: n, decided share, then graded counts)")
        for cat in sorted({r["category"] for r in rows}):
            rs = [r for r in rows if r["category"] == cat]
            c = Counter(grade(r[which], r["correct"]) for r in rs)
            decided = len(rs) - c["unverifiable"]
            print(f"  {cat:9s} n={len(rs):3d} decided={decided:3d} ({decided / max(1, len(rs)):.0%}) " +
                  " ".join(f"{k}={c[k]}" for k in ("right_accept", "WRONG_accept", "right_reject", "WRONG_reject",
                                                   "unverifiable")))
    print(f"LLM calls {usage.n_calls}, cost ${usage.cost_usd:.4f} -> {out.name}")


if __name__ == "__main__":
    main()
