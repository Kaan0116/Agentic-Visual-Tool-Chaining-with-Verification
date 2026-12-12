"""Chart verifier'ının gerçek veride ön kontrolü (Hafta 5 ölçümünün erken hali).

Her chart item'ı için iki aday: gold şık (ideal: onay; ret = yanlış ret) ve başka bir şık (ideal: ret;
onay = yanlış onay). "Başka şık" gold'a sayısal olarak EN YAKIN yanlış şıktır: en zor durum.
Hesap çağrısı adayı görmediği için iki doğrulama aynı (önbellekli) LLM çağrısını kullanır.

    python -m experiments.verifier_check.chart_gold_check --llm-model claude-haiku-5-5 --split all
    python -m experiments.verifier_check.chart_gold_check --config configs/kaggle.yaml --split dev [--second-look]
Ortak seçenekler: experiments/verifier_check/_setup.py.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from common.images import load_image
from common.llm import track_usage
from experiments.verifier_check import _setup
from verifiers.base import parse_number
from verifiers.chart import ChartVerifier

HERE = Path(__file__).parent


def nearest_wrong(item) -> str:
    opts = item.meta.get("options") or {}
    others = [k for k in opts if k != item.answer]
    g = parse_number(opts.get(item.answer))
    if g is None or any(parse_number(opts[k]) is None for k in others):
        return others[0]
    return min(others, key=lambda k: abs(parse_number(opts[k]) - g))


def outcome(r) -> str:
    if r.ok:
        return "accept"
    return "unverifiable" if r.evidence.get("unverifiable") else "reject"


def main(argv=None):
    ap = argparse.ArgumentParser()
    _setup.add_args(ap)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    with _setup.session(args) as cfg:
        return _main(args, cfg)


def _main(args, cfg):
    llm = _setup.make_llm(args, cfg)
    v = _setup.wrap(ChartVerifier(llm=llm), args, llm)
    tag = _setup.tag_for(args, args.tag or f"llm_{(args.llm_model or 'config').replace('/', '_')}")
    out_path = HERE / f"chart_gold_check_{tag}.jsonl"
    items = _setup.items_for("chart", args.split)
    if args.limit:
        items = items[: args.limit]
    rows, t0 = [], time.time()
    with track_usage() as usage:
        for k, it in enumerate(items, 1):
            img = load_image(it.image_path)
            row = {"id": it.id, "question": it.question, "options": it.meta.get("options"), "gold_option": it.answer}
            for kind, cand in (("gold", it.answer), ("wrong", nearest_wrong(it))):
                r = v.verify(it, img, cand, [])
                row[kind] = {"candidate": cand, "outcome": outcome(r), "reason": r.reason[:240],
                             "suggested": r.suggested_answer, "computed": r.evidence.get("computed"),
                             "expression": r.evidence.get("expression")}
            row["supported"] = not row["gold"]["reason"].startswith("unverifiable: no supported chart")
            rows.append(row)
            print(f"[{k}/{len(items)}] {it.id}: gold={row['gold']['outcome']} wrong={row['wrong']['outcome']} "
                  f"| {row['gold']['reason'][:90]}", flush=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"\nsupported charts (facts extracted): {sum(r['supported'] for r in rows)}/{len(rows)}")
    for kind, good in (("gold", "accept"), ("wrong", "reject")):
        c = Counter(r[kind]["outcome"] for r in rows)
        print(f"{kind:6s} accept={c['accept']} reject={c['reject']} unverifiable={c['unverifiable']} (ideal: {good})")
    sugg_ok = sum(1 for r in rows if r["wrong"]["outcome"] == "reject" and r["wrong"]["suggested"] == r["gold_option"])
    sugg_bad = sum(1 for r in rows if r["wrong"]["suggested"] and r["wrong"]["suggested"] != r["gold_option"])
    print(f"wrong rejected with the gold option suggested: {sugg_ok}; with a non-gold suggestion: {sugg_bad}")
    print(f"LLM calls {usage.n_calls}, cost ${usage.cost_usd:.4f}, total {time.time() - t0:.0f}s -> {out_path.name}")


if __name__ == "__main__":
    main()
