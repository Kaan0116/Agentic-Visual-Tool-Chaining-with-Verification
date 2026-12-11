"""Counting verifier'ının gerçek veride ön kontrolü (chart_gold_check ile aynı kurgu).

Her counting item'ı için iki aday: gold şık (ideal: onay; ret = yanlış ret) ve gold'a sayısal olarak EN YAKIN
yanlış şık (ideal: ret; onay = yanlış onay). Varsayılan olarak yalnızca DEV bölmesi kullanılır: eşik
ayarı test kümesine dokunmasın.

    python -m experiments.verifier_check.counting_gold_check --no-llm            # API'siz, sezgisel hedef
    python -m experiments.verifier_check.counting_gold_check --llm-model claude-haiku-5-5
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from common.config import load_config
from common.dataset import load_items
from common.images import load_image
from common.llm import LLM, track_usage
from common.splits import load_split
from experiments.verifier_check.chart_gold_check import nearest_wrong, outcome
from verifiers.counting import CountingVerifier

HERE = Path(__file__).parent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--no-llm", action="store_true", help="hedef tanımı için LLM yerine anahtar kelime sezgisi")
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    cfg = load_config()
    if args.llm_model:
        cfg["llm"]["model"] = args.llm_model
    v = CountingVerifier(llm=None if args.no_llm else LLM(cfg), use_llm_spec=not args.no_llm)
    tag = args.tag or ("nollm" if args.no_llm else f"llm_{(args.llm_model or 'config').replace('/', '_')}")
    out_path = HERE / f"counting_gold_check_{args.split}_{tag}.jsonl"
    ids = None if args.split == "all" else load_split(args.split)
    items = [it for it in load_items(categories=["counting"], ids=ids) if it.meta.get("options")]
    if args.limit:
        items = items[: args.limit]
    rows, t0 = [], time.time()
    with track_usage() as usage:
        for k, it in enumerate(items, 1):
            img = load_image(it.image_path)
            row = {"id": it.id, "options": it.meta.get("options"), "gold_option": it.answer}
            for kind, cand in (("gold", it.answer), ("wrong", nearest_wrong(it))):
                r = v.verify(it, img, cand, [])
                row[kind] = {"candidate": cand, "outcome": outcome(r), "reason": r.reason[:240],
                             "suggested": r.suggested_answer, "cv_median": r.evidence.get("cv_median"),
                             "cv_spread": r.evidence.get("cv_spread")}
            row["spec"] = r.evidence.get("spec")
            rows.append(row)
            print(f"[{k}/{len(items)}] {it.id}: gold={row['gold']['outcome']} wrong={row['wrong']['outcome']} "
                  f"| {row['gold']['reason'][:100]}", flush=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n",
                        encoding="utf-8")
    countable = sum(1 for r in rows if (r.get("spec") or {}).get("cv_countable"))
    print(f"\nsplit={args.split} items={len(rows)} | 'CV ile sayılabilir' denen: {countable}")
    for kind, good in (("gold", "accept"), ("wrong", "reject")):
        c = Counter(r[kind]["outcome"] for r in rows)
        print(f"{kind:6s} accept={c['accept']} reject={c['reject']} unverifiable={c['unverifiable']} (ideal: {good})")
    sugg_ok = sum(1 for r in rows if r["wrong"]["outcome"] == "reject" and r["wrong"]["suggested"] == r["gold_option"])
    sugg_bad = sum(1 for r in rows if r["wrong"]["suggested"] and r["wrong"]["suggested"] != r["gold_option"])
    print(f"wrong rejected with the gold option suggested: {sugg_ok}; with a non-gold suggestion: {sugg_bad}")
    print(f"LLM calls {usage.n_calls}, cost ${usage.cost_usd:.4f}, total {time.time() - t0:.0f}s -> {out_path.name}")


if __name__ == "__main__":
    main()
