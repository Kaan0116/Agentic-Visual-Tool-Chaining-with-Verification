"""Ajanı veri seti üzerinde çalıştır.

Örnekler:
  python -m agent.run --limit 5
  python -m agent.run --categories ocr --max-steps 8 --run-id ocr_v1
  python -m agent.run --ids ocr_1 chart_3 --no-verifier
  python -m agent.run --provider mock --limit 3          # API anahtarsız duman testi
"""
from __future__ import annotations

import argparse
import collections
import logging
import sys

from agent.loop import Agent
from agent.trace import new_run_id, result_summary
from common.config import load_config
from common.dataset import PROJECT_CATEGORIES, load_items


def quick_match(pred: str, gold: str) -> bool:
    """Kaba eşleşme (sadece konsol özeti için; asıl metrik eval/ altında)."""
    norm = lambda s: " ".join((s or "").strip().strip(".").lower().split())  # noqa: E731
    return norm(pred) == norm(gold)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--tsv", default="data/VTC-Bench.tsv")
    ap.add_argument("--categories", nargs="+", default=list(PROJECT_CATEGORIES))
    ap.add_argument("--ids", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="kategori başına en fazla N item")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-verifier", action="store_true", help="ablation: verifier kapalı")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--provider", default=None, help="config'teki llm.provider'ı ez (ör. mock)")
    ap.add_argument("--model", default=None, help="config'teki llm.model'i ez")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.provider == "mock" and not args.model:
        args.model = "mock"  # gerçek modelin fiyatı mock'a yazılmasın
    llm_over = {k: v for k, v in {"provider": args.provider, "model": args.model}.items() if v}
    cfg = load_config(args.config, {"llm": llm_over} if llm_over else None)
    items = load_items(args.tsv, args.categories, ids=args.ids)
    if args.limit:
        per = collections.defaultdict(int)
        kept = []
        for it in items:
            if per[it.category] < args.limit:
                per[it.category] += 1
                kept.append(it)
        items = kept
    if not items:
        print("Hiç item bulunamadı.")
        return 1

    run_id = args.run_id or new_run_id("agent_noverif" if args.no_verifier else "agent")
    agent = Agent(config=cfg, run_id=run_id)
    print(f"run_id={run_id} | {len(items)} item | model={agent.llm.provider}/{agent.llm.model} | "
          f"araçlar={sorted(agent.executor.registry)}")

    n_ok, cost, calls, stops = 0, 0.0, 0, collections.Counter()
    for it in items:
        r = agent.run(it, max_steps=args.max_steps, use_verifier=not args.no_verifier)
        ok = quick_match(r.final_answer, it.answer)
        n_ok += ok
        cost += r.cost_usd
        calls += r.n_calls
        stops[r.stopped_by] += 1
        print(("✓ " if ok else "✗ ") + result_summary(r, it.answer))
    print(f"\nkaba doğruluk={n_ok}/{len(items)} ({n_ok / len(items):.1%}) | toplam çağrı={calls} | "
          f"toplam maliyet=${cost:.4f} | durma={dict(stops)}")
    print(f"trace'ler: {agent.writer.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
