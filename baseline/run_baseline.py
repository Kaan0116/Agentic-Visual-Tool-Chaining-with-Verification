"""Tek seferlik VLM baseline'ını veri seti üzerinde çalıştır.

Çıktı ajanla aynı biçimde (eval/ ikisini aynı kodla okur):
  runs/<run_id>/<item_id>.json   item (gold dahil) + Result (tek "answer" adımı, stopped_by="single_shot")
  runs/<run_id>/summary.jsonl    item başına tek satır
  runs/<run_id>/results.csv      item_id, kategori, cevap, gold, doğru mu, çağrı, maliyet
  runs/<run_id>/config.json      koşunun config anlık görüntüsü

Örnekler:
  python -m baseline.run_baseline --split dev                       # run_id = baseline_dev
  python -m baseline.run_baseline --split dev --limit 3 --provider mock
  python -m baseline.run_baseline --split test --run-id baseline_test_final
Yarıda kalan koşu aynı --run-id ile tekrar başlatılırsa biten item'lar atlanır (--no-resume ile hepsi).
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent.trace import TraceWriter, safe_name
from baseline.baseline import answer_full, baseline_settings
from common.config import load_config
from common.dataset import PROJECT_CATEGORIES
from common.images import load_image
from common.llm import LLM, LLMError, track_usage
from common.splits import select_items
from common.types import Item, Result, Step
from eval.normalize import answers_match

log = logging.getLogger(__name__)


def run_one(item: Item, llm: LLM, cfg: dict) -> Result:
    t0 = time.perf_counter()
    with track_usage() as usage:
        try:
            ans, thought, r = answer_full(item, image=load_image(item.image_path), llm=llm, config=cfg)
            steps = [Step(0, thought, "answer", {"answer": ans}, "")]
            stopped, err = "single_shot", None
        except LLMError as e:
            ans, steps, stopped, err = "", [Step(0, "", "error", {}, f"HATA: {e}", error="llm_error")], "error", str(e)
    meta = {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
            "elapsed_s": round(time.perf_counter() - t0, 3), "model": llm.model, "provider": llm.provider,
            "mode": "baseline", "reasoning": baseline_settings(cfg)["reasoning"]}
    if err:
        meta["error"] = err
    return Result(item_id=item.id, final_answer=ans, steps=steps, n_calls=usage.n_calls, cost_usd=usage.cost_usd,
                  stopped_by=stopped, meta=meta)


def write_results_csv(run_dir: Path, rows: list[dict]) -> Path:
    path = run_dir / "results.csv"
    cols = ["item_id", "category", "final_answer", "gold", "correct", "stopped_by", "n_calls", "cost_usd"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["item_id"]):
            w.writerow({k: r.get(k) for k in cols})
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--categories", nargs="+", default=list(PROJECT_CATEGORIES))
    ap.add_argument("--ids", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="kategori başına en fazla N item")
    ap.add_argument("--run-id", default=None, help="varsayılan: baseline_<split>")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-reasoning", action="store_true", help="config baseline.reasoning=false gibi")
    ap.add_argument("--workers", type=int, default=1, help="paralel API çağrısı (rate-limit'e dikkat)")
    ap.add_argument("--no-resume", action="store_true", help="biten item'ları da yeniden çalıştır")
    ap.add_argument("--cache-salt", default=None,
                    help="tekrar koşusu: LLM önbelleğini bu etiketle ayır (llm.cache_salt); aynı etiketle devam eder")
    ap.add_argument("--no-cache", action="store_true",
                    help="LLM disk önbelleğini kullanma (gürültü ölçümü için tekrar koşuları: eval.noise)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.provider == "mock" and not args.model:
        args.model = "mock"
    over: dict = {"llm": {k: v for k, v in {"provider": args.provider, "model": args.model}.items() if v}}
    if args.no_reasoning:
        over["baseline"] = {"reasoning": False}
    if args.no_cache:
        over["llm"]["cache_dir"] = None
    if args.cache_salt:
        over["llm"]["cache_salt"] = args.cache_salt
    cfg = load_config(args.config, over)
    items = select_items(args.split, args.categories, args.ids, args.limit)
    if not items:
        print("Hiç item bulunamadı.")
        return 1

    run_id = args.run_id or f"baseline_{args.split}"
    writer = TraceWriter(run_id, (cfg.get("agent") or {}).get("runs_dir", "runs"))
    writer.write_config({**cfg, "_run": {"mode": "baseline", "split": args.split, "n_items": len(items)}})
    from agent.run import _done
    todo = [it for it in items if args.no_resume or not _done(writer.dir / f"{safe_name(it.id)}.json")]
    llm = LLM(cfg)
    print(f"run_id={run_id} | {len(items)} item ({len(items) - len(todo)} zaten var) | "
          f"model={llm.provider}/{llm.model} | reasoning={baseline_settings(cfg)['reasoning']}")

    def job(it: Item):
        res = run_one(it, llm, cfg)
        writer.write(it, res)
        ok = answers_match(it, res.final_answer)
        print(("✓ " if ok else "✗ ") + f"{it.id}: {res.final_answer!r} | gold={it.answer!r} | "
              f"{res.stopped_by} | ${res.cost_usd:.4f}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(job, todo))

    # results.csv: klasördeki tüm item'lardan (önceki koşular dahil)
    from eval.runs import load_run
    recs = [r for r in load_run(writer.dir) if r["item_id"] in {it.id for it in items}]
    write_results_csv(writer.dir, recs)
    n_ok = sum(r["correct"] for r in recs)
    cost = sum(r["cost_usd"] for r in recs)
    print(f"\ndoğruluk={n_ok}/{len(recs)} ({n_ok / max(1, len(recs)):.1%}) | toplam maliyet=${cost:.4f}")
    print(f"çıktı: {writer.dir}   (tablo: python -m eval.run_eval {writer.dir})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
