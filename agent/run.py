"""Ajanı veri seti üzerinde çalıştır.

Örnekler:
  python -m agent.run --limit 5
  python -m agent.run --categories ocr --max-steps 8 --run-id ocr_v1
  python -m agent.run --ids ocr_1 chart_3 --no-verifier
  python -m agent.run --provider mock --limit 3          # API anahtarsız duman testi
  python -m agent.run --split dev --run-id agent_dev     # dev bölmesi; yarıda kalırsa aynı komut devam eder
  python -m agent.run --split dev --change-policy veto   # v4 ablation kolları (bkz. eval/ablation.py)
  python -m agent.run --split dev --no-draft --change-policy free --no-verifier
"""
from __future__ import annotations

import argparse
import collections
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from agent.loop import Agent
from agent.trace import new_run_id, result_summary, safe_name
from common.config import load_config, runtime_overrides
from common.dataset import PROJECT_CATEGORIES
from common.splits import select_items
from eval.normalize import answers_match


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--tsv", default="data/VTC-Bench.tsv")
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"],
                    help="data/splits bölmesi (varsayılan: tüm sorular)")
    ap.add_argument("--categories", nargs="+", default=list(PROJECT_CATEGORIES))
    ap.add_argument("--ids", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="kategori başına en fazla N item")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-verifier", action="store_true", help="ablation: verifier kapalı")
    ap.add_argument("--min-tool-calls", type=int, default=None,
                    help="cevaptan önce en az k başarılı araç çağrısı (config: agent.min_tool_calls)")
    ap.add_argument("--change-policy", default=None, choices=["free", "strict", "veto"],
                    help="değişiklik kapısı (config: agent.change_policy)")
    ap.add_argument("--no-draft", action="store_true", help="araçsız taslak alma (config: agent.draft_first=false)")
    ap.add_argument("--no-verify-draft-stop", action="store_true",
                    help="onaylı taslakta da araçla kontrol et (config: agent.verify_draft_stop=false)")
    ap.add_argument("--second-look", action="store_true",
                    help="verifier 'doğrulanamadı' derse aynı VLM ile 2 bağımsız okuma (config: verifiers.second_look)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--provider", default=None, help="config'teki llm.provider'ı ez (ör. mock)")
    ap.add_argument("--model", default=None, help="config'teki llm.model'i ez")
    ap.add_argument("--draft-samples", type=int, default=None,
                    help="taslak için bağımsız bakış sayısı (config: agent.draft_samples)")
    ap.add_argument("--effort-routing", action="store_true",
                    help="taslak güvenine göre emek yönlendirme (config: agent.effort_routing: on)")
    ap.add_argument("--escalation-model", default=None,
                    help="yalnız düşük güvenli sorularda planner modeli (config: agent.escalation_model)")
    ap.add_argument("--cache-salt", default=None,
                    help="tekrar koşusu: LLM önbelleğini bu etiketle ayır (llm.cache_salt); aynı etiketle devam eder")
    ap.add_argument("--workers", type=int, default=1,
                    help="paralel item sayısı (API sağlayıcılarında; Ollama'da 1 bırakın)")
    ap.add_argument("--no-resume", action="store_true",
                    help="aynı --run-id klasöründe trace'i olan item'ları da yeniden çalıştır")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.provider == "mock" and not args.model:
        args.model = "mock"  # gerçek modelin fiyatı mock'a yazılmasın
    # verifier'lar da (kendi load_config çağrılarıyla) aynı sağlayıcı/modeli ve ayarları görsün
    with runtime_overrides(cli_overrides(args) or None, args.config):
        return _run(args, load_config())


def cli_overrides(args) -> dict:
    """CLI bayrakları -> config geçersiz kılmaları (llm, agent, verifiers)."""
    over: dict = {}
    llm_over = {k: v for k, v in {"provider": args.provider, "model": args.model,
                                  "cache_salt": getattr(args, "cache_salt", None)}.items() if v}
    if llm_over:
        over["llm"] = llm_over
    agent_over = {}
    if getattr(args, "change_policy", None):
        agent_over["change_policy"] = args.change_policy
    if getattr(args, "no_draft", False):
        agent_over["draft_first"] = False
    if getattr(args, "no_verify_draft_stop", False):
        agent_over["verify_draft_stop"] = False
    if getattr(args, "draft_samples", None):
        agent_over["draft_samples"] = args.draft_samples
    if getattr(args, "effort_routing", False):
        agent_over["effort_routing"] = "on"
    if getattr(args, "escalation_model", None):
        agent_over["escalation_model"] = args.escalation_model
    if agent_over:
        over["agent"] = agent_over
    if getattr(args, "second_look", False):
        over["verifiers"] = {"second_look": True}
    return over


def _done(path) -> bool:
    """Trace var ve LLM hatasıyla bitmemiş (stopped_by != "error") -> tekrar koşma. Hatalılar yeniden denenir."""
    import json
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8"))["result"].get("stopped_by") != "error"
    except Exception:  # noqa: BLE001 - bozuk dosya: yeniden koş
        return False


def _run(args, cfg: dict) -> int:
    items =select_items(args.split, args.categories, args.ids, args.limit, tsv=args.tsv)
    if not items:
        print("Hiç item bulunamadı.")
        return 1

    run_id = args.run_id or new_run_id("agent_noverif" if args.no_verifier else "agent")
    agent = Agent(config=cfg, run_id=run_id)
    n_all = len(items)
    if not args.no_resume:
        items = [it for it in items if not _done(agent.writer.dir / f"{safe_name(it.id)}.json")]
    print(f"run_id={run_id} | {n_all} item ({n_all - len(items)} zaten var, atlandı) | "
          f"model={agent.llm.provider}/{agent.llm.model} | çerçeve={agent.coord_frame} | "
          f"taslak={agent.draft_first} | kapı={agent.change_policy} | "
          f"second_look={bool((cfg.get('verifiers') or {}).get('second_look'))} | "
          f"araç seti={'kategoriye göre' if agent.tools_by_category else 'hepsi'}")
    if not items:
        print(f"Hepsi tamam. Tablo: python -m eval.run_eval {agent.writer.dir}")
        return 0

    n_ok, cost, calls, stops = 0, 0.0, 0, collections.Counter()
    lock = threading.Lock()

    def job(it):
        nonlocal n_ok, cost, calls
        r = agent.run(it, max_steps=args.max_steps, use_verifier=not args.no_verifier,
                      min_tool_calls=args.min_tool_calls)
        ok = answers_match(it, r.final_answer)
        with lock:
            n_ok += ok
            cost += r.cost_usd
            calls += r.n_calls
            stops[r.stopped_by] += 1
            print(("✓ " if ok else "✗ ") + result_summary(r, it.answer), flush=True)

    if args.workers <= 1:
        for it in items:
            job(it)
    else:  # Agent.run item başına durumu yerelde tutar; kullanım sayacı ContextVar (thread başına)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(job, items))
    print(f"\ndoğruluk (bu çalıştırma)={n_ok}/{len(items)} ({n_ok / len(items):.1%}) | toplam çağrı={calls} | "
          f"toplam maliyet=${cost:.4f} | durma={dict(stops)}")
    print(f"trace'ler: {agent.writer.dir}   (tablo: python -m eval.run_eval {agent.writer.dir})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
