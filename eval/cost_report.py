"""Bütçe takibi.

1) Gerçekleşen: logs/calls.jsonl özetini basar (model ve çağrı türüne göre çağrı, önbellek, hata, token, $).
     python -m eval.cost_report
     python -m eval.cost_report --since 2026-12-05
2) Tahmin (--dry-run): büyük bir koşudan ÖNCE yaklaşık maliyet. API çağrısı yapmaz.
     python -m eval.cost_report --dry-run --mode baseline --split dev
     python -m eval.cost_report --dry-run --mode agent --split test --max-steps 6
     python -m eval.cost_report --dry-run --mode agent --split test --from-run runs/agent_dev   # en iyisi
   --from-run verilirse o koşunun gerçek soru başı maliyeti kullanılır (kategori bazında). Verilmezse token
   sezgisi kullanılır (görsel token ~ w*h/750, üst sınır 1600; düşünme token'ları için çıktı payı). Sezgisel
   tahmin kabadır: aralık olarak (x0.6 - x1.6) basılır. Önbellekteki (cache_dir) çağrılar ücretsizdir;
   tahmin bunu hesaba katmaz.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from typing import Optional

from common.config import load_config, resolve_path

# ---- sezgisel tahmin parametreleri (Haziran 2026 Claude görsel token kuralı: ~w*h/750, uzun kenar 1568)
IMG_TOKEN_CAP = 1600
TEXT_TOKENS_BASELINE = 450
OUT_TOKENS = {"baseline": 350, "planner": 450, "verifier": 400}
HISTORY_TOKENS_PER_STEP = 250
WORKING_IMAGE_SHARE = 0.6        # planner adımlarının kabaca bu kadarında 2. (çalışma) görseli de gider
AVG_STEP_FRACTION = 0.6          # ortalama adım ~ max_steps x bu oran (verifier onayı / erken cevap)
VERIFIER_CALLS = {"ocr": (1, True), "chart": (1, False), "counting": (1, False)}  # (çağrı, görsel var mı)
VERIFIER_TEXT_TOKENS = {"ocr": 300, "chart": 1500, "counting": 350}


def call_kind(tag: str) -> str:
    tag = (tag or "").split("#")[0]
    if tag.startswith("verifier_"):
        return tag.split(":")[0]
    return tag.split(":")[0] or "(etiketsiz)"


def summarize_log(path, since: Optional[str] = None) -> dict:
    by_model: dict = defaultdict(lambda: defaultdict(float))
    by_kind: dict = defaultdict(lambda: defaultdict(float))
    total: dict = defaultdict(float)
    p = resolve_path(path)
    if not p.exists():
        return {"exists": False}
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if since and str(r.get("time", "")) < since:
                continue
            for agg in (by_model[r.get("model", "?")], by_kind[call_kind(r.get("tag", ""))], total):
                agg["records"] += 1
                if not r.get("ok", True):
                    agg["errors"] += 1
                    continue
                agg["calls"] += 1
                agg["cached"] += bool(r.get("cached"))
                agg["ctx_near_limit"] += bool(r.get("ctx_near_limit"))
                agg["input_tokens"] += r.get("input_tokens", 0) or 0
                agg["output_tokens"] += r.get("output_tokens", 0) or 0
                agg["cost_usd"] += 0.0 if r.get("cached") else (r.get("cost_usd", 0.0) or 0.0)
    return {"exists": True, "total": dict(total), "by_model": {k: dict(v) for k, v in by_model.items()},
            "by_kind": {k: dict(v) for k, v in by_kind.items()}}


def _print_group(title: str, groups: dict) -> None:
    print(f"\n### {title}\n")
    print("| | çağrı | önbellek | hata | bağlam sınırında | input tok | output tok | maliyet |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for k, g in sorted(groups.items(), key=lambda kv: -kv[1].get("cost_usd", 0)):
        print(f"| {k} | {int(g.get('calls', 0))} | {int(g.get('cached', 0))} | {int(g.get('errors', 0))} | "
              f"{int(g.get('ctx_near_limit', 0))} | {int(g.get('input_tokens', 0)):,} | "
              f"{int(g.get('output_tokens', 0)):,} | ${g.get('cost_usd', 0):.4f} |")


# ------------------------------------------------------------------ tahmin
def image_tokens(path: str, max_side: int = 1568) -> int:
    import cv2
    im = cv2.imread(path)
    if im is None:
        return IMG_TOKEN_CAP
    h, w = im.shape[:2]
    s = min(1.0, max_side / max(h, w))
    return int(min(IMG_TOKEN_CAP, (w * s) * (h * s) / 750))


def tool_spec_tokens() -> int:
    try:
        from agent.executor import ToolExecutor
        return len(json.dumps(ToolExecutor().specs(), ensure_ascii=False)) // 4
    except Exception:  # noqa: BLE001
        return 3000


def estimate_items(items, mode: str, cfg: dict, max_steps: int, use_verifier: bool = True) -> dict:
    """Sezgisel tahmin: -> {"in": token, "out": token, "calls": n, "cost": $, "by_category": {...}}."""
    model = cfg["llm"]["model"]
    price = (cfg.get("pricing") or {}).get(model) or {}
    pin, pout = price.get("input_per_mtok", 0) / 1e6, price.get("output_per_mtok", 0) / 1e6
    max_side = int(cfg["llm"].get("max_image_side", 1568) or 1568)
    spec_tok = tool_spec_tokens() if mode == "agent" else 0
    sys_tok = 700
    tot = defaultdict(float)
    by_cat: dict = defaultdict(lambda: defaultdict(float))
    for it in items:
        img = image_tokens(it.image_path, max_side)
        if mode == "baseline":
            calls, tin, tout = 1, img + TEXT_TOKENS_BASELINE, OUT_TOKENS["baseline"]
        else:
            steps = max(1.0, max_steps * AVG_STEP_FRACTION)
            tin = tout = 0.0
            for k in range(int(round(steps))):
                tin += img * (1 + WORKING_IMAGE_SHARE) + spec_tok + sys_tok + HISTORY_TOKENS_PER_STEP * k + 200
                tout += OUT_TOKENS["planner"]
            calls = int(round(steps))
            if use_verifier and it.category in VERIFIER_CALLS:
                n, with_img = VERIFIER_CALLS[it.category]
                calls += n
                tin += n * (VERIFIER_TEXT_TOKENS[it.category] + (img if with_img else 0))
                tout += n * OUT_TOKENS["verifier"]
        cost = tin * pin + tout * pout
        for agg in (tot, by_cat[it.category]):
            agg["items"] += 1
            agg["calls"] += calls
            agg["in"] += tin
            agg["out"] += tout
            agg["cost"] += cost
    return {"model": model, "priced": bool(price), **dict(tot), "by_category": {k: dict(v) for k, v in by_cat.items()}}


def estimate_from_run(items, run_path) -> dict:
    """Önceki bir koşunun kategori başına ortalama gerçek maliyeti x yeni item sayısı."""
    from eval.runs import load_run
    recs = load_run(run_path)
    per_cat: dict = defaultdict(list)
    for r in recs:
        per_cat[r["category"]].append(r)
    allr = recs
    tot = defaultdict(float)
    by_cat: dict = defaultdict(lambda: defaultdict(float))
    for it in items:
        src = per_cat.get(it.category) or allr
        if not src:
            continue
        c = sum(r["cost_usd"] for r in src) / len(src)
        n = sum(r["n_calls"] for r in src) / len(src)
        for agg in (tot, by_cat[it.category]):
            agg["items"] += 1
            agg["calls"] += n
            agg["cost"] += c
    return {"source_items": len(recs), **dict(tot), "by_category": {k: dict(v) for k, v in by_cat.items()}}


def print_estimate(est: dict, heuristic: bool) -> None:
    print("| kategori | item | ~çağrı | ~maliyet |")
    print("|---|---:|---:|---:|")
    for cat, v in sorted(est["by_category"].items()):
        print(f"| {cat} | {int(v['items'])} | {v['calls']:.0f} | ${v['cost']:.2f} |")
    c = est.get("cost", 0.0)
    if heuristic:
        print(f"\nTOPLAM ~${c:.2f}  (kaba aralık ${0.6 * c:.2f} - ${1.6 * c:.2f}); ~{est.get('calls', 0):.0f} çağrı, "
              f"~{est.get('in', 0) / 1e6:.2f}M input + ~{est.get('out', 0) / 1e6:.2f}M output token")
        if not est.get("priced"):
            print(f"Not: config pricing'de '{est['model']}' yok (yerel model ise ücretsiz); maliyet 0 göründü. "
                  f"Yerel modelde asıl kısıt süre: token sayılarına bakın.")
    else:
        print(f"\nTOPLAM ~${c:.2f}; ~{est.get('calls', 0):.0f} çağrı (kaynak koşu: {est['source_items']} item)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--log", default=None, help="varsayılan: config llm.log_path")
    ap.add_argument("--since", default=None, help="ISO zaman öneki, ör. 2026-12-05")
    ap.add_argument("--dry-run", action="store_true", help="koşu maliyeti tahmini (API çağrısı yok)")
    ap.add_argument("--mode", choices=["baseline", "agent"], default="agent")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-verifier", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--from-run", default=None, help="gerçek soru başı maliyeti bu koşudan al")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    cfg = load_config(args.config, {"llm": {"model": args.model}} if args.model else None)

    if args.dry_run:
        from common.splits import select_items
        items = select_items(args.split, args.categories, None, args.limit)
        steps = args.max_steps or int((cfg.get("agent") or {}).get("max_steps", 6))
        print(f"## Tahmin: mode={args.mode} split={args.split} item={len(items)} model={cfg['llm']['model']}"
              + (f" max_steps={steps} verifier={'kapalı' if args.no_verifier else 'açık'}" if args.mode == "agent" else "")
              + "\n")
        if args.from_run:
            print_estimate(estimate_from_run(items, args.from_run), heuristic=False)
        else:
            print_estimate(estimate_items(items, args.mode, cfg, steps, not args.no_verifier), heuristic=True)
        return 0

    log = args.log or cfg["llm"].get("log_path") or "logs/calls.jsonl"
    s = summarize_log(log, args.since)
    if not s["exists"]:
        print(f"{log} yok: henüz LLM çağrısı yapılmamış.")
        return 0
    t = s["total"]
    print(f"## {log}{' (since ' + args.since + ')' if args.since else ''}\n")
    print(f"Toplam: {int(t.get('calls', 0))} başarılı çağrı ({int(t.get('cached', 0))} önbellekten), "
          f"{int(t.get('errors', 0))} hatalı deneme, maliyet ${t.get('cost_usd', 0):.4f}")
    if t.get("ctx_near_limit"):
        print(f"UYARI: {int(t['ctx_near_limit'])} çağrıda istem num_ctx'in %95'ini aştı (ctx_near_limit): Ollama "
              f"istemi baştan kırpmış olabilir. llm.ollama.num_ctx'i artırın ya da agent.max_obs_chars'ı azaltın.")
    _print_group("Modele göre", s["by_model"])
    _print_group("Çağrı türüne göre", s["by_kind"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
