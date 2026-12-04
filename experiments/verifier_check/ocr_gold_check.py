"""OCR verifier'ının gerçek veride ön kontrolü (Hafta 5 ölçümünün erken hali, LLM çağrısı yok).

Her OCR item'ı için verifier'a iki aday verilir:
  gold      gold cevabın kendisi     -> ideal: onay. Ret = yanlış ret (doğru cevabı itmek)
  corrupt   bir karakteri değişmiş   -> ideal: ret. Onay = yanlış onay (hatayı kaçırmak)
"unverifiable" ayrıca sayılır: ne onay ne ret, ajan cevabını korur.

Not: trace boş verilir (ajan kırpımı yok), yani yalnızca tüm görsel okunur; gerçek koşuda ajanın
kırptığı bölgeler de okunacağı için sonuçlar burada daha kötümser olabilir.

    python -m experiments.verifier_check.ocr_gold_check --no-llm                 # yalnızca OCR
    python -m experiments.verifier_check.ocr_gold_check --llm-model claude-haiku-5-5   # + LLM bölge adımı
"""
from __future__ import annotations

import argparse
import ast
import json
import time
from collections import Counter
from pathlib import Path

from common.dataset import load_items
from common.images import load_image
from verifiers.ocr import OCRVerifier

HERE = Path(__file__).parent


def gold_text(ans: str) -> str:
    ans = ans.strip()
    if ans.startswith("["):
        try:
            v = ast.literal_eval(ans)
            if isinstance(v, (list, tuple)) and v:
                return str(v[0]).strip()
        except (ValueError, SyntaxError):
            pass
    return ans


def corrupt(s: str) -> str:
    """Ortadaki bir karakteri benzer ama farklı bir karakterle değiştir (tipik VLM hatası)."""
    chars = list(s)
    idx = [i for i, ch in enumerate(chars) if ch.isalnum()]
    if not idx:
        return s + "x"
    i = idx[len(idx) // 2]
    ch = chars[i]
    if ch.isdigit():
        chars[i] = str((int(ch) + 3) % 10)
    elif ch.isascii():
        swap = {"o": "c", "e": "c", "a": "o", "i": "l", "l": "i", "n": "m", "m": "n"}
        low = swap.get(ch.lower(), "x" if ch.lower() != "x" else "y")
        chars[i] = low.upper() if ch.isupper() else low
    else:
        chars[i] = "日" if ch != "日" else "月"
    return "".join(chars)


def outcome(r) -> str:
    if r.ok:
        return "accept"
    return "unverifiable" if r.evidence.get("unverifiable") else "reject"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="LLM bölge adımını kapat")
    ap.add_argument("--llm-model", default=None, help="bölge adımı için model (varsayılan: config)")
    ap.add_argument("--tag", default=None, help="çıktı dosyası eki")
    ap.add_argument("--llm-read", action="store_true", help="ablation: OCR karar veremezse LLM iki kırpımdan okusun")
    args = ap.parse_args()
    llm = None
    if not args.no_llm:
        from common.config import load_config
        from common.llm import LLM
        cfg = load_config()
        if args.llm_model:
            cfg["llm"]["model"] = args.llm_model
        llm = LLM(cfg)
    v = OCRVerifier(use_llm_region=not args.no_llm, llm=llm, use_llm_read=args.llm_read)
    tag = args.tag or ("nollm" if args.no_llm else f"llm_{(args.llm_model or 'config').replace('/', '_')}")
    out_path = HERE / f"ocr_gold_check_{tag}.jsonl"
    items = load_items(categories=["ocr"])
    from common.llm import track_usage
    rows, t0 = [], time.time()
    usage_ctx = track_usage()
    usage = usage_ctx.__enter__()
    for k, it in enumerate(items, 1):
        img = load_image(it.image_path)
        g = gold_text(it.answer)
        row = {"id": it.id, "gold_text": g, "size": list(img.shape[1::-1])}
        for kind, cand in (("gold", g), ("corrupt", corrupt(g))):
            t = time.perf_counter()
            r = v.verify(it, img, cand, [])
            row[kind] = {"candidate": cand, "outcome": outcome(r), "reason": r.reason[:200],
                         "suggested": r.suggested_answer, "seconds": round(time.perf_counter() - t, 2),
                         "llm_box": (r.evidence.get("llm_region") or {}).get("box")}
        rows.append(row)
        print(f"[{k}/{len(items)}] {it.id}: gold={row['gold']['outcome']} "
              f"corrupt({row['corrupt']['candidate']!r})={row['corrupt']['outcome']}", flush=True)
    usage_ctx.__exit__(None, None, None)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    for kind, good in (("gold", "accept"), ("corrupt", "reject")):
        c = Counter(r[kind]["outcome"] for r in rows)
        print(f"{kind:8s} accept={c['accept']} reject={c['reject']} unverifiable={c['unverifiable']} "
              f"(ideal: {good})")
    secs = [r[k]["seconds"] for r in rows for k in ("gold", "corrupt")]
    print(f"median {sorted(secs)[len(secs) // 2]:.1f}s per verify, max {max(secs):.1f}s, total {time.time() - t0:.0f}s")
    print(f"LLM calls {usage.n_calls}, cost ${usage.cost_usd:.4f} -> {out_path.name}")


if __name__ == "__main__":
    main()
