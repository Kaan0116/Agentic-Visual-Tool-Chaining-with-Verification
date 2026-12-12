"""OCR verifier'ının gerçek veride ön kontrolü (Hafta 5 ölçümünün erken hali, LLM çağrısı yok).

Her OCR item'ı için verifier'a altı aday verilir:
  gold       gold cevabın kendisi                  -> ideal: onay. Ret = yanlış ret (doğru cevabı itmek)
  format     gold, yalnızca noktalama/tire/harf     -> ideal: onay ya da doğrulanamadı; ret = yanlış ret
             büyüklüğü farklı
  corrupt    bir karakteri değişmiş                 -> ideal: ret. Onay = yanlış onay (hatayı kaçırmak)
  truncated  sondan bir harf/rakam eksik            -> onay = yanlış onay ("6980" yerine "698")
  extended   sona bir harf/rakam eklenmiş           -> onay = yanlış onay
  other      görseldeki BAŞKA bir metin satırı      -> onay = yanlış onay (yanlış yeri okumak)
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


def truncated(s: str) -> str:
    idx = [i for i, ch in enumerate(s) if ch.isalnum()]
    if len(idx) < 3:
        return s + ("0" if s[-1:].isdigit() else "s")  # çok kısa: kırpılamaz, uzat
    i = idx[-1]
    return s[:i] + s[i + 1:]


def extended(s: str) -> str:
    return s + ("7" if s[-1:].isdigit() else ("S" if s[-1:].isupper() else "s"))


def format_variant(s: str) -> str:
    for a, b in (("-", "–"), (".", ""), (",", ""), (":", " :")):
        if a in s:
            return s.replace(a, b, 1)
    return s.lower() if s != s.lower() else s.upper()


def other_text(img, gold: str) -> str | None:
    """Görselde gold'a benzemeyen, en uzun OCR satırı (planner'ın yanlış satırı okuması)."""
    from verifiers.base import text_similarity
    from verifiers.ocr import _cached_ocr
    lines = [l["text"].strip() for l in _cached_ocr(img, 0.5) if len(l["text"].strip()) >= 2]
    lines = [t for t in lines if text_similarity(t, gold) < 0.5 and gold.lower() not in t.lower()
             and t.lower() not in gold.lower()]
    return max(lines, key=len) if lines else None


def outcome(r) -> str:
    if r.ok:
        return "accept"
    return "unverifiable" if r.evidence.get("unverifiable") else "reject"


def main(argv=None):
    from experiments.verifier_check import _setup
    ap = argparse.ArgumentParser()
    _setup.add_args(ap)
    ap.add_argument("--no-llm", action="store_true", help="LLM bölge adımını kapat")
    ap.add_argument("--tag", default=None, help="çıktı dosyası eki")
    ap.add_argument("--llm-read", action="store_true", help="ablation: OCR karar veremezse LLM iki kırpımdan okusun")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    with _setup.session(args) as cfg:
        return _main(args, cfg, _setup)


def _main(args, cfg, _setup):
    llm = None if args.no_llm else _setup.make_llm(args, cfg)
    v = _setup.wrap(OCRVerifier(use_llm_region=not args.no_llm, llm=llm, use_llm_read=args.llm_read), args, llm)
    tag = _setup.tag_for(args, args.tag or ("nollm" if args.no_llm
                                             else f"llm_{(args.llm_model or 'config').replace('/', '_')}"))
    out_path = HERE / f"ocr_gold_check_{tag}.jsonl"
    items = _setup.items_for("ocr", args.split)
    if args.limit:
        items = items[: args.limit]
    from common.llm import track_usage
    rows, t0 = [], time.time()
    usage_ctx = track_usage()
    usage = usage_ctx.__enter__()
    for k, it in enumerate(items, 1):
        img = load_image(it.image_path)
        g = gold_text(it.answer)
        row = {"id": it.id, "gold_text": g, "size": list(img.shape[1::-1])}
        cands = [("gold", g), ("format", format_variant(g)), ("corrupt", corrupt(g)),
                 ("truncated", truncated(g)), ("extended", extended(g)), ("other", other_text(img, g))]
        for kind, cand in cands:
            if cand is None:
                row[kind] = None
                continue
            t = time.perf_counter()
            r = v.verify(it, img, cand, [])
            row[kind] = {"candidate": cand, "outcome": outcome(r), "reason": r.reason[:200],
                         "suggested": r.suggested_answer, "seconds": round(time.perf_counter() - t, 2),
                         "llm_box": (r.evidence.get("llm_region") or {}).get("box")}
        rows.append(row)
        print(f"[{k}/{len(items)}] {it.id}: " + " ".join(
            f"{kind}={row[kind]['outcome']}" for kind, _ in cands if row.get(kind)), flush=True)
    usage_ctx.__exit__(None, None, None)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    kinds = (("gold", "accept"), ("format", "accept/unverifiable"), ("corrupt", "reject"),
             ("truncated", "reject"), ("extended", "reject"), ("other", "reject"))
    for kind, good in kinds:
        c = Counter(r[kind]["outcome"] for r in rows if r.get(kind))
        print(f"{kind:9s} n={sum(c.values()):2d} accept={c['accept']} reject={c['reject']} "
              f"unverifiable={c['unverifiable']} (ideal: {good})")
    secs = [r[k]["seconds"] for r in rows for k, _ in kinds if r.get(k)]
    print(f"median {sorted(secs)[len(secs) // 2]:.1f}s per verify, max {max(secs):.1f}s, total {time.time() - t0:.0f}s")
    print(f"LLM calls {usage.n_calls}, cost ${usage.cost_usd:.4f} -> {out_path.name}")


if __name__ == "__main__":
    main()
