"""Metrikler: kategori bazında doğruluk, genel doğruluk, ortalama adım / araç / LLM çağrısı, soru başına
maliyet; bootstrap %95 güven aralığı; eşleştirilmiş McNemar testi.

Bağımlılık yok (scipy gerekmez): McNemar kesin binom testiyle hesaplanır (küçük örneklemde doğru olan).
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Iterable, Optional, Sequence

CATEGORY_ORDER = ("ocr", "counting", "chart")
N_BOOT = 1000
SEED = 42


def bootstrap_ci(values: Sequence[float], n_boot: int = N_BOOT, alpha: float = 0.05,
                 seed: int = SEED) -> tuple[float, float]:
    """Ortalamanın yüzdelik bootstrap güven aralığı (doğruluk için values = 0/1)."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(math.floor(alpha / 2 * n_boot))]
    hi = means[min(n_boot - 1, int(math.ceil((1 - alpha / 2) * n_boot)) - 1)]
    return lo, hi


def paired_bootstrap_diff_ci(a: Sequence[float], b: Sequence[float], n_boot: int = N_BOOT, alpha: float = 0.05,
                             seed: int = SEED) -> tuple[float, float]:
    """Eşleştirilmiş fark (b - a) ortalamasının bootstrap güven aralığı."""
    diffs = [float(y) - float(x) for x, y in zip(a, b)]
    return bootstrap_ci(diffs, n_boot, alpha, seed)


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> dict:
    """Eşleştirilmiş doğru/yanlış listeleri. b01 = a yanlış, b doğru; b10 = a doğru, b yanlış.
    Kesin (binom) iki yönlü p değeri: uyuşmayan çift sayısı küçükken ki-kare yaklaşımı güvenilmez."""
    if len(a) != len(b):
        raise ValueError("McNemar için iki liste aynı item'lar üzerinde, aynı uzunlukta olmalı")
    b01 = sum(1 for x, y in zip(a, b) if not x and y)
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = b01 + b10
    if n == 0:
        p = 1.0
    else:
        k = min(b01, b10)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"b01": b01, "b10": b10, "n_discordant": n, "p_value": p}


def _mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(records: Sequence[dict], categories: Optional[Sequence[str]] = None) -> list[dict]:
    """Kategori başına + "all" satırı: n, doğru, doğruluk, CI, ort. adım/araç/çağrı, maliyet, durma dağılımı."""
    cats = list(categories) if categories else [c for c in CATEGORY_ORDER if any(r["category"] == c for r in records)]
    cats += sorted({r["category"] for r in records} - set(cats))
    rows = []
    for cat in cats + ["all"]:
        rs = [r for r in records if cat == "all" or r["category"] == cat]
        if not rs:
            continue
        corr = [1.0 if r["correct"] else 0.0 for r in rs]
        strict = [1.0 if r.get("correct_strict", r["correct"]) else 0.0 for r in rs]
        lo, hi = bootstrap_ci(corr)
        rows.append({
            "category": cat, "n": len(rs), "correct": int(sum(corr)), "accuracy": _mean(corr),
            "ci_low": lo, "ci_high": hi, "accuracy_strict": _mean(strict),
            "judge_flips": int(sum(corr) - sum(strict)),
            "avg_steps": _mean(r["n_steps"] for r in rs),
            "avg_tool_calls": _mean(r["n_tool_calls"] for r in rs),
            # araç kullanmadan verilen cevap oranı (baseline'da tanım gereği %100)
            "no_tool_share": _mean(1.0 if r.get("n_tool_ok", r["n_tool_calls"]) == 0 else 0.0 for r in rs),
            "chance": _mean(r.get("chance", 0.0) for r in rs),
            "avg_llm_calls": _mean(r["n_calls"] for r in rs),
            "cost_per_item": _mean(r["cost_usd"] for r in rs),
            "total_cost": sum(r["cost_usd"] for r in rs),
            "stopped_by": dict(Counter(r["stopped_by"] for r in rs)),
        })
    return rows


def summarize_subgroups(records: Sequence[dict]) -> list[dict]:
    """Alt gruplar (ör. OCR'ı ocr_cjk / ocr_latin diye böler). Yalnızca kategoriden farklı alt grup varsa satır üretir."""
    relabeled = [{**r, "category": r.get("subgroup", r["category"])} for r in records
                 if r.get("subgroup", r["category"]) != r["category"]]
    return [row for row in summarize(relabeled) if row["category"] != "all"] if relabeled else []


def compare(base: Sequence[dict], other: Sequence[dict]) -> list[dict]:
    """İki koşuyu ORTAK item'lar üzerinde karşılaştır (kategori başına + all): doğruluk farkı, fark CI'ı,
    McNemar."""
    b = {r["item_id"]: r for r in base}
    o = {r["item_id"]: r for r in other}
    common = sorted(set(b) & set(o))
    cats = [c for c in CATEGORY_ORDER if any(b[i]["category"] == c for i in common)]
    rows = []
    for cat in cats + ["all"]:
        ids = [i for i in common if cat == "all" or b[i]["category"] == cat]
        if not ids:
            continue
        x = [b[i]["correct"] for i in ids]
        y = [o[i]["correct"] for i in ids]
        lo, hi = paired_bootstrap_diff_ci(x, y)
        m = mcnemar(x, y)
        rows.append({"category": cat, "n": len(ids), "acc_base": _mean(map(float, x)), "acc_other": _mean(map(float, y)),
                     "diff": _mean(map(float, y)) - _mean(map(float, x)), "diff_ci_low": lo, "diff_ci_high": hi,
                     "only_other_correct": m["b01"], "only_base_correct": m["b10"], "mcnemar_p": m["p_value"]})
    return rows


FINAL_FROM_ORDER = ("draft", "planner", "kept_draft", "draft_fallback")


def final_from_rows(records: Sequence[dict]) -> list[dict]:
    """Final cevabın kaynağı (meta.final_from) dağılımı ve her kaynağın doğruluğu. Baseline'da alan yoktur."""
    groups: dict[str, list] = {}
    for r in records:
        ff = (r.get("meta") or {}).get("final_from")
        if ff:
            groups.setdefault(ff, []).append(r)
    order = [k for k in FINAL_FROM_ORDER if k in groups] + sorted(set(groups) - set(FINAL_FROM_ORDER))
    n_all = len(records)
    return [{"final_from": k, "n": len(groups[k]), "share": len(groups[k]) / max(1, n_all),
             "correct": sum(1 for r in groups[k] if r["correct"]),
             "accuracy": _mean(1.0 if r["correct"] else 0.0 for r in groups[k])} for k in order]


def final_from_compact(records: Sequence[dict]) -> str:
    """Tek hücrelik özet: 'draft:40 (55%) · planner:20 (30%) · ...' (parantez: o kaynağın doğruluğu)."""
    rows = final_from_rows(records)
    return " · ".join(f"{r['final_from']}:{r['n']} ({pct(r['accuracy'])})" for r in rows) or "-"


def gate_counterfactual(records: Sequence[dict]) -> dict:
    """Kapının geri aldığı cevaplar (final_from == kept_draft) için karşı-olgusal sayım, AYNI koşu içinde:
    taslak (= final) doğru mu, planner'ın geri alınan cevabı (meta.planner_final) doğru olur muydu?
    Doğruluk kural ile (eval.normalize.answers_match) hesaplanır; judge kullanılmaz (iki tarafa eşit davranmak için)."""
    from eval.normalize import answers_match
    out = {"n": 0, "draft_right": 0, "planner_right": 0, "both_wrong": 0, "both_right": 0}
    for r in records:
        meta = r.get("meta") or {}
        if meta.get("final_from") != "kept_draft":
            continue
        item = r["item"]
        d_ok = bool(answers_match(item, meta.get("draft") or r["final_answer"]))
        p_ok = bool(answers_match(item, meta.get("planner_final") or ""))
        out["n"] += 1
        if d_ok and p_ok:
            out["both_right"] += 1
        elif d_ok:
            out["draft_right"] += 1
        elif p_ok:
            out["planner_right"] += 1
        else:
            out["both_wrong"] += 1
    out["net_gain"] = out["draft_right"] - out["planner_right"]  # kapının net katkısı (soru sayısı)
    return out


def format_gate(cf: dict) -> str:
    if not cf.get("n"):
        return "kapı hiçbir cevabı geri almadı"
    return (f"kapı {cf['n']} cevabı geri aldı: taslak doğru/planner yanlış {cf['draft_right']}, "
            f"planner doğru/taslak yanlış {cf['planner_right']}, ikisi de yanlış {cf['both_wrong']}"
            + (f", ikisi de doğru {cf['both_right']}" if cf["both_right"] else "")
            + f" -> net {cf['net_gain']:+d} soru")


# ------------------------------------------------------------------ biçimleme
def pct(x: float) -> str:
    return "-" if x != x else f"{100 * x:.1f}%"


def format_table(rows: Sequence[dict], cols: Sequence[tuple[str, str]]) -> str:
    """cols = [(anahtar, başlık)]. Markdown tablo."""
    def cell(r, k):
        v = r.get(k)
        if k in ("accuracy", "acc_base", "acc_other", "accuracy_strict", "no_tool_share", "chance", "share"):
            return pct(v)
        if k == "ci":
            return f"[{pct(r['ci_low'])}, {pct(r['ci_high'])}]"
        if k == "diff":
            return f"{100 * v:+.1f} pp"
        if k == "diff_ci":
            return f"[{100 * r['diff_ci_low']:+.1f}, {100 * r['diff_ci_high']:+.1f}]"
        if k in ("cost_per_item", "total_cost"):
            return f"${v:.4f}"
        if k == "mcnemar_p":
            return f"{v:.3f}"
        if k == "stopped_by":
            return ", ".join(f"{a}:{b}" for a, b in sorted((v or {}).items()))
        if isinstance(v, float):
            return f"{v:.2f}"
        return str(v)
    head = "| " + " | ".join(h for _, h in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    body = ["| " + " | ".join(cell(r, k) for k, _ in cols) + " |" for r in rows]
    return "\n".join([head, sep, *body])


SUMMARY_COLS = [("category", "kategori"), ("n", "n"), ("correct", "doğru"), ("accuracy", "doğruluk"),
                ("ci", "%95 CI"), ("chance", "şans tabanı"), ("avg_steps", "ort. adım"), ("avg_tool_calls", "ort. araç"),
                ("no_tool_share", "araçsız cevap"),
                ("avg_llm_calls", "ort. LLM çağrısı"), ("cost_per_item", "$/soru"), ("stopped_by", "durma")]
JUDGE_COLS = [("accuracy_strict", "katı doğruluk (yalnız kural)"), ("judge_flips", "judge'ın çevirdiği")]
COMPARE_COLS = [("category", "kategori"), ("n", "n"), ("acc_base", "A"), ("acc_other", "B"), ("diff", "B-A"),
                ("diff_ci", "fark %95 CI"), ("only_other_correct", "yalnız B doğru"),
                ("only_base_correct", "yalnız A doğru"), ("mcnemar_p", "McNemar p")]
FINAL_FROM_COLS = [("final_from", "final cevabın kaynağı"), ("n", "n"), ("share", "pay"), ("correct", "doğru"),
                   ("accuracy", "doğruluk")]
