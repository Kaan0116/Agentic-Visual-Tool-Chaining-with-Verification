"""Chart verifier: grafikten bağımsız olarak okunan değerlerle soruyu yeniden hesapla.

İki katman, ikisi de ajanın VLM'inden bağımsız:
  1. Algı (verifiers/chart_extract.py): yalnızca OpenCV + OCR. Eksenler (tick etiketlerinden doğrusal
     ölçek), çubuklar (alt/üst değer), noktalar, pasta dilimleri (alan payı), veri ve kategori etiketleri.
  2. Hesap: METİN tabanlı bir LLM çağrısı (görseli görmez, ajanın cevabını görmez). Olgulardan bir
     aritmetik ifade yazar; ifade güvenli AST değerlendiricisiyle (verifiers/safe_math.py) hesaplanır.
     İfadedeki her sayı olgularda geçmeli (%1 yuvarlama payı): model dünya bilgisinden sayı uyduramaz.

Karar (şıklı sorular; tolerans config: verifiers.chart.rel_tol, varsayılan %5):
  - hesaplanan değerin tolerans bandında YALNIZCA ajanın şıkkı var             -> ok=True
  - ajanın şıkkı bandın dışında, tek bir başka şık içinde                       -> ok=False, o şık önerilir
  - ajanın şıkkı bandın dışında, birden çok şık içinde                          -> ok=False, öneri yok (liste)
  - bantta birden çok şık var (şıklar okuma hassasiyetimizden daha yakın)        -> unverifiable
  - hiçbir şık bantta değil / olgular yetersiz / desteklenmeyen grafik / hata    -> unverifiable
Pasta paylarından hesaplanan değerlerde bant, payın mutlak ölçüm hatasına göre genişler
(verifiers.chart.pie_abs_pp, varsayılan 1 yüzde puanı; bkz. pie_rel_error).
Yüzde/oran birimi farkı (12.8 ile 0.128) şıklara göre otomatik düzeltilir.
Sayım soruları ("how many", "count", "number of"): yalnızca birebir eşleşme onaylar, uyuşmazlık
doğrulanamadı olur (CV sayımı üst üste binen öğeleri kaçırabilir; asla ret).

Desteklenen grafikler: dikey/yatay çubuk (yığılmış, şelale, Gantt), çizgi (işaretçili ya da düz), pasta/halka, veri
etiketi basılı her grafik. Desteklenmeyenler: 3B, logaritmik eksen, harita, radar,
dağılım, ısı haritası. Bunlarda "doğrulanamadı" döner; loop bunu ret saymaz.
"""
from __future__ import annotations

import math
import re
import time
from typing import Optional

import numpy as np

from common.types import Item, Verifier, VerifyResult
from verifiers.base import (is_option_letter, option_text, parse_number, text_similarity, unverifiable,
                            verifier_config, verifier_llm)
from verifiers.chart_extract import extract
from verifiers.safe_math import UnsafeExpression, number_literals, safe_eval

SYSTEM = ("You are a careful calculator for questions about a chart. You do NOT see the chart: you get facts "
          "extracted from it by computer vision and OCR. Use ONLY those facts. Never use outside knowledge and "
          "never guess missing values. Reply with ONLY one JSON object.")

PROMPT = """Question: {question}
{options}
Extracted chart facts:
{facts}

Compute the answer from these facts. Do not choose an option by guessing; the options are shown only so you
use the same unit (for example percent vs fraction).
- Numeric answer: give an arithmetic expression that uses fact values as literal numbers, copied as printed,
  e.g. "1406" or "128 / (128 + 870) * 100". Allowed: + - * / ** ( ) min max sum abs round len.
  For counting questions the expression is the count itself, e.g. "7".
- Category/label answer: give the label exactly as it appears in the facts.
- If the facts do not contain what the question needs (missing series, unreadable values, wrong part of the
  chart), answer "insufficient".
JSON: {{"kind": "number" | "label" | "insufficient", "expression": "...", "label": "...",
"explanation": "<one sentence: which facts you used>"}}"""

SMALL_CONSTANTS = {0, 1, 2, 3, 4, 5, 10, 12, 24, 60, 100, 1000}
_NUM_IN_TEXT = re.compile(r"-?\d+(?:\.\d+)?")


def _verifier_config(name: str) -> dict:
    try:
        return verifier_config(name)
    except Exception:  # noqa: BLE001
        return {}


def fact_numbers(facts_text: str) -> list[float]:
    return [float(m.group(0)) for m in _NUM_IN_TEXT.finditer(facts_text.replace(",", ""))]


def literals_grounded(expr: str, facts_text: str, n_items: int, rel: float = 0.01) -> tuple[bool, list]:
    """İfadedeki her sayı olgularda var mı (%1 pay), küçük bir sabit mi, ya da makul bir sayım mı?"""
    known = [abs(v) for v in fact_numbers(facts_text)]
    bad = []
    for x in number_literals(expr):
        if x in SMALL_CONSTANTS or (x.is_integer() and x <= max(12, n_items)):
            continue
        if not any(abs(x - f) <= max(rel * f, 1e-9) for f in known):
            bad.append(x)
    return not bad, bad


_COUNT_Q = re.compile(r"\bhow many\b|\bcount\b|\bnumber of\b", re.I)


def is_count_question(q: str) -> bool:
    return bool(_COUNT_Q.search(q or ""))


def pie_rel_error(expr: str, pies, abs_pp: float) -> float:
    """İfadede kullanılan pasta payları için göreli hata tahmini.

    Dilim payı alan ölçümünden gelir; hassasiyeti mutlak olarak ~1 yüzde puanı (kenar yumuşatma, etiket
    çizgileri, halka deliği). Küçük bir dilimde bu, %5 bandından çok daha büyük bir göreli hatadır
    (chart_5: gerçek %8, ölçülen %7.2). Kullanılan her pay için abs_pp / pay eklenir (çarpım/bölüm için
    birinci dereceden hata; toplamda fazla tahmin eder, yani daha az ret, güvenli taraf)."""
    shares = [100.0 * s.share for p in pies for s in p.sectors if s.share > 0]
    err = 0.0
    for x in number_literals(expr):
        x = abs(x)
        for pct in shares:
            if abs(x - pct) <= max(0.06, 0.005 * pct) or abs(100 * x - pct) <= max(0.06, 0.005 * pct):
                err += abs_pp / max(pct, abs_pp)
                break
    return err


def option_values(options: dict) -> Optional[dict]:
    vals = {k: parse_number(v) for k, v in options.items()}
    return vals if vals and all(v is not None for v in vals.values()) else None


def best_unit_scale(v: float, vals: dict) -> float:
    """Yüzde/oran farkını düzelt: değeri şıklara en yakın yapan çarpan (1, 100, 0.01)."""
    def miss(s):
        return min(abs(o - v * s) / max(abs(o), 1e-9) for o in vals.values())
    return min((1.0, 100.0, 0.01), key=miss)


class ChartVerifier(Verifier):
    category = "chart"

    def __init__(self, rel_tol: Optional[float] = None, llm=None):
        vcfg = _verifier_config("chart")
        self.rel_tol = float(rel_tol if rel_tol is not None else vcfg.get("rel_tol", 0.05))
        self.pie_abs_pp = float(vcfg.get("pie_abs_pp", 1.0))
        self._llm = llm

    def _get_llm(self):
        if self._llm is None:
            self._llm = verifier_llm()
        return self._llm

    def verify(self, item: Item, image: np.ndarray, candidate: str, trace: list) -> VerifyResult:
        t0 = time.perf_counter()
        facts = extract(image)
        facts_text = facts.to_text()
        ev: dict = {"facts": facts_text, "rel_tol": self.rel_tol}
        if not facts.supported:
            return unverifiable("no supported chart elements (bars with a value axis, line markers, pie sectors "
                                "or printed data labels) could be extracted", **ev)
        opts = (item.meta or {}).get("options") or {}
        opt_txt = ("Answer options: " + "  ".join(f"{k}) {v}" for k, v in opts.items()) + "\n") if opts else ""
        try:
            obj, r = self._get_llm().chat_json(PROMPT.format(question=item.question, options=opt_txt, facts=facts_text),
                                               system=SYSTEM, max_tokens=4000, tag="verifier_chart_calc")
            ev.update(llm=obj, llm_cost_usd=r.cost_usd)
        except Exception as e:  # noqa: BLE001
            return unverifiable(f"calculator call failed: {type(e).__name__}: {e}", **ev)
        ev["elapsed_s"] = round(time.perf_counter() - t0, 2)
        kind = str(obj.get("kind", "")).lower() if isinstance(obj, dict) else ""
        if kind == "label":
            return self._decide_label(item, candidate, str(obj.get("label", "")), facts, ev)
        if kind != "number":
            why = obj.get("explanation", "") if isinstance(obj, dict) else ""
            return unverifiable(f"the extracted facts are not enough to compute this ({why})".strip(), **ev)

        expr = str(obj.get("expression", ""))
        n_items = len(facts.marks) + sum(len(p.sectors) for p in facts.pies) + len(facts.texts)
        ok_lits, bad = literals_grounded(expr, facts_text, n_items)
        if not ok_lits:
            return unverifiable(f"calculation used numbers that are not in the extracted facts: {bad}", **ev)
        try:
            v = safe_eval(expr)
        except UnsafeExpression as e:
            return unverifiable(f"could not evaluate {expr!r}: {e}", **ev)
        ev.update(expression=expr, computed=v)
        pie_err = pie_rel_error(expr, facts.pies, self.pie_abs_pp)
        if pie_err > 0:
            ev["pie_rel_error"] = round(pie_err, 4)
        # Sayım modu yalnızca makul bir öğe sayısı için: "number of visitors" gibi sorularda 3821 bir
        # sayım değil, okunan bir değerdir ve normal bantla karşılaştırılır.
        if is_count_question(item.question) and float(v).is_integer() and 0 <= v <= max(12, n_items):
            return self._decide_count(item, candidate, int(v), ev)
        return self._decide_number(item, candidate, v, ev)

    # ------------------------------------------------------------ kararlar
    def _decide_count(self, item: Item, candidate: str, n: int, ev: dict) -> VerifyResult:
        """Sayım soruları: CV sayımı üst üste binen/küçük öğeleri kaçırabilir. Birebir eşleşme onaylar,
        uyuşmazlık reddetmez (doğrulanamadı)."""
        ev["count_mode"] = True
        c = parse_number(option_text(candidate, item))
        if c is not None and int(c) == n and float(c).is_integer():
            return VerifyResult(ok=True, evidence=ev, reason=f"independently counted {n} in the chart")
        return unverifiable(f"independently counted {n}, the answer says {option_text(candidate, item)!r}; "
                            f"computer-vision counts can miss overlapping items, so this is not a rejection", **ev)

    def _decide_number(self, item: Item, candidate: str, v: float, ev: dict) -> VerifyResult:
        opts = (item.meta or {}).get("options") or {}
        vals = option_values(opts)
        tol = max(self.rel_tol, ev.get("pie_rel_error", 0.0))
        ev["tolerance"] = round(tol, 4)
        if not vals:  # şıksız (veya sayısal olmayan şıklı) soru: yalnızca onay ya da doğrulanamadı
            c = parse_number(option_text(candidate, item))
            if c is not None and math.isclose(c, v, rel_tol=tol, abs_tol=1e-9):
                return VerifyResult(ok=True, evidence=ev, reason=f"recomputed {v:.4g} from the chart matches {c:g}")
            return unverifiable(f"recomputed {v:.4g} from the chart; cannot confirm {candidate!r}", **ev)
        scale = best_unit_scale(v, vals)
        v2 = v * scale
        band = tol * max(abs(v2), 1e-9)
        inband = sorted((k for k, o in vals.items() if abs(o - v2) <= band), key=lambda k: abs(vals[k] - v2))
        cand = is_option_letter(candidate, item)
        if cand is None:  # aday şık metni olarak yazılmış olabilir ("12.8")
            c = parse_number(option_text(candidate, item))
            cand = next((k for k, o in vals.items() if c is not None and math.isclose(o, c, rel_tol=1e-6)), None)
        ev.update(unit_scale=scale, value_in_option_units=v2, options_in_band=inband, candidate_option=cand)
        shown = f"{v2:.4g}" + (f" (= {v:.4g} x {scale:g})" if scale != 1 else "")
        if not inband:
            return unverifiable(f"recomputed {shown} from the chart, which matches no option within "
                                f"{100 * tol:.0f}%", **ev)
        if cand in inband and len(inband) == 1:
            return VerifyResult(ok=True, evidence=ev,
                                reason=f"recomputed {shown} from the chart; only option {cand} ({opts[cand]}) is within "
                                       f"{100 * tol:.0f}%")
        if cand in inband:
            return unverifiable(f"recomputed {shown}; options {', '.join(inband)} are all within "
                                f"{100 * tol:.0f}%, too close to tell apart from the chart", **ev)
        base = (f"recomputed {shown} from values read off the chart ({ev.get('expression')}); your option {cand} "
                f"({opts.get(cand, candidate)}) is more than {100 * tol:.0f}% away")
        if len(inband) == 1:
            best = inband[0]
            return VerifyResult(ok=False, evidence=ev, suggested_answer=best,
                                reason=f"{base}, option {best} ({opts[best]}) matches")
        # Birden çok şık bantta: ret doğru ama TEK öneri yanıltabilir (gerçek veride en yakın şık 3/6
        # durumda gold değildi). Makul şıkları listele, öneri verme.
        plausible = ", ".join(f"{k} ({opts[k]})" for k in inband)
        return VerifyResult(ok=False, evidence=ev,
                            reason=f"{base}; options within {100 * tol:.0f}%: {plausible}. Re-read the "
                                   f"chart values precisely to choose between them")

    def _decide_label(self, item: Item, candidate: str, label: str, facts, ev: dict) -> VerifyResult:
        ev["label"] = label
        if not label.strip():
            return unverifiable("calculator returned an empty label", **ev)
        known = [t["text"] for t in facts.texts] + [m.color for m in facts.marks] +             [s.color for p in facts.pies for s in p.sectors]
        in_facts = any(text_similarity(label, k) >= 0.8 for k in known)
        if not in_facts:
            return unverifiable(f"label {label!r} does not appear in the extracted facts", **ev)
        opts = (item.meta or {}).get("options") or {}
        if not opts:
            ok = text_similarity(label, option_text(candidate, item)) >= 0.8
            return (VerifyResult(ok=True, evidence=ev, reason=f"the chart facts point to {label!r}") if ok else
                    unverifiable(f"the chart facts point to {label!r}; cannot confirm {candidate!r}", **ev))
        sims = {k: text_similarity(label, o) for k, o in opts.items()}
        best = max(sims, key=sims.get)
        if sims[best] < 0.8:
            return unverifiable(f"the chart facts point to {label!r}, which matches no option", **ev)
        cand = is_option_letter(candidate, item)
        if cand == best:
            return VerifyResult(ok=True, evidence=ev, reason=f"the chart facts point to {label!r} = option {best}")
        return VerifyResult(ok=False, evidence=ev, suggested_answer=best,
                            reason=f"the chart facts point to {label!r} (option {best}), not option {cand}")
