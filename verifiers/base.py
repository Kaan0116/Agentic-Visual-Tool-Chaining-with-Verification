"""Verifier taban sınıfı ve verifier'ların ortak yardımcıları.

Yeni verifier = verifiers/ altında bir modülde Verifier alt sınıfı, `category` = "ocr" | "counting" |
"chart". Parametresiz __init__ olmalı.

ÖNEMLİ: loop verifier'a item'ı gold cevap SİLİNMİŞ olarak verir (item.answer == "").
`trace` = şimdiye kadarki Step listesi (Step.data araçların yapılandırılmış çıktısını taşır).

Çoktan seçmeli sorularda (counting, chart) aday cevap bir harftir ("B"); şıklar
item.meta["options"] = {"A": "...", ...}. Karşılaştırmadan önce `option_text()` ile metne,
öneri yaparken `closest_option()` ile harfe çevirin.

Doğrulanamayan durumlar için `unverifiable()` kullanın: ok=False + evidence["unverifiable"]=True.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Optional

from common.types import Item, Verifier, VerifyResult

try:  # Kişi B'nin normalizasyonu (eval/normalize.py). Gelene kadar aşağıdaki yerel sürüm kullanılır.
    from eval.normalize import normalize_answer as _external_normalize  # type: ignore
except ImportError:  # pragma: no cover - dosya henüz yok
    _external_normalize = None

__all__ = ["Item", "Verifier", "VerifyResult", "is_unverifiable", "normalize_answer", "parse_number", "numbers_close",
           "edit_distance", "text_similarity", "option_text", "closest_option", "is_option_letter",
           "unverifiable", "verifier_config", "verifier_llm"]

# Şık harfi: "B", "(b)", "B.", "B) 12", "Answer: B", "The answer is B". "A lot of..." veya "a b" DEĞİL:
# harften sonra ya metin biter ya da ) ] . : gelir.
_LETTER = re.compile(r"^\s*(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is)?\s*[:：]?\s*)?"
                     r"[\(\[]?\s*([A-Da-d])\s*(?:$|[\)\]\.:].*)", re.S | re.I)
_NUM = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+")


def _local_normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" \t\n\"'`“”‘’.,;:!?。，；：！？")


def normalize_answer(s) -> str:
    """Karşılaştırma için normalize et: NFKC, küçük harf, boşluklar, baştaki/sondaki noktalama."""
    if s is None:
        return ""
    if _external_normalize is not None:
        # B'nin ortak temizliği + verifier'ın eşikleri ayarlanırken kullanılan uç noktalama soyma
        # ("hello!" ile "hello" aynı kalsın; eşikler bununla ölçüldü)
        return _local_normalize(_external_normalize(str(s)))
    return _local_normalize(s)


def parse_number(s) -> Optional[float]:
    """Metindeki ilk sayıyı döndür: '1,234.5' -> 1234.5, '12.8%' -> 12.8, '5 months' -> 5.0."""
    if s is None:
        return None
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return float(s)
    m = _NUM.search(unicodedata.normalize("NFKC", str(s)))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def numbers_close(a, b, rel_tol: float = 0.05, abs_tol: float = 1e-9) -> bool:
    """İki sayı (veya sayı içeren metin) göreli toleransla eşit mi? Biri sayı değilse False."""
    x, y = parse_number(a), parse_number(b)
    if x is None or y is None:
        return False
    return math.isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein mesafesi."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def text_similarity(a, b, ignore_spaces: bool = True) -> float:
    """Normalize edilmiş metinler arasında 1 - (edit mesafesi / uzun olanın uzunluğu); 1.0 = aynı."""
    x, y = normalize_answer(a), normalize_answer(b)
    if ignore_spaces:
        x, y = x.replace(" ", ""), y.replace(" ", "")
    if not x and not y:
        return 1.0
    return 1.0 - edit_distance(x, y) / max(len(x), len(y))


def is_unverifiable(vr) -> bool:
    """VerifyResult "doğrulanamadı" mı? (ok=False ama ret değil.) Demo/planner/eval bunu ret saymamalı."""
    return bool(vr is not None and not vr.ok and (vr.evidence or {}).get("unverifiable"))


def is_option_letter(candidate, item: Item) -> Optional[str]:
    """Aday bir şık harfiyse ("B", "(b)", "B. 12") ve item'da o şık varsa harfi döndür."""
    opts = (item.meta or {}).get("options") or {}
    m = _LETTER.match(str(candidate or ""))
    if opts and m and m.group(1).upper() in opts:
        return m.group(1).upper()
    return None


def option_text(candidate, item: Item) -> str:
    """Şık harfini şık metnine çevir ("B" -> "14.9"); harf değilse adayı olduğu gibi döndür."""
    letter = is_option_letter(candidate, item)
    if letter:
        return str(item.meta["options"][letter])
    return str(candidate or "").strip()


def closest_option(value, options: dict, rel_tol: float = 0.05) -> Optional[str]:
    """Bir değere (sayı veya metin) en yakın şıkkın harfi. Sayısalsa en yakın sayı (rel_tol içinde
    değilse None), değilse en benzer metin (benzerlik < 0.5 ise None)."""
    if not options:
        return None
    v = parse_number(value)
    numeric = {k: parse_number(o) for k, o in options.items()}
    if v is not None and all(n is not None for n in numeric.values()):
        k = min(numeric, key=lambda k: abs(numeric[k] - v))
        return k if math.isclose(numeric[k], v, rel_tol=rel_tol, abs_tol=1e-9) else None
    sims = {k: text_similarity(value, o) for k, o in options.items()}
    k = max(sims, key=sims.get)
    return k if sims[k] >= 0.5 else None


def verifier_config(name: Optional[str] = None) -> dict:
    """config.yaml -> verifiers bölümü (name verilirse verifiers.<name>). Yoksa boş sözlük."""
    from common.config import load_config

    v = load_config().get("verifiers") or {}
    return (v.get(name) or {}) if name else v


def verifier_llm(text_only: bool = False):
    """Verifier'ların ayrı LLM çağrıları için sarmalayıcı (aynı loglama ve maliyet takibi).
    Model: config verifiers.llm_model, yoksa llm.model (planner ile aynı).
    text_only=True (görsel göndermeyen çağrılar: chart hesabı, counting hedef tanımı): varsa
    verifiers.text_model (ör. yerel Qwen3-8B), yoksa yukarıdaki."""
    from common.config import load_config
    from common.llm import LLM

    cfg = load_config()
    v = cfg.get("verifiers") or {}
    model = (v.get("text_model") if text_only else None) or v.get("llm_model")
    if model:
        cfg["llm"]["model"] = model
    return LLM(cfg)


def unverifiable(reason: str, **evidence) -> VerifyResult:
    """Verifier bu soruyu kontrol edemiyor (desteklenmeyen grafik türü, metin bulunamadı...).
    ok=False döner ama bu bir RET değil: evidence["unverifiable"]=True ile işaretlidir."""
    return VerifyResult(ok=False, reason=f"unverifiable: {reason}", evidence={"unverifiable": True, **evidence})
