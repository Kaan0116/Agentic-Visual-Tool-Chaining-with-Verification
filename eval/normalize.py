"""Altın cevap ile model çıktısını aynı biçime getirip karşılaştırır.

Şık sözlüğü doluysa karar harftir. Sözlük yoksa metin karşılaştırılır:
boşluk ve büyük/küçük harf kapanır; sayı ve birim ancak ikisi de
aynı birime sahipse eşitlenir.

Her iki tarafa da uygulanan temizlik (normalize_answer): NFKC, dıştaki tırnak ve
markdown işaretleri (**C**, `130`), sondaki tek cümle noktası. Altın cevap bir liste
ise (ocr_43: "['Steamed Pork Dumplinp','xiao long bao']") herhangi bir öğe yeter.
"""
from __future__ import annotations

import ast
import re
import unicodedata
from decimal import Decimal, InvalidOperation

from common.types import Item

_FULL_LETTER = re.compile(
    r"(?i)^\s*(?:"
    r"\(?\s*([ABCD])\s*\)?"
    r"|([ABCD])\s*[.)]"
    r"|(?:(?:the\s+)?(?:final\s+)?(?:answer|cevap)(?:\s+is)?|option|şık)\s*[:\-]?\s*"
    r"(?:option\s+)?\(?\s*([ABCD])\s*\)?\.?"
    r")\s*$"
)
# Yalnızca EŞLEŞEN çiftler soyulur: "**C**", "`130`", "“x”". Tek taraflı "5*", "_id", "'tis" korunur.
_PAIRS = (("**", "**"), ("__", "__"), ('"', '"'), ("'", "'"), ("`", "`"), ("*", "*"), ("_", "_"),
          ("“", "”"), ("‘", "’"))


def _unwrap(s: str) -> str:
    s = s.strip()
    changed = True
    while changed:
        changed = False
        for a, b in _PAIRS:
            if len(s) > len(a) + len(b) and s.startswith(a) and s.endswith(b):
                s = s[len(a):len(s) - len(b)].strip()
                changed = True
                break
    return s
_LEADING = re.compile(r"(?i)^\s*\(?\s*([ABCD])\s*[\)\].:]\s*(.+?)\s*$")
_PURE_NUM = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")
_NUM_UNIT = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(%|px)?$", re.I)


def normalize_answer(text) -> str:
    """Karşılaştırma için ortak temizlik (verifier'lar da bunu kullanır): NFKC, boşluk kapatma,
    casefold, dıştaki tırnak/markdown işaretleri ve sondaki tek nokta."""
    s = unicodedata.normalize("NFKC", "" if text is None else str(text))
    s = _unwrap(" ".join(s.split()))
    if s.endswith(".") and not s.endswith(".."):
        s = s[:-1].rstrip()
    return s.casefold()


def gold_alternatives(answer: str) -> list[str]:
    """Altın cevap "['a', 'b']" biçiminde bir listeyse öğeleri, değilse [answer]."""
    raw = ("" if answer is None else str(answer)).strip()
    if raw.startswith("[") and raw.endswith("]"):
        try:
            v = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return [answer]
        if isinstance(v, (list, tuple)) and v and all(isinstance(x, str) for x in v):
            return list(v) + [answer]  # ham metin de kabul (cevabı olduğu gibi kopyalayan model)
    return [answer]


def answers_match(item: Item, prediction: str) -> bool:
    """Model çıktısı bu sorunun altın cevabıyla aynı mı?"""
    options = item.meta.get("options") or {}
    if options:
        gold = _choice_letter(item.answer, options)
        pred = _choice_letter(prediction, options)
        return gold is not None and gold == pred
    pred_key = _open_key(prediction)
    if pred_key == ("text", ""):  # boş tahmin hiçbir cevaba eşit değil
        return False
    return any(_open_key(g) == pred_key for g in gold_alternatives(item.answer))


def _choice_letter(text: str, options: dict) -> str | None:
    raw = _unwrap("" if text is None else str(text))
    letter = _explicit_letter(raw)
    probe = raw
    if letter is None:
        leading = _LEADING.match(raw)
        if leading:
            letter = leading.group(1).upper()
            probe = leading.group(2).strip()
        # harf yoksa tüm metin şık değeri olabilir
    else:
        probe = ""

    if letter is not None and letter not in options:
        letter = None

    text_letter, ambiguous = _match_option_text(probe, options)
    if ambiguous:
        return None
    if letter and text_letter and letter != text_letter:
        return None
    return letter or text_letter


def _explicit_letter(text: str) -> str | None:
    m = _FULL_LETTER.match(text)
    if not m:
        return None
    found = next(g for g in m.groups() if g)
    return found.upper()


def _match_option_text(probe: str, options: dict) -> tuple[str | None, bool]:
    if not probe:
        return None, False
    hits = [key for key, value in options.items() if _same_option_text(probe, value)]
    if len(hits) == 1:
        return hits[0], False
    if len(hits) > 1:
        return None, True
    return None, False


def _same_option_text(left: str, right: str) -> bool:
    a, b = _collapse(left), _collapse(right)
    na, nb = _decimal(a), _decimal(b)
    if na is not None and nb is not None:
        return na == nb
    return a == b


def _decimal(text: str) -> Decimal | None:
    if not _PURE_NUM.match(text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _open_key(text: str) -> tuple:
    collapsed = normalize_answer(text)
    m = _NUM_UNIT.match(collapsed)
    if not m:
        return ("text", collapsed)
    try:
        number = Decimal(m.group(1))
    except InvalidOperation:
        return ("text", collapsed)
    unit = (m.group(2) or "").casefold()
    return ("num", number, unit)


def _collapse(text: str) -> str:
    return " ".join((text or "").split()).casefold()
