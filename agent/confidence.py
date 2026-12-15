"""Taslak güveni ve çabanın belirsizliğe göre yönlendirilmesi (agent.effort_routing; varsayılan KAPALI).

Sinyaller (hepsi ucuz; ek LLM çağrısı yalnızca second look'ta):
  - oy birliği: agent.draft_samples > 1 iken bağımsız araçsız bakışların en çok oyu alan cevabının payı
    ("(unusable)" oyları da paydadadır). pay >= routing_agree_share -> "agreed", değilse "split".
  - verifier kararı: accept | reject | unverifiable | error | none. Kabulün kaynağı ayrıca tutulur:
    "independent" (kategori verifier'ı: OpenCV/OCR) ya da "second_look" (AYNI VLM'in yeniden okuması).
  - second look kararı (varsa): accept | reject | inconsistent | error.

Seviye (Haiku dev izleri, iki koşu, örneklem İÇİ: 3/3 oy birliği + second look onayı -> taslak 35/38 doğru;
3/3 ama onaysız -> 25/51; bölünmüş oylarda çoğunluk taslağı -> 15/53):
  high   : bağımsız verifier onayı (oylar ayrışsa da; Haiku dev'de 10/10 doğru), ya da oy birliği + aynı-model
           onayı (second look)
  low    : geçerli taslak yok, bağımsız ret, bölünmüş oylar, ya da second look taslakla çelişti/tutarsız
  medium : diğerleri (ör. oy birliği var ama kimse kontrol edemedi; ya da tek bakış ve onay yok)
Tek bakışta (draft_samples=1) oy birliği bilinmez: aynı-model onayı tek başına "high" sayılmaz.

Yönlendirme (loop.py): high -> erken dur (verify_draft_stop ile aynı), medium -> normal döngü,
low -> derin döngü (daha çok adım, daha çok asgari araç, ipucu, isteğe bağlı güçlü planner modeli).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

LEVELS = ("high", "medium", "low")
ROUTES = {"high": "stop", "medium": "normal", "low": "deep"}
UNUSABLE = "(unusable)"


def parse_onoff(v) -> bool:
    """config değeri: true/false, "on"/"off", "yes"/"no", 1/0."""
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("on", "true", "yes", "1"):
            return True
        if s in ("off", "false", "no", "0", "", "none", "null"):
            return False
        raise ValueError(f"effort_routing {v!r} geçersiz; on/off olmalı")
    return bool(v)


def verdict_kind(vr) -> str:
    if vr is None:
        return "none"
    if vr.ok:
        return "accept"
    if str(vr.reason or "").startswith("VERIFIER HATASI"):
        return "error"
    if (vr.evidence or {}).get("unverifiable"):
        return "unverifiable"
    return "reject"


def verdict_source(vr) -> Optional[str]:
    """Kabul/ret kararını kim verdi: "second_look" (aynı VLM) | "independent" | None (karar yok)."""
    k = verdict_kind(vr)
    if k not in ("accept", "reject"):
        return None
    return "second_look" if (vr.evidence or {}).get("source") == "second_look" else "independent"


def second_look_decision(vr) -> Optional[str]:
    """VerifyResult'tan second look kararı (verifiers.second_look iki biçimde kaydeder)."""
    if vr is None:
        return None
    ev = vr.evidence or {}
    if ev.get("source") == "second_look":
        return "accept" if vr.ok else "reject"
    info = ev.get("second_look")
    if isinstance(info, dict):
        return info.get("decision") or ("error" if info.get("error") else None)
    return None


def vote_signals(votes: Optional[dict], agree_share: float) -> tuple[int, int, Optional[float], Optional[bool]]:
    """-> (bakış sayısı, en çok oy, pay, agreed). Oy yoksa ya da tek bakışsa pay/agreed None."""
    if not votes:
        return 1, 1, None, None
    n = int(sum(votes.values()))
    top = max((c for a, c in votes.items() if a != UNUSABLE), default=0)
    if n < 2:
        return n, top, None, None
    share = top / n
    return n, top, round(share, 3), share >= float(agree_share) - 1e-9


@dataclass
class Confidence:
    level: str
    n_looks: int = 1
    top_votes: int = 1
    agreement: Optional[float] = None  # en çok oyu alan cevabın payı; None = oy yok
    agreed: Optional[bool] = None
    candidates: dict = field(default_factory=dict)  # oylar (+ second look okumaları ayrı alanda)
    verifier: str = "none"
    verifier_source: Optional[str] = None
    second_look: Optional[str] = None
    second_look_readings: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    @property
    def route(self) -> str:
        return ROUTES[self.level]

    def as_meta(self) -> dict:
        return asdict(self)


def estimate(draft: Optional[str], votes: Optional[dict], vr, agree_share: float = 1.0,
             second_look_info: Optional[dict] = None) -> Confidence:
    """Taslak güveni. second_look_info: loop'un taslak için çalıştırdığı second look'un bilgisi (yoksa None;
    verifier zaten second look sarmalayıcısıysa karar vr'den okunur)."""
    n, top, share, agreed = vote_signals(votes, agree_share)
    kind, src = verdict_kind(vr), verdict_source(vr)
    sl = (second_look_info or {}).get("decision") if second_look_info else second_look_decision(vr)
    readings = [r.get("raw") for r in ((second_look_info or {}).get("readings") or [])
                if isinstance(r, dict) and r.get("raw") not in (None, "")]
    c = Confidence(level="medium", n_looks=n, top_votes=top, agreement=share, agreed=agreed,
                   candidates=dict(votes or {}), verifier=kind, verifier_source=src, second_look=sl,
                   second_look_readings=readings)
    if draft is None:
        c.level, c.reasons = "low", ["no usable draft"]
        return c
    if kind == "reject" and src == "independent":
        c.level, c.reasons = "low", ["independent verifier rejected the draft"]
        return c
    if kind == "accept" and src == "independent":  # bağımsız onay (OpenCV/OCR) oy ayrışsa da yeterli
        c.level, c.reasons = "high", ["independent verifier accepted the draft"]
        return c
    if agreed is False:
        c.level, c.reasons = "low", [f"direct looks split ({top}/{n} for the top answer)"]
        return c
    if sl in ("reject", "inconsistent"):
        c.level, c.reasons = "low", [f"second look {sl}"]
        return c
    if kind == "accept" and agreed:
        c.level, c.reasons = "high", [f"all {n} direct looks agree and a same-model re-reading accepted it"]
        return c
    c.reasons = (["direct looks agree but nothing checked the draft"] if agreed
                 else ["single direct look" + (", same-model accept only" if kind == "accept" else ", not checked")])
    return c


def deep_hint(conf: Confidence, draft: Optional[str], min_tools: int = 2) -> str:
    """Belirsiz (low) taslak için planner'a giden ek geri bildirim (modele giden metin İngilizce)."""
    cands = {a: n for a, n in conf.candidates.items() if a != UNUSABLE}
    parts = []
    if conf.agreed is False and cands:
        parts.append(f"the {conf.n_looks} independent direct looks DISAGREE ("
                     + ", ".join(f"{a!r} x{n}" for a, n in sorted(cands.items(), key=lambda kv: -kv[1])) + ")")
    if conf.second_look in ("reject", "inconsistent") and conf.second_look_readings:
        parts.append("re-readings of the image gave " + ", ".join(repr(r) for r in conf.second_look_readings))
    if draft is None:
        parts.append("no usable draft answer")
    elif conf.verifier == "reject" and conf.verifier_source == "independent":
        parts.append(f"the draft {draft!r} was rejected")
    why = "; ".join(parts) or "the draft is uncertain"
    tools = f" with at least {min_tools} tool calls" if min_tools > 1 else ""
    return (f"UNCERTAIN question: {why}. Treat every candidate as unconfirmed and spend more effort than usual: "
            f"fix any degradation first, isolate the part of the image the question is about, and derive the answer "
            f"from the cleaned view{tools}. The answer may be one of the candidates or "
            f"something else; state in your thought which evidence decides it.")
