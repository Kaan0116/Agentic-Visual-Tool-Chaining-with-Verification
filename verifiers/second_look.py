"""Second look (v4 ablation kolu, config verifiers.second_look; varsayılan KAPALI).

Sorun: v3 dev koşusunda bağımsız verifier'lar 63 taslağın hiçbirini reddetmedi; yanlış taslakların 39'unda
"doğrulanamadı" dedi. Kapı politikaları, verifier yanlış taslağı reddedemedikçe sonucu değiştiremez: asıl darboğaz
kapsam (~%3).

Yöntem: kategorinin bağımsız verifier'ı "doğrulanamadı" derse aynı VLM'e, aday cevabı GÖSTERMEDEN, iki bağımsız
okuma yaptırılır:
  1. orijinal görsel + farklı ifade edilmiş soru,
  2. soruyla ilgili bölgenin kırpılıp büyütülmüş hali (bölgeyi verifiers/locate.py bulur; bulunamazsa ya da bölge
     görselin çoğunu kaplıyorsa kontrastı artırılmış tüm görsel) + ikinci bir ifade.
Karar:
  - iki okuma birbiriyle tutarlı ve adayla aynı      -> onay
  - iki okuma birbiriyle tutarlı ama adaydan farklı  -> ret + öneri (okunan cevap)
  - okumalar tutarsız / okunamadı                     -> doğrulanamadı (bağımsız verifier'ın gerekçesiyle)
Kararlar evidence["source"] = "second_look" ile işaretlenir; eval.verifier_stats bunları ayrı raporlar.

BAĞIMSIZ DEĞİLDİR: okumaları planner/taslakla AYNI model yapar. Taslak zaten aynı modelin araçsız bakışı
olduğundan, second look'un onayı büyük ölçüde modelin kendisiyle tutarlılığını ölçer; ret ise yalnızca farklı bakış
açısının (kırpma/büyütme, farklı ifade) modelin fikrini tutarlı biçimde değiştirdiği durumlarda çıkar. Bu yüzden
ayrı bir ablation kolu (agent_verif2_strict) olarak ölçülür, varsayılan sistemin parçası değildir.
"""
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from common.types import Item, Verifier, VerifyResult
from verifiers.base import is_unverifiable, normalize_answer, verifier_config, verifier_llm

log = logging.getLogger(__name__)

SYSTEM = ("You answer a question about an image after looking at it carefully. You have no tools. Never refuse: "
          "always give your single best answer. Reply with ONLY one JSON object: {\"answer\": \"<answer>\"}.")

PROMPTS = (
    "Look at the whole image carefully.\n\n{question}\n\n{fmt}",
    "This is a close-up of the part of the image that matters for the task below. Read it again carefully, "
    "detail by detail.\n\nTask: {question}\n\n{fmt}",
)
WHAT = {"ocr": "text", "counting": "objects that must be counted", "chart": "chart elements (bars, labels, legend)"}
MAX_REGION_FRAC = 0.6  # bundan büyük "bölge" bir yer göstermez: tüm görsel + kontrast kullanılır


def _fmt(item: Item) -> str:
    if (item.meta or {}).get("options"):
        return "The answer must be ONE option letter."
    return "The answer must be exactly the requested text or number, no explanation."


def _closeup(image: np.ndarray, box: Optional[list], max_side: int) -> tuple[np.ndarray, str]:
    """Bölge kırpımı (2x'e kadar büyütülmüş) ya da bölge yoksa CLAHE'li tüm görsel."""
    H, W = image.shape[:2]
    if box is not None and (box[2] - box[0]) * (box[3] - box[1]) <= MAX_REGION_FRAC * W * H:
        crop = image[box[1]:box[3], box[0]:box[2]]
        h, w = crop.shape[:2]
        s = min(2.0, max_side / max(1, max(h, w)))
        if s > 1.0:
            crop = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_CUBIC)
        return crop, "region"
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), "full_clahe"


def canonical(answer: Optional[str], item: Item) -> Optional[str]:
    """Karşılaştırma biçimi: şıklı soruda harf, değilse normalize metin. Kullanılamaz cevap -> None."""
    from agent.planner import normalize_answer_format
    if answer is None:
        return None
    fixed, err = normalize_answer_format(str(answer), (item.meta or {}).get("options"))
    if err or fixed is None:
        return None
    if (item.meta or {}).get("options"):
        return fixed
    n = normalize_answer(fixed)
    return n or None


def second_look(item: Item, image: np.ndarray, candidate: str, llm, base: VerifyResult) -> tuple[VerifyResult, dict]:
    """-> (karar, kanıt). Hata fırlatmaz: LLM hatasında doğrulanamadı döner."""
    from common.dataset import format_question
    from verifiers.locate import locate_region

    info: dict = {"readings": []}
    question = format_question(item)
    try:
        box, loc = locate_region(llm, image, item.question, what=WHAT.get(item.category, "relevant part"),
                                 tag=f"verifier_second_look_region:{item.id}")
        info["region"] = box
        info["region_info"] = {k: v for k, v in loc.items() if k in ("coord_frame", "error", "sent_size")}
        max_side = int(getattr(llm, "max_image_side", 1568) or 1568)
        close, kind = _closeup(image, box, max_side)
        info["closeup"] = kind
        for k, (img, tmpl) in enumerate(((image, PROMPTS[0]), (close, PROMPTS[1]))):
            obj, _ = llm.chat_json(tmpl.format(question=question, fmt=_fmt(item)), images=[img], system=SYSTEM,
                                   max_tokens=400, tag=f"verifier_second_look_read{k + 1}:{item.id}")
            raw = obj.get("answer") if isinstance(obj, dict) else None
            info["readings"].append({"raw": raw, "canonical": canonical(raw, item)})
    except Exception as e:  # noqa: BLE001 - second look başarısızsa bağımsız verifier'ın kararı kalır
        info["error"] = f"{type(e).__name__}: {e}"
        return base, info
    r1, r2 = (r["canonical"] for r in info["readings"])
    cand = canonical(candidate, item)
    ev = {"source": "second_look", "second_look": info, "independent_reason": base.reason,
          "independent_evidence": base.evidence}
    if r1 is None or r2 is None or r1 != r2:
        info["decision"] = "inconsistent"
        return base, info
    if cand is not None and r1 == cand:
        info["decision"] = "accept"
        return VerifyResult(ok=True, reason=f"second look (same VLM, not independent): two fresh readings without "
                                            f"seeing the candidate both give {r1!r}", evidence=ev), info
    info["decision"] = "reject"
    sug = info["readings"][0]["raw"]
    sug = str(sug).strip() if sug is not None else None
    if (item.meta or {}).get("options"):
        sug = r1
    return VerifyResult(ok=False, reason=f"second look (same VLM, not independent): two fresh readings without "
                                         f"seeing the candidate both give {r1!r}, not {candidate!r}",
                        evidence=ev, suggested_answer=sug), info


class SecondLookVerifier(Verifier):
    """Bir kategorinin verifier'ını sarar: bağımsız karar "doğrulanamadı" ise second look dener."""

    def __init__(self, base: Optional[Verifier] = None, llm=None):
        # base=None: registry'nin otomatik keşfi bu sarmalayıcıyı (category "") kategori verifier'ı saymaz
        self.base = base
        self.category = base.category if base is not None else ""
        self._llm = llm

    def _get_llm(self):
        if self._llm is None:
            self._llm = verifier_llm()
        return self._llm

    def verify(self, item: Item, image: np.ndarray, candidate: str, trace: list) -> VerifyResult:
        vr = self.base.verify(item, image, candidate, trace)
        if not is_unverifiable(vr):
            return vr
        out, info = second_look(item, image, candidate, self._get_llm(), vr)
        if out is vr:  # karar çıkmadı: bağımsız verifier'ın "doğrulanamadı"sı, second look denemesi kanıtta
            ev = dict(vr.evidence or {})
            ev["second_look"] = info
            return VerifyResult(ok=False, reason=vr.reason + f" | second look: {info.get('decision') or 'error'}",
                                evidence=ev, suggested_answer=vr.suggested_answer)
        return out


def enabled() -> bool:
    return bool(verifier_config().get("second_look"))
