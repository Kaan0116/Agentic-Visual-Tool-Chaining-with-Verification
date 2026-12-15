"""Tek seferlik VLM baseline'ı: görsel + soru -> tek çağrı -> kısa final cevap.

Adillik (AID401 planı, Kişi B madde 2):
  - Ajanla aynı model ve aynı sarmalayıcı (common/llm.py, config.yaml llm: bölümü; effort dahil).
  - Soru metni ajanla birebir aynı (common.dataset.format_question: şıklar + "Answer with the option
    letter only").
  - Cevap biçimi kuralı planner sistem promptundakiyle aynı cümle.
  - Ajanın planner'ı her adımda kısa bir "thought" yazıyor. Baseline da config baseline.reasoning=true
    iken cevaptan önce kısa bir gerekçe yazar ("adım adım düşün" farkı olmasın). false: yalnızca cevap.
  - Araç yok, verifier yok, tek görsel (orijinal).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np

from common.config import load_config
from common.dataset import format_question
from common.images import load_image
from common.llm import LLM, JSONParseError, LLMResponse, parse_json
from common.types import Item

PROMPTS_DIR = Path(__file__).parent / "prompts"


def _prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def baseline_settings(config: Optional[dict] = None) -> dict:
    cfg = config if config is not None else load_config()
    b = cfg.get("baseline") or {}
    return {"reasoning": bool(b.get("reasoning", True)), "max_tokens": b.get("max_tokens"),
            "fallback": bool(b.get("fallback", True)), "fallback_max_tokens": int(b.get("fallback_max_tokens", 32))}


_ANSWER_FIELD = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _short_answer(text: str) -> str:
    """Kısa ikinci çağrının cevabı: ilk dolu satır, tırnak/JSON/önek temizlenmiş."""
    t = (text or "").strip()
    m = _ANSWER_FIELD.search(t)
    if m:
        return m.group(1).strip()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    a = lines[0] if lines else ""
    a = re.sub(r"^(final\s+)?answer\s*[:：]\s*", "", a, flags=re.I)
    return a.strip().strip('"').strip("'").strip()


def answer_full(item: Item, image: Optional[np.ndarray] = None, llm: Optional[LLM] = None,
                reasoning: Optional[bool] = None, config: Optional[dict] = None) -> tuple[str, str, LLMResponse]:
    """-> (final cevap, gerekçe, son LLMResponse). LLMError yukarı fırlatılır."""
    cfg = config if config is not None else load_config()
    st = baseline_settings(cfg)
    reasoning = st["reasoning"] if reasoning is None else reasoning
    llm = llm or LLM(cfg)
    img = image if image is not None else load_image(item.image_path)
    question = format_question(item)
    tag = f"baseline:{item.id}"
    if reasoning:
        prompt = _prompt("user_reasoning").replace("{{question}}", question)
        # Tek çağrı: chat_json'un yeniden sorması baseline'a ajanın sahip olmadığı ek şans/maliyet getirirdi.
        # json_mode: Ollama'da llm.ollama.json_mode açıkken format=json (planner'ın chat_json'u ile aynı koşul)
        r = llm.chat(prompt, images=[img], system=_prompt("system"), max_tokens=st["max_tokens"], tag=tag,
                     json_mode=True)
        try:
            obj = parse_json(r.text)
        except JSONParseError:
            obj = None
        if isinstance(obj, dict) and obj.get("answer") is not None:
            return str(obj["answer"]).strip(), str(obj.get("thought", "")).strip(), r
        # JSON eksik/kesik ama "answer" alanı yazılmışsa onu al
        m = _ANSWER_FIELD.search(r.text or "")
        if m and m.group(1).strip():
            return m.group(1).strip(), "(JSON eksik; answer alanı okundu)", r
        # Gerekçe kesildi (model şıklar arasında tartışıp token sınırına kadar yazıyor; test bölmesinde
        # 164 sorunun 20'si böyle okunamıyordu). Görsel + soru ile kısa ikinci çağrı: yalnızca final cevap.
        # Baseline ve taslak aynı fonksiyonu kullandığı için iki tarafa da aynı şekilde uygulanır.
        # Yalnızca JSON başlayıp bitmediyse ya da cevap boşsa; düz metin cevap eskisi gibi son satırdan okunur.
        txt = (r.text or "").strip()
        if st["fallback"] and (not txt or txt.lstrip("`json \n").startswith("{")):
            fb = _prompt("user_fallback").replace("{{question}}", question)
            r2 = llm.chat(fb, images=[img], system=_prompt("system"), max_tokens=st["fallback_max_tokens"],
                          tag=f"{tag}#fallback")
            return _short_answer(r2.text), "(gerekçe kesildi; kısa ikinci çağrı)", r2
        lines = [ln.strip() for ln in r.text.strip().splitlines() if ln.strip()]
        return (lines[-1] if lines else ""), "(JSON alınamadı)", r
    prompt = _prompt("user_direct").replace("{{question}}", question)
    r = llm.chat(prompt, images=[img], system=_prompt("system"), max_tokens=st["max_tokens"], tag=tag)
    return r.text.strip(), "", r


def answer(item: Item, image: Optional[np.ndarray] = None, llm: Optional[LLM] = None, **kw) -> str:
    """Demo ve diğer modüller için kısa yol: yalnızca final cevap."""
    return answer_full(item, image=image, llm=llm, **kw)[0]
