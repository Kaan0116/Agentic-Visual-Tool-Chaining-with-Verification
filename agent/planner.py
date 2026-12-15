"""Planner: her adımda bir sonraki eylemi (araç çağrısı veya cevap) seçen VLM.

Çıktı sözleşmesi (katı JSON):
  {"thought": str, "action": "call_tool"|"answer", "tool": str, "params": {...},
   "source": "working"|"original" (opsiyonel), "answer": str}

Geçersiz çıktı (bozuk JSON, bilinmeyen araç, hatalı parametre) -> hata planner'a
geri bildirilip BİR kez daha sorulur; yine geçersizse Decision(valid=False) döner.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from common.dataset import format_question
from common.llm import LLM, JSONParseError
from common.types import Item, Step
from tools import _frame

PROMPTS_DIR = Path(__file__).parent / "prompts"
# Şık harfi: "B", "(b)", "B.", "B) 12", "Answer: B" (verifiers.base._LETTER ile aynı mantık)
_LETTER = re.compile(r"^\s*(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is)?\s*[:：]?\s*)?"
                     r"[\(\[]?\s*([A-Da-d])\s*(?:$|[\)\]\.:].*)", re.S | re.I)
# "Cevap veremem" kalıpları: küçük VLM'ler metni bulamayınca tahmin yerine bunu yazıyor
_REFUSAL = re.compile(r"\b(cannot|can't|can not|unable to|not (?:possible|visible|clear|legible|readable|"
                      r"provided|available|shown|determin\w*)|does(?:n't| not) (?:provide|show|contain|include)|"
                      r"no (?:information|text|visible)|insufficient|unknown|not enough)\b", re.I)


def normalize_answer_format(answer: str, options: Optional[dict]) -> tuple[Optional[str], str]:
    """-> (düzeltilmiş cevap, hata). Şıklı soruda şık harfine indirger; serbest metinde 'bilinmiyor'u reddeder."""
    a = (answer or "").strip()
    if options:
        m = _LETTER.match(a)
        if m and m.group(1).upper() in options:
            return m.group(1).upper(), ""
        for k, v in options.items():  # harf yerine şıkkın metni yazılmışsa ("12.8")
            if a.strip(" .").lower() == str(v).strip().lower():
                return k, ""
        return None, (f"multiple-choice: 'answer' must be one option letter ({', '.join(options)}), got {a[:60]!r}. "
                      f"If unsure, pick the most likely option.")
    if _REFUSAL.search(a) and len(a.split()) >= 4:  # kısa OCR cevapları ("UNKNOWN") cümle değil
        return None, ("do not refuse: give your single best reading of the requested text/number, even if "
                      "uncertain. If it is hard to read, use tools first (crop the region, resize 2-3x, enhance, "
                      "rotate/flip), then answer.")
    return a, ""
ValidateFn = Callable[[str, dict], tuple[list, dict]]  # (tool, params) -> (errors, coerced params)


@dataclass
class Decision:
    thought: str = ""
    action: str = ""
    tool: str = ""
    params: dict = field(default_factory=dict)
    answer: str = ""
    source: str = "working"
    valid: bool = True
    error: str = ""
    raw: Optional[dict | str] = None
    n_attempts: int = 1


def render(template: str, **kw) -> str:
    for k, v in kw.items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


def load_prompts(prompts_dir: Path = PROMPTS_DIR) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in Path(prompts_dir).glob("*.md")}


def _is_unverifiable(v) -> bool:
    return (not v.ok) and bool((v.evidence or {}).get("unverifiable") or str(v.reason).startswith("VERIFIER HATASI"))


def _verdict(v) -> str:
    """Planner'a gösterilen verifier kararı. "Doğrulanamadı" bir RET değildir ve gerekçesi gösterilmez:
    v4 dev'de bu kararlar "REJECTED - unverifiable: ... point to option C" diye gösteriliyordu; planner doğru
    taslağı reddedilmiş sanıp güvenilmez ipucuna göre değiştiriyordu (verifier'lı free kol -11 pp)."""
    if v.ok:
        return f"ACCEPTED - {v.reason}"
    if _is_unverifiable(v):
        return "NOT CHECKED - the verifier could not check this answer (this is NOT evidence against it)"
    return f"REJECTED - {v.reason}"


def _truncate(s: str, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n] + f" …[+{len(s) - n} karakter]"


class Planner:
    def __init__(self, llm: LLM, prompts_dir: Path = PROMPTS_DIR, max_obs_chars: int = 800,
                 max_tokens: Optional[int] = None, show_step_budget: bool = False, coord_frame: str = _frame.PIXEL,
                 max_image_side: Optional[int] = None):
        self.llm = llm
        self.coord_frame = _frame.check_mode(coord_frame)
        self.max_image_side = max_image_side  # SEEN: listelenen boyutlar modelin gördüğü boyutlardır
        # show_step_budget=False: ara adımlarda "Step i of N" yerine "Step i" yazılır. Böylece farklı N'li
        # koşuların (ablation) son adıma kadarki prompt'ları birebir aynı olur ve disk önbelleğini paylaşır.
        self.show_step_budget = show_step_budget
        self.prompts = load_prompts(prompts_dir)
        # pixel modunda metin v3'tekiyle birebir aynı (önbellek korunur)
        self.system_prompt = render(self.prompts["system"], coord_rule=_frame.coord_rule(self.coord_frame))
        self.max_obs_chars = max_obs_chars
        self.max_tokens = max_tokens

    # ------------------------------------------------------------ prompt
    def format_tools(self, tool_specs: Sequence[dict]) -> str:
        if not tool_specs:
            return "(no tools are available - answer directly)"
        lines = []
        for t in tool_specs:
            lines.append(f"- {t['name']}: {t.get('description', '')}\n"
                         f"  params_schema: {json.dumps(t.get('params_schema') or {}, ensure_ascii=False)}")
        return "\n".join(lines)

    def format_history(self, steps: Sequence[Step]) -> str:
        if not steps:
            return "(no steps yet)"
        out = []
        for s in steps:
            if s.tool == "draft":
                line = f"[0] DRAFT ANSWER (direct look, no tools): {s.params.get('answer', '')!r}"
                votes = s.params.get("votes")
                if votes and len(votes) > 1:
                    line += ("\n    independent direct looks DISAGREE: "
                             + ", ".join(f"{a!r} x{n}" for a, n in sorted(votes.items(), key=lambda kv: -kv[1]))
                             + " - check carefully with tools")
                elif votes:
                    line += f"\n    all {sum(votes.values())} independent direct looks agree"
                if s.verifier is not None:
                    v = s.verifier
                    line += "\n    verifier: " + _verdict(v)
                out.append(line)
                continue
            if s.tool == "answer":
                line = f"[{s.idx + 1}] thought: {s.thought}\n    ANSWER: {s.params.get('answer', '')!r}"
                if s.verifier is not None:
                    v = s.verifier
                    line += "\n    verifier: " + _verdict(v)
                    if v.suggested_answer and not _is_unverifiable(v):
                        line += f" (suggested: {v.suggested_answer!r})"
                if s.observation_text:
                    line += f"\n    note: {_truncate(s.observation_text, self.max_obs_chars)}"
            else:
                line = (f"[{s.idx + 1}] thought: {s.thought}\n    action: {s.tool}"
                        f"({json.dumps(s.params, ensure_ascii=False)})\n"
                        f"    observation: {_truncate(s.observation_text, self.max_obs_chars)}")
                if s.data.get("_display_only") and (s.image_path or s.data.get("_image_shape")):
                    line += "\n    (this step produced an annotated view only; the working image is unchanged)"
                elif s.image_path or s.data.get("_produced_image"):
                    line += "\n    (this step produced a new working image)"
            out.append(line)
        return "\n".join(out)

    def build_prompt(self, item: Item, original: np.ndarray, working: Optional[np.ndarray],
                     steps: Sequence[Step], tool_specs: Sequence[dict], feedback: Sequence[str],
                     step_no: int, max_steps: int, final_step: bool,
                     display: Optional[np.ndarray] = None) -> str:
        def size(img: np.ndarray) -> str:
            h, w = img.shape[:2]
            if self.coord_frame == _frame.SEEN:
                fr = _frame.Frame(_frame.SEEN, w, h, self.max_image_side)
                sw, sh = fr.seen_size
                return f"shown to you at {sw}x{sh} px" + (f" (full resolution {w}x{h})" if fr.converted else "")
            return f"size {w}x{h} px"

        images = f"Image 1 = ORIGINAL image, {size(original)}."
        if display is not None:
            target = (f"the current working image ({size(working)}, the input of that tool)" if working is not None
                      else "the original image")
            images += (f"\nImage 2 = ANNOTATED result of the last analysis tool, for viewing only, {size(display)}. "
                       f"Tools still run on {target}, not on this annotation.")
        elif working is not None:
            images += f"\nImage 2 = current WORKING image (tools run on it by default), {size(working)}."
        else:
            images += "\nNo working image yet: tools run on the original image."
        if self.coord_frame == _frame.NORM:
            images += ("\nTool coordinates are 0-1000 relative to the image the tool runs on (not pixels); "
                       "areas are in pixels.")
        return render(
            self.prompts["step"],
            question=format_question(item), images=images,
            tools=self.format_tools(tool_specs) if not final_step else "(tools disabled on the last step)",
            history=self.format_history(steps),
            feedback="\n".join(f"- {f}" for f in feedback) if feedback else "(none)",
            final_note=self.prompts.get("final_step", "") if final_step else "",
            step_label=(f"Step {step_no} of {max_steps}." if (self.show_step_budget or final_step)
                        else f"Step {step_no}."),
            step_no=step_no, max_steps=max_steps)

    # ------------------------------------------------------------ decide
    def decide(self, item: Item, original: np.ndarray, working: Optional[np.ndarray],
               steps: Sequence[Step], tool_specs: Sequence[dict], validate: ValidateFn,
               feedback: Sequence[str] = (), step_no: int = 1, max_steps: int = 1,
               final_step: bool = False, display: Optional[np.ndarray] = None) -> Decision:
        """LLMError yukarı fırlatılır (loop yakalar). display: son analiz aracının ek açıklamalı görseli
        (yalnız gösterim); verilirse Image 2 odur, araçlar yine `working` (yoksa orijinal) üzerinde çalışır."""
        base_prompt = self.build_prompt(item, original, working, steps, tool_specs, feedback,
                                        step_no, max_steps, final_step, display=display)
        second = display if display is not None else working
        images = [original] + ([second] if second is not None else [])
        tool_names = {t["name"] for t in tool_specs}
        prompt, d = base_prompt, Decision()
        for attempt in (1, 2):
            try:
                obj, _ = self.llm.chat_json(prompt, images=images, system=self.system_prompt,
                                            max_tokens=self.max_tokens, tag=f"planner:{item.id}:s{step_no}")
                d = self._validate(obj, tool_names, validate, final_step, (item.meta or {}).get("options"))
            except JSONParseError as e:
                d = Decision(valid=False, error=f"geçerli JSON değil: {e}", raw=None)
            d.n_attempts = attempt
            if d.valid:
                return d
            raw = json.dumps(d.raw, ensure_ascii=False)[:600] if d.raw is not None else "(unparseable)"
            prompt = base_prompt + render(self.prompts["invalid"], error=d.error, raw=raw)
        return d

    @staticmethod
    def _validate(obj: dict, tool_names: set, validate: ValidateFn, final_step: bool,
                  options: Optional[dict] = None) -> Decision:
        d = Decision(raw=obj, thought=str(obj.get("thought", "") or ""))
        action = str(obj.get("action", "")).strip()
        tool_field = str(obj.get("tool", "") or "").strip()
        if action in tool_names and tool_field in ("", action):
            # Küçük modeller (yerel Qwen) sık sık {"action": "<araç adı>"} yazıyor. Niyet açık: araç çağrısı say.
            # Yeniden sormak adımı iki LLM çağrısına çıkarıyor, iki kez olunca adım boşa gidiyordu.
            obj = {**obj, "action": "call_tool", "tool": action}
            action = "call_tool"
        d.action = action
        src = str(obj.get("source") or "working").strip().lower()
        if src not in ("working", "original"):
            return _invalid(d, f"'source' 'working' veya 'original' olmalı, gelen {src!r}")
        d.source = src
        if action == "answer":
            ans = obj.get("answer")
            if ans is None or str(ans).strip() == "":
                return _invalid(d, "action 'answer' ama 'answer' alanı boş")
            fixed, err = normalize_answer_format(str(ans), options)
            if err:
                return _invalid(d, err)
            d.answer = fixed
            return d
        if action == "call_tool":
            if final_step:
                return _invalid(d, "bu son adım: araç çağrılamaz, action 'answer' olmalı")
            tool = str(obj.get("tool", "") or "").strip()
            if tool not in tool_names:
                return _invalid(d, f"bilinmeyen araç {tool!r}; geçerli araçlar: {sorted(tool_names)}")
            params = obj.get("params") or {}
            errors, coerced = validate(tool, params)
            if errors:
                return _invalid(d, f"'{tool}' parametre hataları: " + "; ".join(errors), tool=tool, params=params)
            d.tool, d.params = tool, coerced
            return d
        return _invalid(d, f"'action' 'call_tool' veya 'answer' olmalı, gelen {action!r}")


def _invalid(d: Decision, msg: str, tool: str = "", params: Optional[dict] = None) -> Decision:
    d.valid, d.error = False, msg
    d.tool = tool or d.tool
    d.params = params if params is not None else d.params
    return d
