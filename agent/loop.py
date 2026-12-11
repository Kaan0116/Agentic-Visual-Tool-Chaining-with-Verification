"""Ajan döngüsü: planner -> araç -> gözlem -> ... -> aday cevap -> verifier.

Durma kuralları:
  - verifier aday cevabı onaylarsa                       -> stopped_by="verified"
  - verifier "doğrulanamadı" derse (ok=False ve
    evidence["unverifiable"]=True) aday kabul edilir      -> stopped_by="unverifiable"
  - verifier kapalıysa (use_verifier=False) veya kategori
    için verifier yoksa planner'ın ilk cevabı             -> stopped_by="planner_stop"
  - max_steps planner adımı dolarsa son aday             -> stopped_by="max_steps"
  - LLM çağrısı kalıcı olarak başarısız olursa           -> stopped_by="error"

agent.min_tool_calls = k > 0 ise planner en az k başarılı araç çağrısı yapmadan verdiği cevap reddedilir
(adım "premature_answer" olarak sayılır, verifier'a gitmez). Son adımda bu kural uygulanmaz.

Önce-bak-sonra-doğrula (agent.draft_first, varsayılan açık; v3):
  0. Taslak: model görsele araçsız bir kez bakıp cevap verir (baseline ile BİREBİR aynı çağrı; önbellek
     paylaşılır). Taslak hemen verifier'a gider: onaylanırsa durulur (stopped_by="verified").
  1. Planner, taslağı araçlarla kontrol eder (en az min_tool_calls araç), sonra cevap verir.
  2. Değişiklik kapısı (agent.change_policy="verifier"): planner'ın cevabı taslaktan farklıysa ve verifier
     bu yeni cevabı onaylamadıysa (ve taslağı reddetmediyse) taslak korunur -> stopped_by="kept_draft".
     Gerekçe (v2 dev koşusu): klasik CV araçları doğal fotoğraflarda yanlış sayılar üretiyor, planner bunlara
     takılıp doğru ilk izlenimini bozuyordu (ajan %23.9 < baseline %38.0). "free" = eski davranış.
  3. Güvenlik ağı: döngü geçerli bir cevap üretmeden biterse taslak kullanılır.
  Verifier kapalıyken (ablation) kapı yoktur: planner'ın cevabı aynen kabul edilir.

Bir "adım" = bir planner kararı (araç çağrısı ya da cevap). Son adımda araçlar
kapatılır ve planner cevap vermeye zorlanır, böylece max_steps'te de bir aday olur.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import time
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

import numpy as np

from agent.executor import ToolExecutor
from agent.planner import Planner
from agent.trace import TraceWriter, new_run_id
from common.config import load_config
from common.images import load_image
from common.llm import LLM, LLMError, track_usage
from common.types import Item, Result, Step, Verifier, VerifyResult

log = logging.getLogger(__name__)
VerifierLookup = Callable[[str], Optional[Verifier]]


@dataclass
class AgentEvent:
    """iter_run'ın ürettiği olaylar (demo canlı gösterim için)."""
    kind: str  # "step" | "result"
    step: Optional[Step] = None
    image: Optional[np.ndarray] = None  # bu adımda üretilen görsel
    result: Optional[Result] = None


def _default_verifier_lookup(category: str) -> Optional[Verifier]:
    from verifiers.registry import get_verifier
    return get_verifier(category)


def _box_frame_fix(params: dict, working: np.ndarray, original: np.ndarray) -> bool:
    """Planner kırpılmış çalışma görselinde ORİJİNAL görselin koordinatlarını kullanmış mı?
    Kutu (x1,y1,x2,y2) çalışma görselinin dışına taşıyor ama orijinalin içine sığıyorsa True."""
    try:
        x1, y1, x2, y2 = (float(params[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return False
    wh, ww = working.shape[:2]
    oh, ow = original.shape[:2]
    lo_x, hi_x, lo_y, hi_y = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
    exceeds_working = hi_x > ww + 2 or hi_y > wh + 2
    fits_original = lo_x >= 0 and lo_y >= 0 and hi_x <= ow + 2 and hi_y <= oh + 2
    return exceeds_working and fits_original


def _obs_text(text: str, data: dict) -> str:
    shown = {k: v for k, v in (data or {}).items() if not k.startswith("_")}
    if not shown:
        return text
    s = json.dumps(shown, ensure_ascii=False, default=str)
    return f"{text}\ndata: {s[:600]}"


class Agent:
    def __init__(self, llm: Optional[LLM] = None, executor: Optional[ToolExecutor] = None,
                 verifier_lookup: Optional[VerifierLookup] = None, config: Optional[dict] = None,
                 run_id: Optional[str] = None, save_trace: bool = True):
        self.config = config if config is not None else load_config()
        acfg = self.config.get("agent") or {}
        self.llm = llm or LLM(self.config)
        self.executor = executor or ToolExecutor(timeout_s=acfg.get("tool_timeout_s", 20))
        self.verifier_lookup = verifier_lookup or _default_verifier_lookup
        self.planner = Planner(self.llm, max_obs_chars=acfg.get("max_obs_chars", 800),
                               max_tokens=acfg.get("planner_max_tokens"),
                               show_step_budget=bool(acfg.get("show_step_budget", False)))
        self.default_max_steps = int(acfg.get("max_steps", 6))
        self.send_working_image = bool(acfg.get("send_working_image", True))
        self.max_repeats = int(acfg.get("max_repeats", 2))
        self.min_tool_calls = int(acfg.get("min_tool_calls", 0) or 0)
        self.auto_original_frame = bool(acfg.get("auto_original_frame", True))
        self.draft_first = bool(acfg.get("draft_first", False))  # config.yaml'da açık
        self.change_policy = str(acfg.get("change_policy", "verifier"))
        self._warned: set[str] = set()
        self.writer = TraceWriter(run_id or new_run_id(), acfg.get("runs_dir", "runs")) if save_trace else None
        if self.writer:
            self.writer.write_config(self.config)

    # ------------------------------------------------------------------
    def run(self, item: Item, max_steps: Optional[int] = None, use_verifier: bool = True,
            image: Optional[np.ndarray] = None, min_tool_calls: Optional[int] = None) -> Result:
        result = None
        for ev in self.iter_run(item, max_steps, use_verifier, image, min_tool_calls):
            if ev.kind == "result":
                result = ev.result
        return result

    def _draft(self, hidden: Item, original: np.ndarray, steps: list) -> Iterator[AgentEvent]:
        """Araçsız ilk bakış (baseline ile aynı çağrı). Taslak cevabı döndürür (generator return), yoksa None."""
        from agent.planner import normalize_answer_format
        from baseline.baseline import answer_full
        try:
            ans, thought, _ = answer_full(hidden, image=original, llm=self.llm, config=self.config)
        except LLMError as e:
            log.warning("taslak alınamadı (%s): %s", hidden.id, e)
            return None
        fixed, err = normalize_answer_format(ans, (hidden.meta or {}).get("options"))
        draft = fixed if not err else None
        step = Step(-1, thought, "draft", {"answer": ans if draft is None else draft},
                    "direct look at the image, no tools" + ("" if draft else f"; unusable draft: {err}"),
                    error=None if draft else "invalid_draft")
        steps.append(step)
        yield AgentEvent("step", step)
        return draft

    @staticmethod
    def _safe_verify(verifier, hidden, original, cand, steps, item_id) -> VerifyResult:
        try:
            return verifier.verify(hidden, original, cand, list(steps))
        except Exception as e:  # noqa: BLE001
            log.exception("Verifier hatası (%s)", item_id)
            return VerifyResult(ok=False, reason=f"VERIFIER HATASI: {type(e).__name__}: {e}")

    def iter_run(self, item: Item, max_steps: Optional[int] = None, use_verifier: bool = True,
                 image: Optional[np.ndarray] = None, min_tool_calls: Optional[int] = None) -> Iterator[AgentEvent]:
        max_steps = max(1, int(max_steps or self.default_max_steps))
        min_tools = self.min_tool_calls if min_tool_calls is None else max(0, int(min_tool_calls))
        t_start = time.perf_counter()
        original = image if image is not None else load_image(item.image_path)
        hidden = dataclasses.replace(item, answer="")  # gold cevap planner/verifier'a gitmez
        verifier = self.verifier_lookup(item.category) if use_verifier else None
        if use_verifier and verifier is None and item.category not in self._warned:
            self._warned.add(item.category)
            log.warning("'%s' kategorisi için verifier yok; verifier'sız devam ediliyor", item.category)

        steps: list[Step] = []
        feedback: list[str] = []
        working, version = original, 0  # version: çalışma görselinin sürümü (0 = orijinal)
        seen: dict[tuple, int] = {}  # (tool, params, input version) -> adım no
        rejected: set[str] = set()
        candidate: Optional[str] = None
        n_repeats = 0
        stopped_by = "max_steps"

        draft: Optional[str] = None
        accepted: set[str] = set()
        max_steps_cfg = max_steps
        with track_usage() as usage:
            if self.draft_first:
                draft = yield from self._draft(hidden, original, steps)
            if draft is not None:
                candidate = draft
                vr = self._safe_verify(verifier, hidden, original, draft, steps, item.id) if verifier else None
                steps[-1].verifier = vr
                if vr is not None and vr.ok:
                    accepted.add(draft)
                    stopped_by = "verified"
                    max_steps = 0  # döngüye girme
                elif vr is not None and not (vr.evidence or {}).get("unverifiable") and not vr.reason.startswith(
                        "VERIFIER HATASI"):
                    rejected.add(draft)
                    fb = f"Your draft answer {draft!r} was REJECTED by the verifier: {vr.reason}"
                    if vr.suggested_answer:
                        fb += f" Verifier's suggested answer: {vr.suggested_answer!r}."
                    feedback.append(fb)
                else:
                    feedback.append(
                        f"Your DRAFT answer from a direct look (no tools) is {draft!r}. Your job now is to CHECK it "
                        f"with tools. Keep the draft unless the tools give clear, consistent evidence against it; "
                        f"classical CV counts and areas are often wrong on natural photos. Then answer.")
            for i in range(max_steps):
                final_step = i == max_steps - 1
                specs = self.executor.specs()
                try:
                    d = self.planner.decide(
                        hidden, original,
                        working if (self.send_working_image and version != 0) else None,
                        steps, specs, self.executor.validate, feedback,
                        step_no=i + 1, max_steps=max_steps, final_step=final_step)
                except LLMError as e:
                    step = Step(i, "", "error", {}, f"HATA: LLM çağrısı başarısız: {e}", error="llm_error")
                    steps.append(step)
                    yield AgentEvent("step", step)
                    stopped_by = "error"
                    break

                # --- geçersiz planner çıktısı: adım "hatalı" sayılır, devam
                if not d.valid:
                    step = Step(i, d.thought, "invalid", {"tool": d.tool, "params": d.params},
                                f"HATA: geçersiz planner çıktısı (2 deneme): {d.error}",
                                data={"raw": d.raw}, error="invalid")
                    steps.append(step)
                    yield AgentEvent("step", step)
                    continue

                # --- araç çağrısı
                if d.action == "call_tool":
                    in_version = 0 if d.source == "original" else version
                    key = (d.tool, json.dumps(d.params, sort_keys=True, default=str), in_version)
                    params = dict(d.params)
                    if d.source == "original":
                        params["source"] = "original"  # trace'te görünsün
                    if key in seen:
                        n_repeats += 1
                        msg = (f"UYARI: '{d.tool}' aynı parametrelerle aynı görsel üzerinde adım "
                               f"{seen[key] + 1}'de zaten çağrıldı; araç tekrar çalıştırılmadı. "
                               f"Farklı bir araç/parametre dene veya cevap ver.")
                        step = Step(i, d.thought, d.tool, params, msg, error="repeat")
                        if n_repeats >= self.max_repeats:
                            feedback.append("You keep repeating identical tool calls. "
                                            "Use a different tool/parameters or answer now.")
                        steps.append(step)
                        yield AgentEvent("step", step)
                        continue
                    seen[key] = i
                    note = ""
                    if (d.source != "original" and version != 0 and self.auto_original_frame
                            and _box_frame_fix(d.params, working, original)):
                        # Küçük VLM'lerin sık hatası: crop'tan sonra orijinal görselin koordinatlarını vermek
                        d.source = "original"
                        params["source"] = "original"
                        wh, ww = working.shape[:2]
                        note = (f"NOTE: the box exceeds the {ww}x{wh} working image but fits the original, so the "
                                f"tool was run on the ORIGINAL image. Use working-image pixels, or set "
                                f"\"source\": \"original\" explicitly. ")
                    obs = self.executor.execute(d.tool, d.params, original if d.source == "original" else working)
                    if note:
                        obs.text = note + obs.text
                        obs.data = {**(obs.data or {}), "_auto_original": True}
                    step = Step(i, d.thought, d.tool, params, _obs_text(obs.text, obs.data),
                                data=dict(obs.data or {}),
                                error="tool_error" if obs.text.startswith("HATA") else None)
                    if obs.image is not None:
                        working, version = obs.image, version + 1
                        step.data["_produced_image"] = True
                        step.data["_image_shape"] = list(obs.image.shape)
                        if self.writer:
                            step.image_path = self.writer.save_step_image(item.id, i, obs.image)
                    steps.append(step)
                    yield AgentEvent("step", step, image=obs.image)
                    continue

                # --- cevap
                cand = d.answer
                n_tools_ok = sum(1 for s in steps if s.tool not in ("answer", "invalid", "error", "draft") and not s.error)
                if n_tools_ok < min_tools and not final_step:
                    # Araç kullanmadan erken cevap: aday sayılmaz (verifier'a gitmez), planner'a geri bildirim
                    step = Step(i, d.thought, "answer", {"answer": cand},
                                f"UYARI: en az {min_tools} araç çağrısı yapılmadan cevap verildi; kabul edilmedi.",
                                error="premature_answer")
                    feedback.append(f"You answered {cand!r} without using any tool. Use at least {min_tools} "
                                    f"tool(s) to check the image before answering.")
                    candidate = candidate or cand  # max_steps'te hiç aday kalmazsa bu kullanılır
                    steps.append(step)
                    yield AgentEvent("step", step)
                    continue
                candidate = cand
                step = Step(i, d.thought, "answer", {"answer": cand}, "")
                if verifier is None:
                    steps.append(step)
                    yield AgentEvent("step", step)
                    stopped_by = "planner_stop"
                    break
                if cand in rejected:
                    step.observation_text = ("UYARI: bu cevap verifier tarafından zaten reddedildi; "
                                             "tekrar doğrulanmadı.")
                    step.error = "repeat_answer"
                    feedback.append(f"Answer {cand!r} was already rejected. Gather new evidence or change it.")
                    steps.append(step)
                    yield AgentEvent("step", step)
                    continue
                try:
                    vr = verifier.verify(hidden, original, cand, list(steps))
                except Exception as e:  # noqa: BLE001 - verifier çökerse cevabı kabul et, döngüyü kilitleme
                    log.exception("Verifier hatası (%s)", item.id)
                    step.verifier = VerifyResult(ok=False, reason=f"VERIFIER HATASI: {type(e).__name__}: {e}")
                    step.error = "verifier_error"
                    steps.append(step)
                    yield AgentEvent("step", step)
                    stopped_by = "planner_stop"
                    break
                step.verifier = vr
                steps.append(step)
                yield AgentEvent("step", step)
                if vr.ok:
                    accepted.add(cand)
                    stopped_by = "verified"
                    break
                if (vr.evidence or {}).get("unverifiable"):
                    # Verifier bu soruyu kontrol edemiyor (ör. desteklenmeyen grafik türü). Bu bir RET değil:
                    # verifier yokmuş gibi cevabı kabul et; ayrı etiket ablation/hata analizinde ayırt etsin.
                    stopped_by = "unverifiable"
                    break
                rejected.add(cand)
                fb = f"Your answer {cand!r} was REJECTED by the verifier: {vr.reason}"
                if vr.suggested_answer:
                    fb += f" Verifier's suggested answer: {vr.suggested_answer!r}."
                feedback.append(fb)

        # Değişiklik kapısı ve güvenlik ağı (yalnızca taslak varsa)
        final_from = "planner"
        if draft is not None:
            if not candidate:
                candidate, final_from = draft, "draft_fallback"
            elif (verifier is not None and self.change_policy == "verifier" and candidate != draft
                  and candidate not in accepted and draft not in rejected):
                candidate, final_from, stopped_by = draft, "kept_draft", "kept_draft"
            elif candidate == draft:
                final_from = "draft"
        result = Result(
            item_id=item.id, final_answer=candidate or "", steps=steps, n_calls=usage.n_calls,
            cost_usd=usage.cost_usd, stopped_by=stopped_by,
            meta={"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                  "elapsed_s": round(time.perf_counter() - t_start, 3), "model": self.llm.model,
                  "provider": self.llm.provider, "max_steps": max_steps_cfg, "use_verifier": use_verifier, "min_tool_calls": min_tools,
                  "draft": draft, "final_from": final_from, "change_policy": self.change_policy,
                  "verifier": type(verifier).__name__ if verifier else None,
                  "run_id": self.writer.run_id if self.writer else None})
        if self.writer:
            self.writer.write(item, result)
        yield AgentEvent("result", result=result)


def run(item: Item, max_steps: int = 6, use_verifier: bool = True, **agent_kwargs) -> Result:
    """Kısa yol: run(item, max_steps=N) -> Result. Çok item için Agent'ı bir kez kurup yeniden kullanın."""
    return Agent(**agent_kwargs).run(item, max_steps=max_steps, use_verifier=use_verifier)
