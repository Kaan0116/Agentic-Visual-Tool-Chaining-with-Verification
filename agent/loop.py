"""Ajan döngüsü: planner -> araç -> gözlem -> ... -> aday cevap -> verifier.

Durma kuralları:
  - verifier aday cevabı onaylarsa                       -> stopped_by="verified"
  - verifier "doğrulanamadı" derse (ok=False ve
    evidence["unverifiable"]=True) aday kabul edilir      -> stopped_by="unverifiable"
  - verifier kapalıysa (use_verifier=False) veya kategori
    için verifier yoksa planner'ın ilk cevabı             -> stopped_by="planner_stop"
  - max_steps planner adımı dolarsa son aday             -> stopped_by="max_steps"
  - LLM çağrısı kalıcı olarak başarısız olursa           -> stopped_by="error"
  - değişiklik kapısı taslağı geri getirdiyse            -> stopped_by="kept_draft"

agent.min_tool_calls = k > 0 ise planner en az k başarılı araç çağrısı yapmadan verdiği cevap reddedilir
(adım "premature_answer" olarak sayılır, verifier'a gitmez). Son adımda bu kural uygulanmaz.

Önce-bak-sonra-doğrula (agent.draft_first, varsayılan açık; v3):
  0. Taslak: model görsele araçsız bir kez bakıp cevap verir (baseline ile BİREBİR aynı çağrı; önbellek
     paylaşılır). Taslak hemen verifier'a gider.
     - Onaylanırsa ve agent.verify_draft_stop=true (varsayılan) ise araç çağrılmadan durulur
       (stopped_by="verified"). false ise planner yine en az min_tool_calls araçla kontrol eder; onaylı
       taslağı tekrar söylerse yeniden doğrulanmadan durulur.
  1. Planner, taslağı araçlarla kontrol eder (en az min_tool_calls araç), sonra cevap verir.
  2. Değişiklik kapısı (agent.change_policy; yalnızca verifier açıkken ve taslak varken):
       strict (varsayılan; eski adı "verifier"): taslaktan farklı cevap ancak verifier onu ONAYLADIYSA ya da
               taslağı REDDETTİYSE geçer; yoksa taslak korunur. v3 dev: net +3 soru.
       veto:   taslaktan farklı cevap geçer; yalnızca verifier bu cevabı açıkça REDDETTİYSE (ok=False ve
               "doğrulanamadı" değil) ya da taslağı onaylayıp yeni cevabı onaylamadıysa taslak korunur.
       free:   kapı yok; planner'ın son cevabı.
     Taslak reddedildiyse kapı hiçbir politikada taslağı geri getirmez.
     Kapının geri aldığı cevap meta["planner_final"]'da saklanır (karşı-olgusal analiz: eval.run_eval).
  3. Güvenlik ağı: döngü geçerli bir cevap üretmeden biterse taslak kullanılır (final_from="draft_fallback").
  meta["final_from"]: "draft" | "planner" | "kept_draft" | "draft_fallback" (taslak yoksa "planner").

Belirsizliğe göre çaba (agent.effort_routing, varsayılan off; agent/confidence.py):
  Taslak güveni oy birliği (draft_samples > 1), verifier kararı ve second look'tan hesaplanır; her koşuda
  meta["confidence"]'a yazılır (kapalıyken de; LLM çağrısı yok, istemler değişmez). Açıkken:
  - bölünmemiş ve verifier'ın kontrol edemediği taslağa second look (routing_second_look; aynı VLM, 3 çağrı).
    Yalnız onayı benimsenir; reti/tutarsızlığı taslağı "rejected" yapmaz, güveni "low"a düşürür.
  - high   (bağımsız onay ya da oy birliği + second look onayı) -> erken dur (verify_draft_stop gibi)
  - medium -> normal döngü. Aynı-model onayı tek başına "high" değilse erken durulmaz, planner kontrol eder.
  - low    -> derin döngü: max_steps >= routing_deep_max_steps, min_tool_calls >= routing_deep_min_tool_calls,
              adayları sayan ipucu (routing_deep_hint), escalation_model verilmişse planner o modelle.
  - routing_keep_agreed_draft: oy birliğiyle gelen taslaktan farklı, verifier'ca onaylanmamış cevap geri alınır.
  meta["effort"]: route, gerçek max_steps/min_tool_calls, planner modeli, second look kararı (kapalıyken None).

Koordinat çerçevesi (agent.coord_frame): "norm1000" (varsayılan config) planner 0-1000 göreli koordinat verir,
executor piksele çevirir; "pixel" eski davranış (ve yalnız onda _box_frame_fix). Bkz. tools/_frame.py.
Araç seti (agent.tools_by_category): kategoriye göre planner'a gösterilen/kabul edilen araçlar.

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

from agent.confidence import Confidence, deep_hint, estimate, parse_onoff, verdict_kind, vote_signals
from agent.executor import ToolExecutor
from agent.planner import Planner
from agent.trace import TraceWriter, new_run_id
from common.config import deep_merge, load_config
from common.images import load_image
from common.llm import LLM, LLMError, track_usage
from common.types import Item, Result, Step, Verifier, VerifyResult
from tools import _frame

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


CHANGE_POLICIES = ("free", "strict", "veto")


def normalize_policy(policy: Optional[str]) -> str:
    p = str(policy or "strict").strip().lower()
    p = {"verifier": "strict"}.get(p, p)  # v3'teki adı
    if p not in CHANGE_POLICIES:
        raise ValueError(f"change_policy {policy!r} geçersiz; {CHANGE_POLICIES} olmalı")
    return p


def apply_gate(policy: str, candidate: str, draft: str, accepted: set, rejected: set) -> bool:
    """Değişiklik kapısı taslağı geri getirmeli mi? (yalnızca candidate != draft iken anlamlı)"""
    if candidate == draft or draft in rejected:
        return False
    if policy == "strict":
        return candidate not in accepted
    if policy == "veto":
        return candidate in rejected or (draft in accepted and candidate not in accepted)
    return False


def _obs_text(text: str, data: dict) -> str:
    data = data or {}
    view = data.get(_frame.VIEW_KEY)
    src = view if isinstance(view, dict) else data  # norm1000: koordinatları çerçevede olan kopya
    shown = {k: v for k, v in src.items() if not k.startswith("_") and k != _frame.VIEW_KEY}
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
        self.coord_frame = _frame.check_mode(acfg.get("coord_frame", _frame.PIXEL))
        self.executor.coord_frame = self.coord_frame
        self.executor.max_image_side = (self.config.get("llm") or {}).get("max_image_side")
        self.planner = Planner(self.llm, max_obs_chars=acfg.get("max_obs_chars", 800),
                               max_tokens=acfg.get("planner_max_tokens"),
                               show_step_budget=bool(acfg.get("show_step_budget", False)),
                               coord_frame=self.coord_frame,
                               max_image_side=(self.config.get("llm") or {}).get("max_image_side"))
        self.default_max_steps = int(acfg.get("max_steps", 6))
        self.send_working_image = bool(acfg.get("send_working_image", True))
        self.max_repeats = int(acfg.get("max_repeats", 2))
        self.min_tool_calls = int(acfg.get("min_tool_calls", 0) or 0)
        self.auto_original_frame = bool(acfg.get("auto_original_frame", True))
        self.draft_first = bool(acfg.get("draft_first", False))  # config.yaml'da açık
        self.change_policy = normalize_policy(acfg.get("change_policy", "strict"))
        self.verify_draft_stop = bool(acfg.get("verify_draft_stop", True))
        # >1: taslak için bağımsız araçsız bakış sayısı; çoğunluk cevabı taslak olur (örnek 0 = baseline çağrısı)
        self.draft_samples = max(1, int(acfg.get("draft_samples", 1) or 1))
        # True: analiz araçlarının (count_components, find_contours, detect_shapes) ek açıklamalı görseli yalnız
        # gösterilir, çalışma görseli olmaz. False: eski davranış (ek açıklama çalışma görseli olur)
        self.annotations_display_only = bool(acfg.get("annotations_display_only", True))
        # True: döngüden önce 'diagnose' aracı orijinal görselde otomatik çalışır (LLM çağrısı yok); ölçülen
        # bozulmalar ve önerilen araç çağrıları planner'ın geçmişine ilk gözlem olarak girer
        self.auto_diagnose = bool(acfg.get("auto_diagnose", False))
        # Çabanın belirsizliğe göre yönlendirilmesi (agent/confidence.py). Kapalıyken istemler ve kararlar
        # birebir eskisi gibi; yalnızca meta["confidence"] (analiz için, LLM çağrısı yok) eklenir.
        self.effort_routing = parse_onoff(acfg.get("effort_routing", False))
        self.routing_agree_share = float(acfg.get("routing_agree_share", 1.0))  # 1.0 = oy birliği şart
        self.routing_second_look = bool(acfg.get("routing_second_look", True))  # bölünmemiş taslağa second look
        self.routing_deep_max_steps = int(acfg.get("routing_deep_max_steps", 8))
        self.routing_deep_min_tool_calls = int(acfg.get("routing_deep_min_tool_calls", 2))
        self.routing_deep_hint = bool(acfg.get("routing_deep_hint", True))
        # true: oy birliğiyle gelen taslaktan farklı planner cevabı, verifier onu onaylamadıkça geri alınır
        # (offline what-if'te zararlı çıktı: varsayılan kapalı; ayrı kol olarak ölçmek için)
        self.routing_keep_agreed_draft = bool(acfg.get("routing_keep_agreed_draft", False))
        self.escalation_model = acfg.get("escalation_model") or None  # yalnız "deep" yolda planner modeli
        self._escalation_planner: Optional[Planner] = None
        self._sl_llm: Optional[LLM] = None
        if self.effort_routing and self.draft_samples < 2:
            log.warning("effort_routing açık ama draft_samples=%d: oy birliği sinyali yok, yalnız verifier kararı "
                        "kullanılır", self.draft_samples)
        self._sample_llms: dict[int, LLM] = {}
        tbc = acfg.get("tools_by_category") or None
        self.tools_by_category: Optional[dict] = dict(tbc) if tbc else None
        if self.tools_by_category:
            known = set(self.executor.registry)
            for cat, names in self.tools_by_category.items():
                missing = sorted(set(names or []) - known)
                if missing:
                    log.warning("tools_by_category[%s]: kayıtlı olmayan araç(lar) %s yok sayılıyor", cat, missing)
        self._warned: set[str] = set()
        self.writer = TraceWriter(run_id or new_run_id(), acfg.get("runs_dir", "runs")) if save_trace else None
        if self.writer:
            self.writer.write_config(self.config)

    # ------------------------------------------------------------------
    def allowed_tools(self, category: str) -> Optional[list[str]]:
        """Kategorinin araç seti; None = tüm araçlar."""
        if not self.tools_by_category or category not in self.tools_by_category:
            return None
        return list(self.tools_by_category[category] or [])

    def run(self, item: Item, max_steps: Optional[int] = None, use_verifier: bool = True,
            image: Optional[np.ndarray] = None, min_tool_calls: Optional[int] = None) -> Result:
        result = None
        for ev in self.iter_run(item, max_steps, use_verifier, image, min_tool_calls):
            if ev.kind == "result":
                result = ev.result
        return result

    def _sample_llm(self, k: int) -> LLM:
        """k. taslak örneği için ayrı önbellek tuzlu LLM (aynı istem önbellekten aynı cevabı döndürmesin)."""
        if k == 0:
            return self.llm
        if k not in self._sample_llms:
            salt = (self.config.get("llm") or {}).get("cache_salt")
            cfg = deep_merge(self.config, {"llm": {"cache_salt": f"{salt or ''}draft{k}"}})
            self._sample_llms[k] = LLM(cfg)
        return self._sample_llms[k]

    def _deep_planner(self) -> Planner:
        """Belirsiz (low) sorular için planner: agent.escalation_model verilmişse o modelle ayrı LLM örneği."""
        if not self.escalation_model or self.escalation_model == self.llm.model:
            return self.planner
        if self._escalation_planner is None:
            acfg = self.config.get("agent") or {}
            llm = LLM(deep_merge(self.config, {"llm": {"model": self.escalation_model}}))
            self._escalation_planner = Planner(
                llm, max_obs_chars=acfg.get("max_obs_chars", 800), max_tokens=acfg.get("planner_max_tokens"),
                show_step_budget=bool(acfg.get("show_step_budget", False)), coord_frame=self.coord_frame,
                max_image_side=(self.config.get("llm") or {}).get("max_image_side"))
        return self._escalation_planner

    def _second_look_draft(self, hidden: Item, original: np.ndarray, draft: str,
                           vr: VerifyResult) -> tuple[VerifyResult, dict]:
        """Taslağa second look (aynı VLM, cevabı görmeden 2 okuma). -> (karar, bilgi); hata fırlatmaz."""
        from verifiers.second_look import second_look
        if self._sl_llm is None:
            from verifiers.base import verifier_llm
            self._sl_llm = verifier_llm()
        return second_look(hidden, original, draft, self._sl_llm, vr)

    def _draft(self, hidden: Item, original: np.ndarray, steps: list) -> Iterator[AgentEvent]:
        """Araçsız ilk bakış (baseline ile aynı çağrı). Taslak cevabı döndürür (generator return), yoksa None.
        draft_samples > 1: bağımsız bakışların çoğunluk cevabı (beraberlikte ilk örnek); oylar planner'a gösterilir."""
        from agent.planner import normalize_answer_format
        from baseline.baseline import answer_full
        from eval.normalize import normalize_answer
        options = (hidden.meta or {}).get("options")
        samples: list[tuple[Optional[str], str, str, str]] = []  # (geçerli cevap, gerekçe, ham cevap, hata)
        for k in range(self.draft_samples):
            try:
                ans, thought, _ = answer_full(hidden, image=original, llm=self._sample_llm(k), config=self.config)
            except LLMError as e:
                log.warning("taslak alınamadı (%s, örnek %d): %s", hidden.id, k, e)
                continue
            fixed, err = normalize_answer_format(ans, options)
            samples.append((fixed if not err else None, thought, ans, err))
        if not samples:
            return None
        valid = [s for s in samples if s[0]]
        if valid:
            keys = [normalize_answer(s[0]) for s in valid]
            counts = {kk: keys.count(kk) for kk in keys}
            best = max(counts.values())
            chosen = next(s for s, kk in zip(valid, keys) if counts[kk] == best)  # beraberlikte ilk örnek
            draft, thought = chosen[0], chosen[1]
        else:
            draft, thought = None, samples[0][1]
        obs = "direct look at the image, no tools"
        params = {"answer": draft if draft is not None else samples[0][2]}
        if len(samples) > 1:
            votes: dict[str, int] = {}
            for s in samples:
                label = s[0] if s[0] else "(unusable)"
                votes[label] = votes.get(label, 0) + 1
            params["votes"] = votes
            obs = (f"{len(samples)} independent direct looks, no tools; votes: "
                   + ", ".join(f"{a!r} x{n}" for a, n in sorted(votes.items(), key=lambda kv: -kv[1])))
        if draft is None:
            obs += f"; unusable draft: {samples[0][3]}"
        step = Step(-1, thought, "draft", params, obs, error=None if draft else "invalid_draft")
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
        auto_diag_error = None  # otomatik teşhis atlandıysa nedeni (meta)
        original = image if image is not None else load_image(item.image_path)
        # gold cevap ve referans araç zinciri (VTC-Bench_GTToolChain, yalnız analiz için) planner/verifier'a gitmez
        hidden = dataclasses.replace(item, answer="", meta={k: v for k, v in (item.meta or {}).items()
                                                             if k != "gt_toolchain"})
        verifier = self.verifier_lookup(item.category) if use_verifier else None
        if use_verifier and verifier is None and item.category not in self._warned:
            self._warned.add(item.category)
            log.warning("'%s' kategorisi için verifier yok; verifier'sız devam ediliyor", item.category)

        steps: list[Step] = []
        feedback: list[str] = []
        working, version = original, 0  # version: çalışma görselinin sürümü (0 = orijinal)
        display: Optional[np.ndarray] = None  # son analiz aracının ek açıklamalı görseli (yalnız gösterim)
        seen: dict[tuple, int] = {}  # (tool, params, input version) -> adım no
        rejected: set[str] = set()
        candidate: Optional[str] = None
        n_repeats = 0
        stopped_by = "max_steps"

        draft: Optional[str] = None
        accepted: set[str] = set()
        max_steps_cfg, min_tools_cfg = max_steps, min_tools
        conf: Optional[Confidence] = None  # taslak güveni (yalnız draft_first iken)
        route: Optional[str] = None  # effort_routing açıkken: "stop" | "normal" | "deep"
        planner = self.planner
        with track_usage() as usage:
            if self.draft_first:
                draft = yield from self._draft(hidden, original, steps)
            draft_step = steps[-1] if (steps and steps[-1].tool == "draft") else None
            votes = (draft_step.params.get("votes") if draft_step else None) or None
            sl_info: Optional[dict] = None
            if draft is not None:
                candidate = draft
                vr = self._safe_verify(verifier, hidden, original, draft, steps, item.id) if verifier else None
                if (self.effort_routing and self.routing_second_look and verdict_kind(vr) == "unverifiable"
                        and "second_look" not in (vr.evidence or {})  # verifier zaten second look sarmalayıcısı
                        and vote_signals(votes, self.routing_agree_share)[3] is not False):  # bölünmüş oyda gereksiz
                    out, sl_info = self._second_look_draft(hidden, original, draft, vr)
                    draft_step.data["second_look"] = sl_info
                    if out.ok:
                        vr = out  # yalnız onay benimsenir: aynı modelin reti bağımsız ret değil, güveni düşürür
                steps[-1].verifier = vr
                conf = estimate(draft, votes, vr, self.routing_agree_share, sl_info)
                if vr is not None and vr.ok and self.effort_routing and conf.level != "high":
                    # aynı-model onayı ama bakışlar ayrışıyor (ya da oy yok): erken durma, araçla kontrol
                    accepted.add(draft)
                    feedback.append(
                        f"Your DRAFT answer {draft!r} was accepted only by a re-reading with the same model, which is "
                        f"NOT an independent check. CHECK it with tools: first fix any degradation, then read the "
                        f"answer again from the cleaned image. Keep the draft if it agrees; change it if the cleaned "
                        f"image clearly shows otherwise.")
                elif vr is not None and vr.ok:
                    accepted.add(draft)
                    stopped_by = "verified"
                    if self.verify_draft_stop:
                        max_steps = 0  # döngüye girme
                    else:
                        feedback.append(
                            f"Your DRAFT answer {draft!r} from a direct look was ACCEPTED by the verifier: {vr.reason} "
                            f"Still CHECK it with tools before answering; keep it unless the tools give clear, "
                            f"consistent evidence against it.")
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
                        f"with tools: first fix any degradation (rotation, mirroring, noise, darkness, small text), "
                        f"then read the answer again from the cleaned image. Keep the draft if it agrees; change it "
                        f"if the cleaned image clearly shows otherwise. Classical CV counts and areas are often wrong "
                        f"on natural photos: use them only as rough cross-checks. Then answer.")
            elif self.draft_first:
                conf = estimate(None, votes, None, self.routing_agree_share)
            if self.effort_routing and conf is not None:
                if max_steps == 0:
                    route = "stop"
                elif conf.level == "low":
                    route = "deep"
                    max_steps = max(max_steps, self.routing_deep_max_steps)
                    min_tools = max(min_tools, self.routing_deep_min_tool_calls)
                    planner = self._deep_planner()
                    if self.routing_deep_hint:
                        feedback.append(deep_hint(conf, draft, min_tools))
                else:
                    route = "normal"
            allowed = self.allowed_tools(item.category)
            specs = self.executor.specs(allowed)

            def _validate(name, params, _allowed=allowed):
                return self.executor.validate(name, params, _allowed)

            if self.auto_diagnose and max_steps > 0 and "diagnose" in self.executor.names(allowed):
                obs = self.executor.execute("diagnose", {}, original)
                if not obs.text.startswith("HATA"):
                    step = Step(-1, "automatic image-quality check before planning (no LLM call)", "diagnose",
                                {"source": "original"}, _obs_text(obs.text, obs.data),
                                data={**dict(obs.data or {}), "_auto": True})
                    steps.append(step)
                    yield AgentEvent("step", step)
                else:  # ör. yüklü makinede araç süre sınırı: planner teşhissiz devam eder, ama iz bırakılır
                    auto_diag_error = obs.text
                    log.warning("auto_diagnose atlandı (%s): %s", item.id, obs.text)

            for i in range(max_steps):
                final_step = i == max_steps - 1
                stopped_by = "max_steps"  # döngüye girildiyse önceki (taslak) durumu geçersiz
                try:
                    d = planner.decide(
                        hidden, original,
                        working if (self.send_working_image and version != 0) else None,
                        steps, specs, _validate, feedback,
                        step_no=i + 1, max_steps=max_steps, final_step=final_step,
                        display=display if self.send_working_image else None)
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
                    if (self.coord_frame == _frame.PIXEL and d.source != "original" and version != 0
                            and self.auto_original_frame and _box_frame_fix(d.params, working, original)):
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
                    if not self.annotations_display_only:
                        step.data.pop("_display_only", None)
                    if obs.image is not None and step.data.get("_display_only"):
                        # analiz aracının ek açıklaması: planner görür, araçlar önceki çalışma görselinde kalır
                        display = obs.image
                        step.data["_image_shape"] = list(obs.image.shape)
                        if self.writer:
                            step.image_path = self.writer.save_step_image(item.id, i, obs.image)
                    elif obs.image is not None:
                        working, version, display = obs.image, version + 1, None
                        step.data["_produced_image"] = True
                        step.data["_image_shape"] = list(obs.image.shape)
                        if self.writer:
                            step.image_path = self.writer.save_step_image(item.id, i, obs.image)
                    steps.append(step)
                    yield AgentEvent("step", step, image=obs.image)
                    continue

                # --- cevap
                cand = d.answer
                n_tools_ok = sum(1 for s in steps if s.tool not in ("answer", "invalid", "error", "draft")
                                 and not s.error and not s.data.get("_auto"))  # otomatik teşhis planner'ın aracı sayılmaz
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
                if cand in accepted:  # verifier bu cevabı zaten onayladı (ör. onaylı taslak)
                    step.observation_text = "verifier bu cevabı daha önce onayladı; yeniden doğrulanmadı."
                    steps.append(step)
                    yield AgentEvent("step", step)
                    stopped_by = "verified"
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
        planner_final = candidate
        if draft is not None:
            if not candidate:
                candidate, final_from = draft, "draft_fallback"
            elif verifier is not None and apply_gate(self.change_policy, candidate, draft, accepted, rejected):
                candidate, final_from, stopped_by = draft, "kept_draft", "kept_draft"
            elif (self.effort_routing and self.routing_keep_agreed_draft and conf is not None and conf.agreed
                  and candidate != draft and draft not in rejected and candidate not in accepted):
                # oy birliğiyle gelen taslak, verifier'ın onaylamadığı farklı cevaba karşı korunur
                candidate, final_from, stopped_by = draft, "kept_draft", "kept_draft"
            elif candidate == draft:
                final_from = "draft"
        result = Result(
            item_id=item.id, final_answer=candidate or "", steps=steps, n_calls=usage.n_calls,
            cost_usd=usage.cost_usd, stopped_by=stopped_by,
            meta={"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                  "elapsed_s": round(time.perf_counter() - t_start, 3), "model": self.llm.model,
                  "provider": self.llm.provider, "max_steps": max_steps_cfg, "use_verifier": use_verifier, "min_tool_calls": min_tools_cfg,
                  "draft": draft, "final_from": final_from, "change_policy": self.change_policy,
                  "planner_final": planner_final, "verify_draft_stop": self.verify_draft_stop,
                  "coord_frame": self.coord_frame, "tools_allowed": self.allowed_tools(item.category),
                  "n_tool_calls": sum(1 for s in steps if s.tool not in ("answer", "invalid", "error", "draft")
                                      and not s.error and not s.data.get("_auto")),
                  "auto_diagnose": self.auto_diagnose, "auto_diagnose_error": auto_diag_error,
                  "confidence": conf.as_meta() if conf is not None else None,
                  "effort": ({"route": route, "max_steps": max_steps, "min_tool_calls": min_tools,
                              "planner_model": planner.llm.model,
                              "second_look": (sl_info or {}).get("decision") if sl_info else None}
                             if self.effort_routing else None),
                  "verifier": type(verifier).__name__ if verifier else None,
                  "run_id": self.writer.run_id if self.writer else None})
        if self.writer:
            self.writer.write(item, result)
        yield AgentEvent("result", result=result)


def run(item: Item, max_steps: int = 6, use_verifier: bool = True, **agent_kwargs) -> Result:
    """Kısa yol: run(item, max_steps=N) -> Result. Çok item için Agent'ı bir kez kurup yeniden kullanın."""
    return Agent(**agent_kwargs).run(item, max_steps=max_steps, use_verifier=use_verifier)
