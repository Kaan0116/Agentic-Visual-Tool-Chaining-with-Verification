"""Tek LLM/VLM sarmalayıcısı. Planner, baseline ve (LLM kullanan) verifier'lar
hepsi bunu kullanır.

- Sağlayıcı/model config.yaml'dan (llm: bölümü) okunur: anthropic | openai | mock
- Görsel (np.ndarray BGR veya dosya yolu) + metin girdisi
- Her çağrı logs/calls.jsonl'a yazılır (zaman, prompt özeti, token, maliyet, gecikme)
- Rate-limit/5xx/bağlantı hatalarında üstel backoff ile retry
- Opsiyonel disk önbelleği: aynı istek tekrar edilirse aynı cevap döner (tekrarlanabilirlik)
- chat_json: JSON çıktı bekler, bozuk JSON'da 2 kez yeniden sorar
- track_usage(): bir blok içindeki tüm çağrıların sayısı/token/maliyetini toplar
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

from common.config import load_config, resolve_path
from common.images import ImageInput, encode_image

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Retry'lar tükendikten sonra veya kalıcı hata (400, auth, refusal...)."""


class JSONParseError(ValueError):
    pass


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    model: str = ""
    stop_reason: str = ""
    cached: bool = False


@dataclass
class Usage:
    n_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, r: LLMResponse) -> None:
        self.n_calls += 1
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.cost_usd += r.cost_usd


# ---------------------------------------------------------------- usage tracking
_trackers: ContextVar[tuple] = ContextVar("llm_usage_trackers", default=())


@contextmanager
def track_usage():
    """with track_usage() as u: ...  -> u.n_calls, u.cost_usd (iç içe kullanılabilir,
    thread başına ayrı)."""
    u = Usage()
    token = _trackers.set(_trackers.get() + (u,))
    try:
        yield u
    finally:
        _trackers.reset(token)


def _record_usage(r: LLMResponse) -> None:
    for u in _trackers.get():
        u.add(r)


# ---------------------------------------------------------------- JSON helpers
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def parse_json(text: str) -> dict:
    """Model çıktısından ilk JSON nesnesini çıkar (``` bloklarını ve ön/son metni tolere eder)."""
    if not text or not text.strip():
        raise JSONParseError("boş çıktı")
    candidates = [m.group(1) for m in _FENCE_RE.finditer(text)] + [text]
    last_err = "JSON nesnesi bulunamadı"
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            obj, err = _scan_object(cand, start)
            if obj is not None:
                return obj
            last_err = err or last_err
            start = cand.find("{", start + 1)
    raise JSONParseError(last_err)


def _scan_object(s: str, start: int):
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(s[start:i + 1])
                except json.JSONDecodeError as e:
                    return None, str(e)
                return (obj, None) if isinstance(obj, dict) else (None, "JSON nesne değil")
    return None, "kapanmamış JSON nesnesi"


JSON_RETRY_SUFFIX = (
    "\n\n---\nYour previous reply could not be parsed as JSON ({err}).\n"
    "Previous reply (truncated): {bad}\n"
    "Reply again with ONLY one valid JSON object, no markdown fences, no extra text."
)


# ---------------------------------------------------------------- backends
EncodedImage = tuple[str, str]  # (media_type, base64)


class _Backend:
    model: str

    def generate(self, system: Optional[str], prompt: str, images: list[EncodedImage],
                 max_tokens: int, json_mode: bool = False) -> tuple[str, int, int, str]:
        """-> (text, input_tokens, output_tokens, stop_reason). json_mode: yalnızca Ollama kullanır."""
        raise NotImplementedError

    def is_retryable(self, exc: Exception) -> bool:
        return False


# Sunucu taraflı refusal fallback'ini destekleyen modeller
_ANTHROPIC_FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-fable-5-2",
                              "claude-fable-5-1", "claude-sonnet-5-5")


def _http_client_for_patched_ssl(anthropic_mod):
    """pip-system-certs gibi paketler Python açılışında ssl.SSLContext'i truststore ile değiştirir.
    anthropic SDK'nın HTTP katmanı (httpx2) bunun üstüne kendi truststore'unu kurunca TLS kurulumu
    sonsuz özyinelemeye girer ("Connection error"). Böyle bir durumda, zaten sistem sertifika
    deposunu kullanan bu SSLContext'i doğrudan veriyoruz. Yama yoksa None: SDK varsayılanı kullanılır."""
    import ssl

    if "truststore" not in (getattr(ssl.SSLContext, "__module__", "") or ""):
        return None
    return anthropic_mod.DefaultHttpxClient(verify=ssl.create_default_context())


class AnthropicBackend(_Backend):
    def __init__(self, cfg: dict):
        import anthropic

        self._anthropic = anthropic
        self.model = cfg["model"]
        a = cfg.get("anthropic") or {}
        # SDK'nın kendi retry'ını kapatıyoruz: retry + loglama bizim döngümüzde.
        self.client = anthropic.Anthropic(timeout=cfg.get("timeout_s", 120), max_retries=0,
                                          http_client=_http_client_for_patched_ssl(anthropic))
        self.effort = a.get("effort")
        # Not: güncel Claude modelleri/SDK temperature/seed kabul etmez; tekrarlanabilirlik
        # disk önbelleği (cache_dir) ile sağlanır.
        self.fallbacks = bool(a.get("fallbacks", True)) and self.model in _ANTHROPIC_FALLBACK_MODELS

    def generate(self, system, prompt, images, max_tokens, json_mode=False):
        content = [{"type": "image", "source": {"type": "base64", "media_type": mt, "data": b64}}
                   for mt, b64 in images]
        content.append({"type": "text", "text": prompt})
        kwargs = dict(model=self.model, max_tokens=max_tokens,
                      messages=[{"role": "user", "content": content}])
        if system:
            kwargs["system"] = system
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        if self.fallbacks:
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            raise LLMError(f"Model isteği reddetti (refusal): {details}")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        u = resp.usage
        in_tok = (u.input_tokens or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0) \
            + (getattr(u, "cache_read_input_tokens", 0) or 0)
        return text, in_tok, u.output_tokens or 0, resp.stop_reason or ""

    def is_retryable(self, exc):
        a = self._anthropic
        if isinstance(exc, (a.RateLimitError, a.APIConnectionError, a.InternalServerError)):
            return True
        return isinstance(exc, a.APIStatusError) and (exc.status_code >= 500 or exc.status_code in (408, 409))


class OpenAIBackend(_Backend):
    """OpenAI ve OpenAI-uyumlu uç noktalar (vLLM, OpenRouter, Gemini OpenAI API, ...)."""

    def __init__(self, cfg: dict):
        import os

        import openai

        self._openai = openai
        self.model = cfg["model"]
        o = cfg.get("openai") or {}
        self.client = openai.OpenAI(
            base_url=o.get("base_url") or None,
            api_key=os.getenv(o.get("api_key_env", "OPENAI_API_KEY")) or "EMPTY",
            timeout=cfg.get("timeout_s", 120), max_retries=0)
        self.temperature = cfg.get("temperature", 0)
        self.seed = cfg.get("seed")
        self.max_tokens_param = o.get("max_tokens_param", "max_tokens")

    def generate(self, system, prompt, images, max_tokens, json_mode=False):
        content = [{"type": "text", "text": prompt}]
        content += [{"type": "image_url", "image_url": {"url": f"data:{mt};base64,{b64}"}}
                    for mt, b64 in images]
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": content}]
        kwargs = {"model": self.model, "messages": messages, self.max_tokens_param: max_tokens}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.seed is not None:
            kwargs["seed"] = self.seed
        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        u = resp.usage
        return (choice.message.content or "", getattr(u, "prompt_tokens", 0) or 0,
                getattr(u, "completion_tokens", 0) or 0, choice.finish_reason or "")

    def is_retryable(self, exc):
        o = self._openai
        if isinstance(exc, (o.RateLimitError, o.APIConnectionError, o.InternalServerError)):
            return True
        return isinstance(exc, o.APIStatusError) and (exc.status_code >= 500 or exc.status_code in (408, 409))


class OllamaBackend(_Backend):
    """Yerel modeller (Ollama, ör. qwen3-vl:8b, qwen3:8b; 4-bit Q4_K_M). Ollama'nın kendi /api/chat ucu
    kullanılır: OpenAI-uyumlu uçta bağlam uzunluğu (num_ctx; Ollama varsayılanı 4096, planner promptu sığmaz),
    düşünme modu (think) ve seed ayarlanamıyor.

    config llm.ollama: base_url, num_ctx, think (false = Qwen3 düşünme modu kapalı; null = gönderme),
    keep_alive (model bellekte ne kadar kalsın), num_gpu (GPU'ya konacak katman; null = Ollama karar verir),
    models: {<model adı>: {num_ctx, num_gpu, think, keep_alive}} model bazında geçersiz kılma."""

    def __init__(self, cfg: dict):
        import httpx

        self._httpx = httpx
        self.model = cfg["model"]
        o = dict(cfg.get("ollama") or {})
        o.update(((o.pop("models", None) or {}).get(self.model)) or {})
        self.base_url = (o.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
        self.think = o.get("think", False)
        self.keep_alive = o.get("keep_alive", "30m")
        opts = {"temperature": cfg.get("temperature", 0), "seed": cfg.get("seed"),
                "num_ctx": int(o.get("num_ctx", 16384))}
        if o.get("num_gpu") is not None:
            opts["num_gpu"] = int(o["num_gpu"])
        self.options = {k: v for k, v in opts.items() if v is not None}
        self.client = httpx.Client(timeout=float(o.get("timeout_s") or cfg.get("timeout_s", 600)))

    def generate(self, system, prompt, images, max_tokens, json_mode=False):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt, **({"images": [b64 for _, b64 in images]} if images else {})}]
        body = {"model": self.model, "messages": msgs, "stream": False, "keep_alive": self.keep_alive,
                "options": {**self.options, "num_predict": int(max_tokens)}}
        if self.think is not None:
            body["think"] = bool(self.think)
        if json_mode:
            body["format"] = "json"  # Ollama dil bilgisiyle JSON'a zorlar: bozuk planner çıktısı / boşa adım azalır
        resp = self.client.post(f"{self.base_url}/api/chat", json=body)
        if resp.status_code == 400 and "think" in resp.text.lower() and "think" in body:
            # düşünme modu olmayan model "think" alanını reddedebilir: bir daha göndermeden tekrar dene
            self.think = None
            body.pop("think")
            resp = self.client.post(f"{self.base_url}/api/chat", json=body)
        if resp.status_code == 404:
            raise LLMError(f"Ollama'da '{self.model}' yok: ollama pull {self.model}  ({resp.text[:200]})")
        if resp.status_code >= 400 and resp.status_code < 500:
            raise LLMError(f"Ollama isteği reddetti ({resp.status_code}): {resp.text[:300]}")
        resp.raise_for_status()
        d = resp.json()
        text = (d.get("message") or {}).get("content") or ""
        if "<think>" in text:  # think kapatılamadıysa düşünme bloğunu cevaptan ayıkla
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        return text, int(d.get("prompt_eval_count") or 0), int(d.get("eval_count") or 0), d.get("done_reason") or ""

    def is_retryable(self, exc):
        h = self._httpx
        if isinstance(exc, (h.ConnectError, h.ReadTimeout, h.RemoteProtocolError)):
            return True
        return isinstance(exc, h.HTTPStatusError) and exc.response.status_code >= 500


MockResponder = Callable[[Optional[str], str, int], str]  # (system, prompt, n_images) -> text


class MockBackend(_Backend):
    """API anahtarı olmadan test/duman testi. responder verilmezse sabit cevap döner."""

    def __init__(self, cfg: dict, responder: Optional[Union[MockResponder, Sequence[str]]] = None):
        self.model = cfg.get("model", "mock")
        if responder is None:
            responder = (cfg.get("mock") or {}).get("responses")
        if responder is None:
            responder = _default_mock_responder
        if not callable(responder):
            queue = list(responder)
            state = {"i": 0}

            def _seq(system, prompt, n_images, _q=queue, _s=state):
                text = _q[min(_s["i"], len(_q) - 1)]  # son cevabı tekrarlar
                _s["i"] += 1
                return text

            responder = _seq
        self.responder = responder

    def generate(self, system, prompt, images, max_tokens, json_mode=False):
        text = self.responder(system, prompt, len(images))
        return text, (len(prompt) + len(system or "")) // 4 + 300 * len(images), len(text) // 4, "end_turn"


def _default_mock_responder(system, prompt, n_images):
    if '"action"' in (system or "") + prompt:  # planner promptu
        return json.dumps({"thought": "mock: cevap veriyorum", "action": "answer", "answer": "A"})
    return "A"


# ---------------------------------------------------------------- wrapper
_log_lock = threading.Lock()


class LLM:
    """Kullanım:
        llm = LLM()                                  # config.yaml
        r = llm.chat("Soru?", images=[img])          # -> LLMResponse
        obj, r = llm.chat_json("JSON ver", images=[img])
    """

    def __init__(self, config: Optional[dict] = None, *, config_path: Optional[str] = None,
                 mock_responder: Optional[Union[MockResponder, Sequence[str]]] = None,
                 pricing: Optional[dict] = None):
        full = load_config(config_path) if config is None else config
        cfg = full.get("llm", full)  # tüm config veya sadece llm bölümü verilebilir
        self.cfg = cfg
        self.provider = cfg.get("provider", "mock")
        self.max_tokens = int(cfg.get("max_tokens", 4096))
        self.max_retries = int(cfg.get("max_retries", 5))
        self.backoff_base = float(cfg.get("backoff_base_s", 2.0))
        self.backoff_max = float(cfg.get("backoff_max_s", 60.0))
        self.max_image_side = cfg.get("max_image_side", 1568)
        self.image_format = cfg.get("image_format", "png")
        self.log_path = resolve_path(cfg["log_path"]) if cfg.get("log_path") else None
        self.cache_dir = resolve_path(cfg["cache_dir"]) if cfg.get("cache_dir") else None
        self.pricing = pricing if pricing is not None else (full.get("pricing") or {})
        self._sleep = time.sleep  # testlerde değiştirilebilir
        o = dict(cfg.get("ollama") or {})
        o.update(((o.pop("models", None) or {}).get(cfg.get("model"))) or {})
        self._ollama_opts = o  # model bazında birleştirilmiş Ollama ayarları
        # JSON modu: chat_json (planner, verifier'lar) ve baseline'ın JSON'lu çağrısı Ollama'da format=json ister
        self.json_mode = bool(o.get("json_mode", False)) if self.provider == "ollama" else False
        self.num_ctx = int(o.get("num_ctx", 16384)) if self.provider == "ollama" else None
        self.ctx_warn_frac = float(o.get("ctx_warn_frac", 0.95))

        if self.provider == "anthropic":
            self.backend: _Backend = AnthropicBackend(cfg)
        elif self.provider == "openai":
            self.backend = OpenAIBackend(cfg)
        elif self.provider == "ollama":
            self.backend = OllamaBackend(cfg)
        elif self.provider == "mock":
            self.backend = MockBackend(cfg, mock_responder)
        else:
            raise ValueError(f"Bilinmeyen sağlayıcı: {self.provider}")
        self.model = self.backend.model

    # ---- maliyet
    def cost(self, input_tokens: int, output_tokens: int) -> float:
        p = self.pricing.get(self.model)
        if not p:
            return 0.0
        return (input_tokens * p.get("input_per_mtok", 0) + output_tokens * p.get("output_per_mtok", 0)) / 1e6

    # ---- ana çağrı
    def chat(self, prompt: str, images: Sequence[ImageInput] = (), system: Optional[str] = None,
             max_tokens: Optional[int] = None, tag: str = "", json_mode: bool = False) -> LLMResponse:
        """json_mode=True: cevap JSON nesnesi olmalı. Yalnızca Ollama'da ve llm.ollama.json_mode açıkken
        sunucuya iletilir (format=json); diğer sağlayıcılarda yok sayılır."""
        max_tokens = max_tokens or self.max_tokens
        enc = [encode_image(im, self.max_image_side, self.image_format) for im in images]
        use_json = bool(json_mode and self.json_mode)
        key = self._cache_key(system, prompt, enc, max_tokens, json_mode=use_json)
        gen_kw = {"json_mode": True} if use_json else {}

        cached = self._cache_get(key)
        if cached is not None:
            r = LLMResponse(**{**cached, "cached": True, "latency_s": 0.0})
            self._log(tag, system, prompt, enc, r, attempt=0, error=None)
            _record_usage(r)
            return r

        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                text, in_tok, out_tok, stop = self.backend.generate(system, prompt, enc, max_tokens, **gen_kw)
            except LLMError as e:
                self._log(tag, system, prompt, enc, None, attempt, error=str(e), latency=time.perf_counter() - t0)
                raise
            except Exception as e:  # noqa: BLE001
                latency = time.perf_counter() - t0
                retry = self.backend.is_retryable(e) and attempt < self.max_retries
                self._log(tag, system, prompt, enc, None, attempt, error=f"{type(e).__name__}: {e}",
                          latency=latency)
                if not retry:
                    raise LLMError(f"{self.provider}/{self.model} çağrısı başarısız: {type(e).__name__}: {e}") from e
                self._sleep(self._backoff(attempt, e))
                continue
            r = LLMResponse(text=text, input_tokens=in_tok, output_tokens=out_tok,
                            cost_usd=self.cost(in_tok, out_tok), latency_s=time.perf_counter() - t0,
                            model=self.model, stop_reason=stop)
            if self.ctx_near_limit(in_tok):
                log.warning("%s: istem %d token, num_ctx=%d sınırına çok yakın (Ollama baştan kırpabilir): %s",
                            self.model, in_tok, self.num_ctx, tag)
            self._log(tag, system, prompt, enc, r, attempt, error=None)
            self._cache_put(key, r)
            _record_usage(r)
            return r
        raise LLMError("ulaşılamaz")  # pragma: no cover

    def chat_json(self, prompt: str, images: Sequence[ImageInput] = (), system: Optional[str] = None,
                  retries: int = 2, max_tokens: Optional[int] = None, tag: str = "") -> tuple[dict, LLMResponse]:
        """JSON nesnesi döndürür; parse edilemezse hatayı gösterip `retries` kez yeniden sorar."""
        cur, last_err = prompt, None
        for k in range(retries + 1):
            r = self.chat(cur, images, system, max_tokens, tag=tag if k == 0 else f"{tag}#json_retry{k}",
                          json_mode=True)
            try:
                return parse_json(r.text), r
            except JSONParseError as e:
                last_err = e
                cur = prompt + JSON_RETRY_SUFFIX.format(err=e, bad=r.text[:500])
        raise JSONParseError(f"{retries + 1} denemede geçerli JSON alınamadı: {last_err}")

    # ---- yardımcılar
    def _backoff(self, attempt: int, exc: Exception) -> float:
        retry_after = None
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None)
        if headers is not None:
            try:
                retry_after = float(headers.get("retry-after"))
            except (TypeError, ValueError):
                retry_after = None
        delay = retry_after if retry_after is not None else self.backoff_base * (2 ** attempt)
        return min(self.backoff_max, delay) + random.uniform(0, 0.5)

    def ctx_near_limit(self, input_tokens: int) -> bool:
        """Ollama: istem bağlamın (num_ctx) %95'ini aştı mı? Aşınca Ollama baştan sessizce kırpabilir."""
        return bool(self.num_ctx and input_tokens and input_tokens >= self.ctx_warn_frac * self.num_ctx)

    def _cache_key(self, system, prompt, enc, max_tokens, json_mode: bool = False) -> str:
        h = hashlib.sha256()
        meta = {"provider": self.provider, "model": self.model, "max_tokens": max_tokens,
                "temperature": self.cfg.get("temperature"), "seed": self.cfg.get("seed"),
                "effort": (self.cfg.get("anthropic") or {}).get("effort") if self.provider == "anthropic" else None}
        if self.provider == "ollama":
            o = dict(self.cfg.get("ollama") or {})
            o.update(((o.pop("models", None) or {}).get(self.model)) or {})
            meta["ollama"] = {"think": o.get("think", False), "num_ctx": o.get("num_ctx")}
        if json_mode:  # yalnızca açıkken eklenir: eski (JSON modsuz) önbellek anahtarları değişmez
            meta["json_mode"] = True
        if self.cfg.get("cache_salt") not in (None, ""):  # tekrar koşuları (gürültü ölçümü): ayrı ama kalıcı önbellek
            meta["cache_salt"] = str(self.cfg["cache_salt"])
        h.update(json.dumps(meta, sort_keys=True).encode())
        h.update((system or "").encode("utf-8"))
        h.update(b"\x00" + prompt.encode("utf-8"))
        for mt, b64 in enc:
            h.update(b"\x00" + mt.encode() + hashlib.sha256(b64.encode()).digest())
        return h.hexdigest()

    def _cache_get(self, key: str) -> Optional[dict]:
        if not self.cache_dir or self.provider == "mock":
            return None
        p = self.cache_dir / key[:2] / f"{key}.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _cache_put(self, key: str, r: LLMResponse) -> None:
        if not self.cache_dir or self.provider == "mock":
            return
        p = self.cache_dir / key[:2] / f"{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        d = asdict(r)
        d.pop("cached", None)
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")

    def _log(self, tag, system, prompt, enc, r: Optional[LLMResponse], attempt, error, latency=None):
        if not self.log_path:
            return
        rec = {
            "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "provider": self.provider, "model": self.model, "tag": tag, "attempt": attempt,
            "system_summary": (system or "")[:120],
            "prompt_summary": _summarize(prompt, 400),
            "prompt_chars": len(prompt), "n_images": len(enc),
            "ok": error is None, "error": error,
        }
        if r is not None:
            rec.update(response_summary=_summarize(r.text, 400), input_tokens=r.input_tokens,
                       output_tokens=r.output_tokens, cost_usd=round(r.cost_usd, 6),
                       latency_s=round(r.latency_s, 3), stop_reason=r.stop_reason, cached=r.cached)
            if self.ctx_near_limit(r.input_tokens):
                rec["ctx_near_limit"] = True
                rec["num_ctx"] = self.num_ctx
        else:
            rec["latency_s"] = round(latency or 0.0, 3)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False)
        with _log_lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def _summarize(s: str, n: int) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n // 2] + " … " + s[-n // 2:]
