"""Ollama arka ucu testleri: sahte HTTP katmanı (httpx.MockTransport), gerçek sunucu gerekmez."""
import json

import httpx
import numpy as np
import pytest

from common.config import load_config
from common.llm import LLM, LLMError


def make_llm(handler, model="qwen3-vl:8b", **ollama):
    cfg = {"llm": {"provider": "ollama", "model": model, "temperature": 0, "seed": 42, "max_tokens": 123,
                   "log_path": None, "cache_dir": None, "max_retries": 0,
                   "ollama": {"num_ctx": 16384, "think": False, **ollama}}}
    llm = LLM(cfg)
    llm.backend.client = httpx.Client(transport=httpx.MockTransport(handler))
    return llm


def reply(text="ok", **extra):
    return httpx.Response(200, json={"message": {"role": "assistant", "content": text}, "prompt_eval_count": 11,
                                     "eval_count": 3, "done_reason": "stop", **extra})


def test_request_body_and_usage():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return reply("B")

    llm = make_llm(handler)
    r = llm.chat("question?", images=[np.zeros((8, 8, 3), np.uint8)], system="sys")
    assert r.text == "B" and r.input_tokens == 11 and r.output_tokens == 3 and r.cost_usd == 0.0
    assert seen["model"] == "qwen3-vl:8b" and seen["think"] is False and seen["stream"] is False
    assert seen["options"] == {"temperature": 0, "seed": 42, "num_ctx": 16384, "num_predict": 123}
    sys_msg, user = seen["messages"]
    assert sys_msg == {"role": "system", "content": "sys"}
    assert user["content"] == "question?" and len(user["images"]) == 1 and not user["images"][0].startswith("data:")


def test_text_only_call_has_no_images_field():
    seen = {}
    llm = make_llm(lambda req: (seen.update(json.loads(req.content)), reply())[1], model="qwen3:8b")
    llm.chat("hi")
    assert "images" not in seen["messages"][-1]


def test_per_model_override():
    cfg = load_config(overrides={"llm": {"provider": "ollama", "model": "qwen3:8b",
                                         "ollama": {"num_ctx": 16384, "models": {"qwen3:8b": {"num_ctx": 8192}}}}})
    assert LLM(cfg).backend.options["num_ctx"] == 8192


def test_think_rejected_is_retried_without_it():
    bodies = []

    def handler(req):
        b = json.loads(req.content)
        bodies.append(b)
        if "think" in b:
            return httpx.Response(400, json={"error": "model does not support thinking"})
        return reply("fine")

    llm = make_llm(handler)
    assert llm.chat("x").text == "fine"
    assert "think" in bodies[0] and "think" not in bodies[1]
    llm.chat("y")
    assert "think" not in bodies[2]  # bir daha gönderilmez


def test_missing_model_is_clear_error():
    llm = make_llm(lambda req: httpx.Response(404, json={"error": "model 'qwen3-vl:8b' not found"}))
    with pytest.raises(LLMError, match="ollama pull qwen3-vl:8b"):
        llm.chat("x")


def test_think_block_is_stripped():
    llm = make_llm(lambda req: reply("<think>long reasoning</think>\n{\"answer\": \"C\"}"))
    obj, _ = llm.chat_json("q")
    assert obj == {"answer": "C"}


def test_connection_error_is_retryable():
    llm = make_llm(lambda req: reply())
    assert llm.backend.is_retryable(httpx.ConnectError("refused"))
