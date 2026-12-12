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


# ---------------------------------------------------------------- v4: JSON modu ve bağlam uyarısı
def test_json_mode_sends_format_only_for_json_calls():
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return reply('{"a": 1}')

    llm = make_llm(handler, json_mode=True)
    obj, _ = llm.chat_json("give json")
    llm.chat("free text")
    assert obj == {"a": 1}
    assert bodies[0]["format"] == "json" and "format" not in bodies[1]


def test_json_mode_off_by_config():
    bodies = []
    llm = make_llm(lambda req: (bodies.append(json.loads(req.content)), reply('{"a": 1}'))[1])
    llm.chat_json("give json")
    assert "format" not in bodies[0]


def test_json_mode_in_cache_key_only_when_on():
    llm = make_llm(lambda req: reply(), json_mode=True)
    k_plain = llm._cache_key("s", "p", [], 10)
    assert llm._cache_key("s", "p", [], 10, json_mode=False) == k_plain  # eski anahtarlar değişmez
    assert llm._cache_key("s", "p", [], 10, json_mode=True) != k_plain


def test_json_mode_ignored_by_other_providers(tmp_path):
    from tests.mocks import mock_llm
    llm, _ = mock_llm(['{"a": 1}'], tmp_path)
    assert llm.json_mode is False
    assert llm.chat_json("x")[0] == {"a": 1}


def test_baseline_reasoning_call_uses_json_mode():
    from baseline.baseline import answer_full
    from common.types import Item
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return reply('{"thought": "t", "answer": "B"}')

    llm = make_llm(handler, json_mode=True)
    it = Item(id="chart_x", image_path="", question="Q?", answer="", category="chart",
              meta={"options": {"A": "1", "B": "2"}})
    ans, thought, _ = answer_full(it, image=np.zeros((8, 8, 3), np.uint8), llm=llm, reasoning=True,
                                  config={"baseline": {"reasoning": True}})
    assert ans == "B" and bodies[0]["format"] == "json"


def test_ctx_near_limit_is_logged(tmp_path, caplog):
    log_path = tmp_path / "calls.jsonl"
    cfg = {"llm": {"provider": "ollama", "model": "qwen3-vl:8b", "log_path": str(log_path), "cache_dir": None,
                   "max_retries": 0, "ollama": {"num_ctx": 1000}}}
    llm = LLM(cfg)
    llm.backend.client = httpx.Client(transport=httpx.MockTransport(lambda req: reply("x", prompt_eval_count=990)))
    with caplog.at_level("WARNING"):
        llm.chat("long prompt", tag="planner:ocr_1:s3")
    rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["ctx_near_limit"] is True and rec["num_ctx"] == 1000
    assert any("num_ctx" in m for m in caplog.messages)
    llm.backend.client = httpx.Client(transport=httpx.MockTransport(lambda req: reply("x", prompt_eval_count=100)))
    llm.chat("short prompt")
    assert "ctx_near_limit" not in json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    from eval.cost_report import summarize_log
    assert summarize_log(log_path)["total"]["ctx_near_limit"] == 1
