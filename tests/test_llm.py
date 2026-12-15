import json

import numpy as np
import pytest

from common.llm import LLM, JSONParseError, LLMError, parse_json, track_usage
from tests.mocks import mock_llm


def test_parse_json_variants():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('Sure!\n```json\n{"a": {"b": "x}"}}\n```') == {"a": {"b": "x}"}}
    assert parse_json('text before {"action": "answer"} after') == {"action": "answer"}
    with pytest.raises(JSONParseError):
        parse_json("no json here")
    with pytest.raises(JSONParseError):
        parse_json('{"a": 1')


def test_chat_logs_and_costs(tmp_path):
    llm, resp = mock_llm(["hello"], tmp_path)
    img = np.zeros((10, 10, 3), np.uint8)
    with track_usage() as u:
        r = llm.chat("question?", images=[img], system="sys", tag="t")
    assert r.text == "hello"
    assert r.cost_usd > 0 and u.n_calls == 1 and u.cost_usd == pytest.approx(r.cost_usd)
    assert resp.prompts[0] == ("sys", "question?", 1)
    rec = json.loads((tmp_path / "calls.jsonl").read_text(encoding="utf-8").strip())
    for k in ("time", "prompt_summary", "input_tokens", "output_tokens", "cost_usd", "latency_s"):
        assert k in rec
    assert rec["n_images"] == 1 and rec["ok"] is True


def test_chat_json_retries_on_bad_json(tmp_path):
    llm, resp = mock_llm(["not json", "```json\n{\"x\": 2}\n```"], tmp_path)
    obj, _ = llm.chat_json("give json")
    assert obj == {"x": 2}
    assert len(resp.prompts) == 2 and "could not be parsed" in resp.prompts[1][1]


def test_chat_json_gives_up_after_two_retries(tmp_path):
    llm, resp = mock_llm(["bad"], tmp_path)
    with pytest.raises(JSONParseError):
        llm.chat_json("give json", retries=2)
    assert len(resp.prompts) == 3


class _Transient(Exception):
    pass


def test_retry_with_backoff_then_success(tmp_path):
    llm, _ = mock_llm(["ok"], tmp_path, max_retries=3)
    calls = {"n": 0}
    orig = llm.backend.generate

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _Transient("rate limited")
        return orig(*a, **k)

    sleeps = []
    llm.backend.generate = flaky
    llm.backend.is_retryable = lambda e: isinstance(e, _Transient)
    llm._sleep = sleeps.append
    assert llm.chat("hi").text == "ok"
    assert calls["n"] == 3 and len(sleeps) == 2 and sleeps[1] >= sleeps[0] > 0
    lines = (tmp_path / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert [json.loads(line)["ok"] for line in lines] == [False, False, True]


def test_non_retryable_raises_llmerror(tmp_path):
    llm, _ = mock_llm(["ok"], tmp_path)

    def boom(*a, **k):
        raise ValueError("bad request")

    llm.backend.generate = boom
    with pytest.raises(LLMError):
        llm.chat("hi")


def test_disk_cache(tmp_path):
    # mock sağlayıcıda cache kapalı; cache mantığını doğrudan test et
    llm, resp = mock_llm(["a"], tmp_path)
    llm.cache_dir = tmp_path / "cache"
    llm.provider = "fake"  # cache'i etkinleştir
    r1 = llm.chat("p")
    r2 = llm.chat("p")
    assert r2.cached and r2.text == r1.text and len(resp.prompts) == 1


def test_cache_salt_separates_repeat_runs(tmp_path):
    llm, _ = mock_llm(["a"], tmp_path)
    k0 = llm._cache_key("s", "p", [], 10)
    llm.cfg = {**llm.cfg, "cache_salt": "r2"}
    k2 = llm._cache_key("s", "p", [], 10)
    llm.cfg = {**llm.cfg, "cache_salt": None}
    assert k2 != k0 and llm._cache_key("s", "p", [], 10) == k0  # salt yokken eski anahtarlar değişmez


def test_unknown_provider():
    with pytest.raises(ValueError):
        LLM({"llm": {"provider": "nope"}})
