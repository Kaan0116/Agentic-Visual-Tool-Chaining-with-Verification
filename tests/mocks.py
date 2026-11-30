"""Testler için sahte araçlar, verifier ve senaryolu LLM.
Kişi B/C'nin gerçek araç/verifier'ları gelmeden loop'u uçtan uca çalıştırmaya yarar."""
from __future__ import annotations

import json
import time

import numpy as np

from common.llm import LLM
from common.types import Item, Observation, Tool, Verifier, VerifyResult


class MockCountTool(Tool):
    name = "count_blobs"
    description = "Count bright blobs after thresholding. Returns data.count."
    params_schema = {"type": "object",
                     "properties": {"threshold": {"type": "integer", "minimum": 0, "maximum": 255}},
                     "required": ["threshold"]}

    def __init__(self, count: int = 7):
        self.count = count
        self.calls = 0

    def run(self, image, threshold):
        self.calls += 1
        return Observation(text=f"found {self.count} blobs (threshold={threshold})", data={"count": self.count})


class MockCropTool(Tool):
    name = "crop"
    description = "Crop a rectangle from the working image."
    params_schema = {"type": "object",
                     "properties": {k: {"type": "integer", "minimum": 0} for k in ("x", "y", "w", "h")},
                     "required": ["x", "y", "w", "h"]}

    def run(self, image, x, y, w, h):
        out = image[y:y + h, x:x + w]
        return Observation(text=f"cropped to {out.shape[1]}x{out.shape[0]}", image=out)


class FailingTool(Tool):
    name = "explode"
    description = "Always raises."
    params_schema = {"type": "object", "properties": {}}

    def run(self, image):
        raise RuntimeError("boom")


class SlowTool(Tool):
    name = "slow"
    description = "Sleeps."
    params_schema = {"type": "object", "properties": {}}

    def run(self, image):
        time.sleep(2)
        return Observation(text="done")


class MockCountVerifier(Verifier):
    """Aday cevap, trace'teki son count_blobs sonucuyla eşleşirse onaylar."""
    category = "counting"

    def __init__(self):
        self.seen_items: list[Item] = []

    def verify(self, item, image, candidate, trace):
        self.seen_items.append(item)
        counts = [s.data["count"] for s in trace if "count" in s.data]
        if not counts:
            return VerifyResult(ok=False, reason="no counting evidence in the trace; run a counting tool")
        if candidate.strip() == str(counts[-1]):
            return VerifyResult(ok=True, reason="matches tool count", evidence={"count": counts[-1]})
        return VerifyResult(ok=False, reason=f"tool counted {counts[-1]}, candidate is {candidate}",
                            suggested_answer=str(counts[-1]))


class ScriptedResponder:
    """Sırayla verilen cevapları döndürür; gelen promptları kaydeder."""

    def __init__(self, responses):
        self.responses = [r if isinstance(r, str) else json.dumps(r) for r in responses]
        self.prompts: list[tuple] = []

    def __call__(self, system, prompt, n_images):
        self.prompts.append((system, prompt, n_images))
        i = min(len(self.prompts) - 1, len(self.responses) - 1)
        return self.responses[i]


def mock_llm(responses, tmp_path=None, **cfg) -> tuple[LLM, ScriptedResponder]:
    resp = ScriptedResponder(responses)
    config = {"llm": {"provider": "mock", "model": "mock-vlm",
                      "log_path": str(tmp_path / "calls.jsonl") if tmp_path else None, **cfg},
              "pricing": {"mock-vlm": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}}
    return LLM(config, mock_responder=resp), resp


def make_item(tmp_path, category="counting", answer="7", options=None) -> Item:
    from common.images import save_image

    img = np.zeros((60, 80, 3), np.uint8)
    img[10:20, 10:20] = 255
    p = tmp_path / "img.png"
    save_image(p, img)
    meta = {"options": options} if options else {}
    return Item(id="t_1", image_path=str(p), question="How many blobs?", answer=answer,
                category=category, meta=meta)
