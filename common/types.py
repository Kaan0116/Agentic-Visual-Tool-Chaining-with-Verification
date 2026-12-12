"""Ortak arayüz sözleşmesi.

Mevcut alan/imzalar DEĞİŞTİRİLMEMELİ. Sonradan eklenen alanların hepsi
varsayılan değerlidir ve sondadır (geriye uyumlu); "EK:" ile işaretlidir.

Sınıflar burada tanımlanır; tools/base.py, verifiers/base.py ve
agent/trace.py bunları yeniden dışa aktarır.
"""
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class Item:  # veri seti örneği
    id: str
    image_path: str
    question: str
    answer: str  # gold cevap
    category: str  # "ocr" | "counting" | "chart"
    meta: dict = field(default_factory=dict)  # VTC-Bench: options, gt_toolchain, index


@dataclass
class Observation:  # bir aracın çıktısı
    text: str = ""  # insan/LLM okunabilir özet
    image: Optional[np.ndarray] = None  # üretilen yeni görsel (varsa)
    data: dict = field(default_factory=dict)  # yapılandırılmış sonuç (sayı, bbox, metin...)


class Tool:  # tools/base.py
    name: str = ""
    description: str = ""  # planner'a gösterilecek kısa açıklama
    params_schema: dict = {"type": "object", "properties": {}}  # JSON-schema benzeri
    # EK (v4, koordinat çerçevesi; bkz. tools/_frame.py): çıktı verisindeki koordinatların yolu -> türü
    # ({"objects[].bbox": "box"}) ve norm1000 çerçevesinde planner'a gösterilecek açıklama ("" = description)
    output_frames: dict = {}
    description_norm1000: str = ""

    def run(self, image: np.ndarray, **params) -> Observation:
        raise NotImplementedError

    # EK: planner'a verilecek araç tanımı
    def spec(self) -> dict:
        return {"name": self.name, "description": self.description,
                "params_schema": self.params_schema}


@dataclass
class VerifyResult:  # verifiers/base.py
    ok: bool
    reason: str
    evidence: dict = field(default_factory=dict)
    suggested_answer: Optional[str] = None


class Verifier:
    category: str = ""

    def verify(self, item: Item, image: np.ndarray, candidate: str, trace: list) -> VerifyResult:
        raise NotImplementedError


@dataclass
class Step:  # agent/trace.py
    idx: int
    thought: str
    tool: str  # araç adı | "answer" | "invalid" | "error"
    params: dict
    observation_text: str
    verifier: Optional[VerifyResult] = None
    # EK alanlar:
    data: dict = field(default_factory=dict)  # Observation.data
    image_path: Optional[str] = None  # bu adımda üretilen görsel (run klasörüne göre)
    error: Optional[str] = None  # "invalid" | "repeat" | "tool_error" | "llm_error" | ...


@dataclass
class Result:
    item_id: str
    final_answer: str
    steps: list
    n_calls: int  # toplam LLM/VLM çağrısı
    cost_usd: float
    stopped_by: str  # "verified" | "max_steps" | "planner_stop" | EK: "error" | "unverifiable"
    meta: dict = field(default_factory=dict)  # EK: token sayıları, süre, model, ...


__all__ = ["Item", "Observation", "Tool", "VerifyResult", "Verifier", "Step", "Result"]
