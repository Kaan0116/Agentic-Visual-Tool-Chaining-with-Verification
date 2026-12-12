"""verifier_check betiklerinin ortak CLI'ı (v4): Ollama/Qwen ile, dev bölmesinde, second look açık/kapalı ölçüm.

    python -m experiments.verifier_check.ocr_gold_check --config configs/kaggle.yaml --split dev
    python -m experiments.verifier_check.ocr_gold_check --config configs/kaggle.yaml --split dev --second-look

--llm-model verilmezse verifier'lar sistemdeki modellerini kullanır (config: verifiers.llm_model / text_model;
Ollama varsayılanı qwen3-vl:8b-instruct + qwen3:8b). Verilirse eski davranış: tüm LLM çağrıları o modelle.
--second-look: kategori verifier'ı SecondLookVerifier ile sarılır (aynı VLM'le 2 okuma; bağımsız DEĞİL).
"""
from __future__ import annotations

import contextlib

from common.config import load_config, runtime_overrides
from common.dataset import load_items
from common.splits import load_split


def add_args(ap, default_split: str = "dev") -> None:
    ap.add_argument("--config", default=None, help="ör. configs/kaggle.yaml")
    ap.add_argument("--provider", default=None, help="config'teki llm.provider'ı ez (ör. ollama, mock)")
    ap.add_argument("--llm-model", default=None, help="tüm verifier LLM çağrıları bu modelle (varsayılan: config)")
    ap.add_argument("--split", default=default_split, choices=["dev", "test", "all"],
                    help="varsayılan dev: eşikler test bölmesine dokunmadan ölçülür")
    ap.add_argument("--second-look", action="store_true", help="verifiers.second_look açık (ablation kolu)")


@contextlib.contextmanager
def session(args):
    """Betik boyunca config geçersiz kılmaları (verifier'ların kendi load_config çağrıları da görür)."""
    over: dict = {}
    if args.provider:
        over["llm"] = {"provider": args.provider}
    if args.second_look:
        over["verifiers"] = {"second_look": True}
    with runtime_overrides(over or None, args.config):
        yield load_config()


def make_llm(args, cfg):
    """--llm-model verildiyse o modelle bir LLM, yoksa None (verifier kendi modelini seçer)."""
    if not args.llm_model:
        return None
    from common.llm import LLM
    c = dict(cfg)
    c["llm"] = {**cfg["llm"], "model": args.llm_model}
    return LLM(c)


def wrap(verifier, args, llm=None):
    if not args.second_look:
        return verifier
    from verifiers.second_look import SecondLookVerifier
    return SecondLookVerifier(verifier, llm=llm)


def items_for(category: str, split: str, **kw):
    ids = None if split == "all" else load_split(split)
    return load_items(categories=[category], ids=ids, **kw)


def tag_for(args, default: str) -> str:
    t = default
    if args.second_look:
        t += "_2look"
    return f"{args.split}_{t}"
