"""config.yaml + .env yükleme."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import os
from pathlib import Path
from typing import Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"

try:  # .env opsiyonel
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


def deep_merge(base: dict, override: Optional[dict]) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


_RUNTIME_OVERRIDES: dict = {}
_RUNTIME_PATH: Optional[str] = None


@contextmanager
def runtime_overrides(overrides: Optional[dict] = None, path: Optional[str | Path] = None):
    """Bir CLI koşusu boyunca (ör. --provider mock, --model X, --config my.yaml) argümansız TÜM load_config()
    çağrılarına uygulanır. Verifier'lar config'i kendileri okur (verifier_llm); böylece planner ile aynı
    modeli/sağlayıcıyı kullanırlar. Çıkışta eski hal geri gelir (testler birbirini etkilemesin)."""
    global _RUNTIME_OVERRIDES, _RUNTIME_PATH
    old = (_RUNTIME_OVERRIDES, _RUNTIME_PATH)
    _RUNTIME_OVERRIDES = deep_merge(_RUNTIME_OVERRIDES, overrides)
    _RUNTIME_PATH = str(path) if path else _RUNTIME_PATH
    try:
        yield
    finally:
        _RUNTIME_OVERRIDES, _RUNTIME_PATH = old


def load_config(path: Optional[str | Path] = None, overrides: Optional[dict] = None) -> dict:
    """Sıra: path argümanı > runtime_overrides(path=...) > VTC_CONFIG ortam değişkeni > repo kökündeki
    config.yaml. Üstüne sırayla runtime_overrides ve `overrides` uygulanır."""
    p = Path(path or _RUNTIME_PATH or os.getenv("VTC_CONFIG") or DEFAULT_CONFIG)
    return deep_merge(deep_merge(_read_yaml(p), _RUNTIME_OVERRIDES), overrides)


def _read_yaml(p: Path, depth: int = 0) -> dict:
    """YAML oku; "extends: <dosya>" varsa (bu dosyaya göre göreli) önce onu yükleyip üstüne birleştir."""
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("extends", None)
    if base and depth < 5:
        bp = Path(base)
        bp = bp if bp.is_absolute() else (p.parent / bp)
        if not bp.exists():
            bp = resolve_path(base)
        cfg = deep_merge(_read_yaml(bp, depth + 1), cfg)
    return cfg


def resolve_path(p: str | Path) -> Path:
    """Göreli yolları repo köküne göre çöz."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p
