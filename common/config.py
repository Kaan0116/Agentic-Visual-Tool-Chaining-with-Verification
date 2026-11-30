"""config.yaml + .env yükleme."""
from __future__ import annotations

import copy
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


def load_config(path: Optional[str | Path] = None, overrides: Optional[dict] = None) -> dict:
    """Sıra: path argümanı > VTC_CONFIG ortam değişkeni > repo kökündeki config.yaml."""
    p = Path(path or os.getenv("VTC_CONFIG") or DEFAULT_CONFIG)
    cfg = {}
    if p.exists():
        with open(p, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    return deep_merge(cfg, overrides)


def resolve_path(p: str | Path) -> Path:
    """Göreli yolları repo köküne göre çöz."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p
