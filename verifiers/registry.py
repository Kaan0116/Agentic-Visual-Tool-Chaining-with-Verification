"""Kategori -> Verifier eşlemesi.

verifiers/ altındaki Verifier alt sınıfları otomatik bulunur. Elle kayıt için
register(MyVerifier()) da kullanılabilir (elle kayıt otomatiği ezer).
"""
from __future__ import annotations

import logging
import threading
from typing import Optional

from common.discovery import discover_subclasses
from common.types import Verifier

log = logging.getLogger(__name__)
_manual: dict[str, Verifier] = {}
_auto: Optional[dict[str, Verifier]] = None
_lock = threading.Lock()  # paralel koşu (agent.run --workers): yarım dolu sözlük görülmesin


def register(verifier: Verifier) -> None:
    _manual[verifier.category] = verifier


def _discover() -> dict[str, Verifier]:
    global _auto
    with _lock:
        if _auto is None:
            found: dict[str, Verifier] = {}
            for cls in discover_subclasses("verifiers", Verifier):
                try:
                    v = cls()
                except Exception as e:  # noqa: BLE001
                    log.warning("%s örneklenemedi: %s", cls.__name__, e)
                    continue
                if v.category:
                    found[v.category] = v
            _auto = found
    return _auto


def get_verifier(category: str) -> Optional[Verifier]:
    """config verifiers.second_look açıksa kategori verifier'ı SecondLookVerifier ile sarılır (v4 ablation kolu)."""
    v = _manual.get(category) or _discover().get(category)
    if v is not None:
        from verifiers.second_look import SecondLookVerifier, enabled
        if enabled():
            return SecondLookVerifier(v)
    return v


def all_verifiers() -> dict[str, Verifier]:
    return {**_discover(), **_manual}
