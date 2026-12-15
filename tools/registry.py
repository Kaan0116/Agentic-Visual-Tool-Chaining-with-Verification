"""Araç kaydı: tools/ altındaki tüm Tool alt sınıflarını otomatik bulur.

    from tools.registry import all_tools, get_tool, tool_specs
    get_tool("crop").run(img, x1=0, y1=0, x2=100, y2=50)

agent/executor.py aynı keşfi (common.discovery) kullanır; bu modül araçları ajan dışında
(verifier'lar, testler, notebook'lar) kullanmak için.
"""
from __future__ import annotations

import logging
import threading
from typing import Optional

from common.discovery import discover_subclasses
from common.types import Tool

log = logging.getLogger(__name__)
_tools: Optional[dict[str, Tool]] = None
_lock = threading.Lock()  # paralel koşu: yarım dolu sözlük görülmesin


def all_tools() -> dict[str, Tool]:
    global _tools
    with _lock:
        if _tools is None:
            found: dict[str, Tool] = {}
            for cls in discover_subclasses("tools", Tool):
                if not getattr(cls, "name", ""):
                    continue
                try:
                    t = cls()
                except Exception as e:  # noqa: BLE001
                    log.warning("Araç %s örneklenemedi: %s", cls.__name__, e)
                    continue
                if t.name in found:
                    log.warning("Aynı isimli iki araç: %s", t.name)
                found[t.name] = t
            _tools = found
    return dict(_tools)


def get_tool(name: str) -> Tool:
    tools = all_tools()
    if name not in tools:
        raise KeyError(f"bilinmeyen araç: {name!r}. Geçerli: {sorted(tools)}")
    return tools[name]


def tool_specs() -> list[dict]:
    return [t.spec() for t in all_tools().values()]
