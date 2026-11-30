"""Step/Result + diske yazma.

runs/<run_id>/<item_id>.json        -> item (gold dahil) + Result + tüm adımlar
runs/<run_id>/images/<item_id>/     -> adımlarda üretilen ara görseller
runs/<run_id>/summary.jsonl         -> item başına tek satır özet (eval için)
runs/<run_id>/config.json           -> koşunun config anlık görüntüsü
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from common.config import resolve_path
from common.images import save_image
from common.types import Item, Result, Step, VerifyResult

__all__ = ["Step", "Result", "TraceWriter", "load_trace", "new_run_id"]


def new_run_id(tag: str = "agent") -> str:
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{tag}"


def _json_default(o):
    if is_dataclass(o):
        return asdict(o)
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size <= 1000 else f"<ndarray shape={o.shape}>"
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return repr(o)


def safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


class TraceWriter:
    def __init__(self, run_id: str, runs_dir: str | Path = "runs"):
        self.run_id = run_id
        self.dir = resolve_path(runs_dir) / safe_name(run_id)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def save_step_image(self, item_id: str, step_idx: int, img: np.ndarray) -> str:
        rel = Path("images") / safe_name(item_id) / f"step_{step_idx:02d}.png"
        save_image(self.dir / rel, img)
        return rel.as_posix()

    def write_config(self, cfg: dict) -> None:
        (self.dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2,
                                                         default=_json_default), encoding="utf-8")

    def write(self, item: Item, result: Result) -> Path:
        rec = {"run_id": self.run_id, "item": asdict(item), "result": asdict(result)}
        path = self.dir / f"{safe_name(item.id)}.json"
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
        summary = {"item_id": item.id, "category": item.category, "final_answer": result.final_answer,
                   "gold": item.answer, "stopped_by": result.stopped_by, "n_steps": len(result.steps),
                   "n_calls": result.n_calls, "cost_usd": round(result.cost_usd, 6)}
        with self._lock, open(self.dir / "summary.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        return path


def load_trace(path: str | Path) -> tuple[Item, Result]:
    """Hata analizi için: JSON trace'i tekrar dataclass'lara çevir."""
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    item = Item(**rec["item"])
    r = dict(rec["result"])
    steps = []
    for s in r.pop("steps"):
        v = s.get("verifier")
        s["verifier"] = VerifyResult(**v) if v else None
        steps.append(Step(**s))
    return item, Result(steps=steps, **r)


def result_summary(result: Result, gold: Optional[str] = None) -> str:
    g = f" | gold={gold!r}" if gold is not None else ""
    return (f"{result.item_id}: final={result.final_answer!r}{g} | stopped_by={result.stopped_by} | "
            f"steps={len(result.steps)} | calls={result.n_calls} | ${result.cost_usd:.4f}")
