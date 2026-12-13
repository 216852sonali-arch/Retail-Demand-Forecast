"""File-based model registry: versioned runs + a ``production`` alias (no pickle, JSON/pt only)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from retail_forecast.logging_utils import get_logger

log = get_logger(__name__)


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S")


class ModelRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.runs_dir = self.root / "runs"

    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def create_run(self, run_id: str | None = None) -> tuple[str, Path]:
        run_id = run_id or new_run_id()
        d = self.run_dir(run_id)
        d.mkdir(parents=True, exist_ok=False)
        return run_id, d

    def write_metadata(self, run_id: str, metadata: dict[str, Any]) -> None:
        (self.run_dir(run_id) / "metadata.json").write_text(
            json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    def read_metadata(self, run_id: str) -> dict[str, Any]:
        return json.loads((self.run_dir(run_id) / "metadata.json").read_text(encoding="utf-8"))

    def list_runs(self) -> list[str]:
        return sorted(p.name for p in self.runs_dir.glob("run_*") if p.is_dir()) if self.runs_dir.exists() else []

    def production_run_id(self) -> str | None:
        ptr = self.root / "production.json"
        if not ptr.exists():
            return None
        return json.loads(ptr.read_text(encoding="utf-8"))["run_id"]

    def promote(self, run_id: str) -> None:
        if not (self.run_dir(run_id) / "metadata.json").exists():
            raise FileNotFoundError(f"Unknown run {run_id}")
        ptr = self.root / "production.json"
        tmp = ptr.with_suffix(".tmp")
        tmp.write_text(json.dumps({"run_id": run_id,
                                   "promoted_at_utc": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
        os.replace(tmp, ptr)  # atomic pointer swap
        log.info("model promoted", extra={"run_id": run_id})

    def production_metadata(self) -> dict[str, Any] | None:
        rid = self.production_run_id()
        return self.read_metadata(rid) if rid else None


def promotion_decision(candidate: dict[str, Any], production: dict[str, Any] | None,
                       max_degradation: float, min_improvement_vs_baseline: float) -> tuple[bool, str]:
    """Gate on held-out TEST WAPE of the serving model (lower is better)."""
    cand = candidate["metrics"]["test"][candidate["serving_model"]]["wape"]
    base = candidate["metrics"]["test"]["seasonal_naive"]["wape"]
    if cand > base * (1 - min_improvement_vs_baseline):
        return False, (f"candidate WAPE {cand:.2f}% does not beat seasonal-naive {base:.2f}% "
                       f"by the required {min_improvement_vs_baseline:.0%}")
    if production is None:
        return True, "no production model: first promotion"
    prod = production["metrics"]["test"][production["serving_model"]]["wape"]
    if cand > prod * (1 + max_degradation):
        return False, f"candidate WAPE {cand:.2f}% is worse than production {prod:.2f}% beyond tolerance"
    return True, f"candidate WAPE {cand:.2f}% vs production {prod:.2f}% within tolerance"
