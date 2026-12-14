"""Evaluate stage: rebuild a run's report from its saved test predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..config import load_config
from . import report


def run(run_dir: Path) -> dict[str, Any]:
    """Recompute every table of `run_dir` (e.g. after changing the report code) without retraining."""
    cfg = load_config(run_dir / "config.yaml")
    te = pd.read_parquet(run_dir / "test_predictions.parquet")
    waited = te.groupby("id").waited.first()
    return report.write(run_dir, te, waited, cfg.evaluate.bins, cfg.split.n_folds, cfg.evaluate.reference)
