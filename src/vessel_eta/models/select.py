"""Choosing the single prediction on validation (DK v3.1): residual, direct, three residual→direct blends or the mixture,
times the near-port options (models/handover.py), scored by `select_by` (relative to the rule by default)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..config import FeatureCfg, ModelCfg
from ..evaluate.metrics import band_score, rel_score
from . import handover

MIXES: list[tuple[Any, Any]] = [(None, None), ("dir", None), (6, 24), (12, 48), (24, 72), ("mix", None)]
Candidate = tuple[Any, Any, str, float | None]


def candidates(cfg: ModelCfg) -> list[Candidate]:
    return [(lo, hi, near, g) for lo, hi in MIXES for near, g in handover.options(cfg)]


def blend(d: pd.DataFrame, c: Candidate, fcfg: FeatureCfg) -> pd.Series:
    lo, hi, near, g = c
    if lo is None:
        p = d.p_res.to_numpy()
    elif lo == "dir":
        p = d.p_dir.to_numpy()
    elif lo == "mix":
        p = d.p_mix.to_numpy()
    else:
        w = ((d.p_res - lo) / (hi - lo)).clip(0, 1).to_numpy()
        p = (1 - w) * d.p_res.to_numpy() + w * d.p_dir.to_numpy()
    return pd.Series(handover.apply(d, p, (near, g), fcfg), index=d.index)


def describe(c: Candidate) -> str:
    lo, hi, near, g = c
    s = (
        "residual only"
        if lo is None
        else "direct only"
        if lo == "dir"
        else "two-scenario mixture"
        if lo == "mix"
        else f"residual, moving to direct between {lo} and {hi} h"
    )
    n = near if g is None else f"if {near} {g:g}" + (" h" if near == "model under" else "")
    return s + f"; distance ÷ speed near port (no reported ETA): {n}"


def choose(v: pd.DataFrame, cfg: ModelCfg, fcfg: FeatureCfg, bins: list[float]) -> tuple[Candidate, dict[str, float]]:
    """Best candidate on validation and every candidate's score (lower is better)."""
    if cfg.select_by == "relative":

        def score(p: pd.Series) -> float:
            return rel_score(v, p, bins, cfg.rel_floor_h)
    else:

        def score(p: pd.Series) -> float:
            return band_score(v, p, bins)

    sc = {describe(c): score(blend(v, c, fcfg)) for c in candidates(cfg)}
    best = min(candidates(cfg), key=lambda c: np.nan_to_num(sc[describe(c)], nan=np.inf))
    return best, sc
