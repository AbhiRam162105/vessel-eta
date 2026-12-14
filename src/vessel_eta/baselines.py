"""The simple ETAs the model is compared with and starts from.

* naive: distance ÷ speed (speed ≥ 3 kn);
* reported: the crew's ETA when valid and naming this port (features/reported_eta.py);
* rule (DK v3.1 base): naive when it says under `naive_near_h`, else reported, else naive, else distance at `fallback_kn`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FeatureCfg
from .util import KN_TO_KMH

BASE_SOURCES = ["naive near", "reported", "naive", "fallback speed"]


def add(ds: pd.DataFrame, cfg: FeatureCfg) -> pd.DataFrame:
    """Adds base_rule and base_src (0–3, see BASE_SOURCES). Needs naive_h, rep_h and dist_km."""
    near = ds.naive_h < cfg.naive_near_h
    has_rep, has_naive = ds.rep_h.notna(), ds.naive_h.notna()
    ds["base_rule"] = np.where(
        near, ds.naive_h, np.where(has_rep, ds.rep_h, np.where(has_naive, ds.naive_h, ds.dist_km / (cfg.fallback_kn * KN_TO_KMH)))
    )
    ds["base_src"] = np.select([near, has_rep, has_naive], [0, 1, 2], 3)
    return ds


def methods(d: pd.DataFrame) -> dict[str, pd.Series]:
    """Every baseline and model prediction present in `d`, by report name."""
    cols = {
        "naive": "naive_h",
        "reported": "rep_h",
        "rule": "base_rule",
        "residual": "p_res",
        "direct": "p_dir",
        "mixture": "p_mix",
        "model": "p_model",
    }
    return {k: d[c] for k, c in cols.items() if c in d}
