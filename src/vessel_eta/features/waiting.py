"""Waiting outside the port: the feature (waiting now, hours waited) and the wait labels (targets only, never features)."""

from __future__ import annotations

import pandas as pd

from ..config import FeatureCfg

COLUMNS = ["waiting_now", "waited_h", "at_anchor"]
TARGETS = ["wait_left_h", "will_wait"]


def add(ds: pd.DataFrame, cfg: FeatureCfg) -> pd.DataFrame:
    """waiting_now = stopped within `wait_ring_km` of the port, outside every port's cells (rows sorted by id, ts)."""
    slot_h = cfg.slot_min / 60
    ds["waiting_now"] = ds.stopped & ds.in_port.isna() & (ds.dist_km <= cfg.wait_ring_km)
    ds["waited_h"] = ds.waiting_now.astype(float).groupby(ds.id).cumsum() * slot_h
    ds["at_anchor"] = (ds.status == 1).astype(float)
    return ds


def add_targets(ds: pd.DataFrame, cfg: FeatureCfg) -> pd.DataFrame:
    """wait_left_h: hours of waiting still ahead before arrival; will_wait: at least `wait_min_h` of it (uses the future: labels only)."""
    wn = ds.waiting_now.astype(float)[::-1]
    ds["wait_left_h"] = wn.groupby(ds.id[::-1]).cumsum()[::-1] * cfg.slot_min / 60
    ds["will_wait"] = (ds.wait_left_h >= cfg.wait_min_h).astype(float)
    return ds
