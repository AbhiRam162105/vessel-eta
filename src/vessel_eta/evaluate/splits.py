"""Rolling-origin split by arrival time (DK v3.1 section 3).

The latest `test_frac` of arrivals is cut into `n_folds` consecutive test periods. Fold k trains on arrivals before its test
period starts; the latest `val_frac` of those is validation. A voyage (arrival id) belongs to exactly one of train / val / test
within a fold, and its moments go with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import SplitCfg


@dataclass
class Fold:
    k: int
    test_from: pd.Timestamp
    test_to: pd.Timestamp | None
    val_from: pd.Timestamp
    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray


def edges(arrived: pd.Series, cfg: SplitCfg) -> list[pd.Timestamp]:
    return [pd.Timestamp(x) for x in arrived.quantile(np.linspace(1 - cfg.test_frac, 1, cfg.n_folds + 1))]


def assign(arr: pd.DataFrame, cfg: SplitCfg) -> pd.Series:
    """Test period of every arrival (−1 = never tested)."""
    e = edges(arr.target, cfg)
    fold = pd.Series(-1, index=arr.index)
    for k in range(cfg.n_folds):
        m = (arr.target >= e[k]) & ((arr.target < e[k + 1]) if k < cfg.n_folds - 1 else True)
        fold[m] = k
    return fold


def folds(arr: pd.DataFrame, cfg: SplitCfg) -> list[Fold]:
    """Train / validation / test arrival ids per fold (`arr` has id and target)."""
    e = edges(arr.target, cfg)
    fold = assign(arr, cfg)
    out = []
    for k in range(cfg.n_folds):
        pool = arr[arr.target < e[k]]
        vfrom = pd.Timestamp(pool.target.quantile(1 - cfg.val_frac)) if len(pool) else e[k]
        out.append(
            Fold(
                k,
                e[k],
                e[k + 1] if k < cfg.n_folds - 1 else None,
                vfrom,
                pool.id[pool.target < vfrom].to_numpy(),
                pool.id[pool.target >= vfrom].to_numpy(),
                arr.id[fold == k].to_numpy(),
            )
        )
    return out


def shuttles(arr: pd.DataFrame, ship_days: pd.DataFrame, before: pd.Timestamp, calls_per_day: float) -> set[int]:
    """Ships with ≥ `calls_per_day` arrivals per day seen, counting only arrivals and days before `before`."""
    a = arr[arr.target < before]
    days = ship_days[ship_days.date < before].groupby("mmsi").size()
    per_day = a.groupby("mmsi").size() / days.reindex(a.mmsi.unique()).reindex(a.groupby("mmsi").size().index)
    return set(per_day.index[per_day >= calls_per_day].tolist())
