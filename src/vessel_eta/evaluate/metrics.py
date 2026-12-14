"""Error measures (DK v3.1 section 4). Errors are prediction − truth in hours; bands are by true hours to arrival."""

from __future__ import annotations

import numpy as np
import pandas as pd


def bands(y: pd.Series, bins: list[float]) -> pd.Series:
    return pd.cut(y, bins)


def score(e: pd.Series) -> pd.Series:
    """n, median |error|, MAE, bias, 90th percentile |error| and share within ±2 h."""
    e = pd.Series(e).dropna()
    if not len(e):
        return pd.Series({"n": 0.0, "median_abs": np.nan, "MAE": np.nan, "bias": np.nan, "p90_abs": np.nan, "within_2h": np.nan})
    a = e.abs()
    return pd.Series(
        {
            "n": float(len(e)),
            "median_abs": a.median(),
            "MAE": a.mean(),
            "bias": e.mean(),
            "p90_abs": a.quantile(0.9),
            "within_2h": (a <= 2).mean(),
        }
    )


def by_band(d: pd.DataFrame, pred: pd.Series, bin_edges: list[float]) -> pd.DataFrame:
    """score() per band of true hours to arrival, where `pred` exists."""
    b = bands(d.y, bin_edges)
    rows = {str(c): score((pred - d.y)[b == c]) for c in b.cat.categories}
    return pd.DataFrame(rows).T.rename_axis("band")


def band_score(d: pd.DataFrame, pred: pd.Series, bin_edges: list[float]) -> float:
    """Mean over bands of the median |error|: every band counts the same."""
    return float(by_band(d, pred, bin_edges)["median_abs"].mean())


def rel_score(d: pd.DataFrame, pred: pd.Series, bin_edges: list[float], floor_h: float = 0.25) -> float:
    """Mean over bands of median |error| ÷ the rule's median |error| on the same moments (1.0 = as good as the rule).

    Both are floored at `floor_h`, so a near-perfect rule in one band cannot dominate.
    """
    g = (
        pd.DataFrame({"e": (pred - d.y).abs(), "r": (d.base_rule - d.y).abs(), "band": bands(d.y, bin_edges)})
        .groupby("band", observed=True)
        .median()
    )
    return float((g.e.clip(lower=floor_h) / g.r.clip(lower=floor_h)).mean())


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve by ranks (NaN when only one class)."""
    r = pd.Series(p).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan
