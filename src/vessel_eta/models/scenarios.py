"""Two-scenario ETA (DK v3.1): "if it waits" and "if it doesn't", each with a range, and their mixture weighted by P(wait).

Each scenario's spread is the 10 / 50 / 90% of its log error on validation moments where that scenario really happened,
per band of its predicted hours; treated as a normal in log(hours + 0.5), the mixture's quantiles come from bisection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

PBINS = [0, 3, 6, 12, 24, 36, 48, 72, np.inf]
Z90 = 2.5631  # width of the normal 10–90% range in standard deviations
MIN_ROWS = 10


def spread_table(v: pd.DataFrame, pcol: str, mask: pd.Series, min_cal: int) -> np.ndarray:
    """10 / 50 / 90% of log error per band of predicted hours (rows = PBINS bands)."""
    vv = v[mask]
    if len(vv) < MIN_ROWS:
        vv = v  # tiny data: fall back to every validation moment
    e = np.log((vv.y + 0.5) / (vv[pcol] + 0.5)).to_numpy()
    b = pd.cut(vv[pcol], PBINS, include_lowest=True)
    allq = np.quantile(e, [0.1, 0.5, 0.9]) if len(e) else np.zeros(3)
    return np.vstack(
        [np.quantile(e[(b == c).to_numpy()], [0.1, 0.5, 0.9]) if (b == c).sum() >= min_cal else allq for c in b.cat.categories]
    )


def scenario(d: pd.DataFrame, pcol: str, tab: np.ndarray, name: str) -> None:
    """Adds <name>_lo, <name>_hi (hours) and <name>_mu, <name>_sd (log space) to `d`."""
    codes = pd.cut(d[pcol], PBINS, include_lowest=True).cat.codes.to_numpy().clip(0)
    q = tab[codes]
    lp = np.log(d[pcol].to_numpy() + 0.5)
    d[f"{name}_lo"] = np.clip(np.exp(lp + q[:, 0]) - 0.5, 0, None)
    d[f"{name}_hi"] = np.exp(lp + q[:, 2]) - 0.5
    d[f"{name}_mu"] = lp + q[:, 1]
    d[f"{name}_sd"] = np.maximum((q[:, 2] - q[:, 0]) / Z90, 0.02)


def mix_quantile(d: pd.DataFrame, a: float) -> np.ndarray:
    """a-quantile of P(wait)·wait + (1 − P(wait))·no-wait, each normal in log(hours + 0.5); 40 bisection steps."""
    p, m0, s0, m1, s1 = (d[c].to_numpy() for c in ("p_wait", "nw_mu", "nw_sd", "w_mu", "w_sd"))
    lo, hi = np.minimum(m0 - 5 * s0, m1 - 5 * s1), np.maximum(m0 + 5 * s0, m1 + 5 * s1)
    for _ in range(40):
        mid = (lo + hi) / 2
        below = (1 - p) * ndtr((mid - m0) / s0) + p * ndtr((mid - m1) / s1) < a
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.clip(np.exp((lo + hi) / 2) - 0.5, 0, None)


def fit_tables(v: pd.DataFrame, min_cal: int) -> dict[str, list[list[float]]]:
    """Spread tables of both scenarios from validation predictions."""
    return {
        "nw": spread_table(v, "p_nw", v.will_wait == 0, min_cal).tolist(),
        "w": spread_table(v, "p_w", v.will_wait == 1, min_cal).tolist(),
    }


def apply(d: pd.DataFrame, tabs: dict[str, list[list[float]]]) -> None:
    """Scenario ranges and the mixture (p_mix, mix_lo, mix_hi) for predictions in `d`."""
    scenario(d, "p_nw", np.asarray(tabs["nw"]), "nw")
    scenario(d, "p_w", np.asarray(tabs["w"]), "w")
    d["p_mix"], d["mix_lo"], d["mix_hi"] = mix_quantile(d, 0.5), mix_quantile(d, 0.1), mix_quantile(d, 0.9)
