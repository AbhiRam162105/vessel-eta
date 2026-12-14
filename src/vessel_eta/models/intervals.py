"""80% interval, calibrated per band of predicted hours on validation (DK v3.1 `add_interval`), split into calibrate and apply.

Two methods per band; the one with the narrower median width on validation is kept:
* quantile: the 10% / 90% residual-quantile models, widened (or narrowed) by `qh` until 80% of validation falls inside
  (conformal level 0.8 × (1 + 1/n));
* spread: the 10th / 90th percentile of the model's own log error on validation.
A band with fewer than `min_cal` validation moments uses all of them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .scenarios import PBINS


def _prep(d: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=d.index)
    x["pband"] = pd.cut(d.p_model, PBINS, include_lowest=True)
    x["b"] = d.base_rule.clip(lower=0) + 0.5
    return x


def calibrate(v: pd.DataFrame, min_cal: int) -> list[dict[str, Any]]:
    """One row per predicted band: method and its parameters (needs y, p_model, base_rule, zl, zh)."""
    x = _prep(v)
    r = np.log((v.y + 0.5) / x.b)
    e = np.log((v.y + 0.5) / (v.p_model + 0.5))
    rows = []
    for band in x.pband.cat.categories:
        m = (x.pband == band).to_numpy()
        own = m.sum() >= min_cal
        if not own:
            m = np.ones(len(v), dtype=bool)
        n = int(m.sum())
        lev = min(1.0, 0.8 * (1 + 1 / max(n, 1)))
        zl, zh, rr, ee, bb, pm = (
            v.zl.to_numpy()[m],
            v.zh.to_numpy()[m],
            r.to_numpy()[m],
            e.to_numpy()[m],
            x.b.to_numpy()[m],
            v.p_model.to_numpy()[m],
        )
        qh = float(np.quantile(np.maximum(zl - rr, rr - zh), lev)) if n else 0.0
        e10, e90 = np.quantile(ee, [0.1, 0.9]) if n else (0.0, 0.0)
        w_q = float(np.median(bb * (np.exp(zh + qh) - np.exp(zl - qh)))) if n else np.inf
        w_s = float(np.median((pm + 0.5) * (np.exp(e90) - np.exp(e10)))) if n else np.inf
        rows.append(
            {
                "band": str(band),
                "lo": float(band.left),
                "hi": float(band.right),
                "val_moments": int((x.pband == band).sum()),
                "own_calibration": bool(own),
                "method": "quantile" if w_q < w_s else "spread",
                "qh": qh,
                "e10": float(e10),
                "e90": float(e90),
                "val_width_quantile": w_q,
                "val_width_spread": w_s,
            }
        )
    return rows


def apply(t: pd.DataFrame, table: list[dict[str, Any]], contain_point: bool = True) -> pd.DataFrame:
    """p_lo, p_hi, iv_method for predictions in `t` (and in80 when y is known).

    The quantile method is centred on the residual model, so when another option was chosen the range can miss the prediction;
    `contain_point` widens it to include the prediction (not in v3.1).
    """
    x = _prep(t)
    lo, hi = np.full(len(t), np.nan), np.full(len(t), np.nan)
    meth = np.full(len(t), "", dtype=object)
    cats = list(x.pband.cat.categories)
    for row, band in zip(table, cats, strict=True):
        m = (x.pband == band).to_numpy()
        if not m.any():
            continue
        if row["method"] == "quantile":
            lo[m] = x.b.to_numpy()[m] * np.exp(t.zl.to_numpy()[m] - row["qh"]) - 0.5
            hi[m] = x.b.to_numpy()[m] * np.exp(t.zh.to_numpy()[m] + row["qh"]) - 0.5
        else:
            lo[m] = (t.p_model.to_numpy()[m] + 0.5) * np.exp(row["e10"]) - 0.5
            hi[m] = (t.p_model.to_numpy()[m] + 0.5) * np.exp(row["e90"]) - 0.5
        meth[m] = row["method"]
    if contain_point:
        p = t.p_model.to_numpy()
        lo, hi = np.fmin(lo, p), np.fmax(hi, p)
    t["p_lo"], t["p_hi"], t["iv_method"] = np.clip(lo, 0, None), hi, meth
    if "y" in t:
        t["in80"] = (t.y >= t.p_lo) & (t.y <= t.p_hi)
    return t
