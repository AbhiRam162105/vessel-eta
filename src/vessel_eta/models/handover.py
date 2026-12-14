"""Near-port handover to distance ÷ speed (DK v3 gate; off by default, `model.near_gate`).

Where distance ÷ speed says under `naive_near_h` and there is no valid reported ETA, the prediction can be replaced by
distance ÷ speed: never, always, only when the model itself says under 4 / 6 / 8 h, or only when P(wait) is under 0.2 / 0.4.
Which one is used is chosen on validation with the rest of the options (models/select.py). In v3.1 the gate was off; tested on
v3.1's predictions it changed 0–6 h MAE by under 0.01 h.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import FeatureCfg, ModelCfg

Option = tuple[str, float | None]


def options(cfg: ModelCfg) -> list[Option]:
    opts: list[Option] = [("nowhere", None)]
    if cfg.near_gate:
        opts += [("always", None)] + [("model under", g) for g in cfg.gate_hs] + [("P(wait) under", g) for g in cfg.gate_pw]
    return opts


def apply(d: pd.DataFrame, p: np.ndarray, opt: Option, fcfg: FeatureCfg) -> np.ndarray:
    near, g = opt
    if near == "nowhere":
        return p
    m = ((d.naive_h < fcfg.naive_near_h) & d.rep_h.isna()).to_numpy()
    if near == "model under":
        m &= p < g
    elif near == "P(wait) under":
        m &= d.p_wait.to_numpy() < g
    return np.where(m, d.naive_h.to_numpy(), p)
