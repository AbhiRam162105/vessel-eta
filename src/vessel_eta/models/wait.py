"""Wait models (DK v3.1): P(wait) and the ETA if the ship waits / does not wait.

* P(wait): classifier for `will_wait` (≥ 1 h of waiting outside still ahead), log-loss early stopping;
* if-no-wait / if-wait: direct models trained only on moments where the ship did not / did wait afterwards;
  early stopping on the matching validation moments, or on training ones when fewer than 20;
* optional (`wait_calibrate`, off by default): isotonic calibration of P(wait) on validation.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from ..config import ModelCfg
from .eta import Booster, _load, direct_target, fit, raw_pred

MIN_SUB_VAL = 20


@dataclass
class WaitModels:
    p_wait: xgb.Booster
    if_no_wait: xgb.Booster
    if_wait: xgb.Booster
    iso: IsotonicRegression | None = None

    def predict(self, io: Booster, d: pd.DataFrame) -> pd.DataFrame:
        pw = raw_pred(self.p_wait, io, d)
        if self.iso is not None and len(d):
            pw = self.iso.predict(pw)
        p_nw = np.clip(np.expm1(raw_pred(self.if_no_wait, io, d)), 0, None)
        p_w = np.maximum(np.clip(np.expm1(raw_pred(self.if_wait, io, d)), 0, None), p_nw)  # waiting never makes the arrival earlier
        return pd.DataFrame({"p_wait": np.clip(pw, 0.001, 0.999), "p_nw": p_nw, "p_w": p_w}, index=d.index)

    def calibrate(self, io: Booster, va: pd.DataFrame) -> None:
        """Isotonic map from raw P(wait) to the share that waited, fitted on validation."""
        self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw_pred(self.p_wait, io, va), va.will_wait)

    def save(self, folder: Path) -> None:
        for n in ("p_wait", "if_no_wait", "if_wait"):
            getattr(self, n).save_model(folder / f"{n}.json")
        if self.iso is not None:
            (folder / "p_wait_isotonic.pkl").write_bytes(pickle.dumps(self.iso))

    @classmethod
    def load(cls, folder: Path) -> WaitModels:
        iso_p = folder / "p_wait_isotonic.pkl"
        iso = pickle.loads(iso_p.read_bytes()) if iso_p.exists() else None  # noqa: S301 - our own file
        return cls(*(_load(folder / f"{n}.json") for n in ("p_wait", "if_no_wait", "if_wait")), iso=iso)


def _fit_sub(io: Booster, cfg: ModelCfg, device: str, tr: pd.DataFrame, va: pd.DataFrame, tr_all: pd.DataFrame) -> xgb.Booster:
    if len(tr) < MIN_SUB_VAL:  # not in v3.1 (it would fail): a scenario with almost no training moments uses all of them
        tr = tr_all
    if len(va) < MIN_SUB_VAL:
        va = tr
    return fit(io, cfg, device, tr, direct_target(tr), va, direct_target(va))


def train(io: Booster, cfg: ModelCfg, device: str, tr: pd.DataFrame, va: pd.DataFrame) -> WaitModels:
    pw = fit(io, cfg, device, tr, tr.will_wait, va, va.will_wait, objective="binary:logistic", eval_metric="logloss")
    wt, wv = tr.will_wait == 1, va.will_wait == 1
    m = WaitModels(pw, _fit_sub(io, cfg, device, tr[~wt], va[~wv], tr), _fit_sub(io, cfg, device, tr[wt], va[wv], tr))
    if cfg.wait_calibrate:
        m.calibrate(io, va)
    return m
