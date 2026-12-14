"""XGBoost ETA models (DK v3.1 section 5): residual on the rule, direct, and 10% / 90% quantiles of the residual.

* residual target: log((y + 0.5) / (rule + 0.5)), absolute-error loss: the model only learns how wrong the rule is;
* direct target: log(1 + y), absolute-error loss;
* q10 / q90: quantile loss on the residual target, used by the interval (models/intervals.py).
All use early stopping on the validation arrivals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from ..config import ModelCfg

EPS = 0.5


@dataclass
class Booster:
    """Model inputs plus the categories each categorical input was trained with."""

    feats: list[str]
    cats: dict[str, list[str]] = field(default_factory=dict)

    def frame(self, d: pd.DataFrame) -> pd.DataFrame:
        x = d[self.feats].copy()
        for c, cats in self.cats.items():
            if c in x:
                x[c] = pd.Categorical(x[c].astype("string").astype(object), categories=cats)
        return x

    def dmat(self, d: pd.DataFrame, label: Any = None) -> xgb.DMatrix:
        return xgb.DMatrix(self.frame(d), label=label, enable_categorical=True)


def fit(
    io: Booster,
    cfg: ModelCfg,
    device: str,
    dtr: pd.DataFrame,
    ytr: pd.Series,
    dva: pd.DataFrame,
    yva: pd.Series,
    objective: str = "reg:absoluteerror",
    **kw: Any,
) -> xgb.Booster:
    """One XGBoost model with DK v3.1 settings and early stopping on validation."""
    params = {"objective": objective, "tree_method": "hist", "device": device, "max_cat_to_onehot": 1, "seed": cfg.seed, **cfg.xgb, **kw}
    if cfg.nthread:
        params["nthread"] = cfg.nthread
    return xgb.train(
        params, io.dmat(dtr, ytr), cfg.rounds, evals=[(io.dmat(dva, yva), "val")], early_stopping_rounds=cfg.early_stop, verbose_eval=False
    )


def raw_pred(m: xgb.Booster, io: Booster, d: pd.DataFrame) -> np.ndarray:
    """Prediction with the best iteration found by early stopping."""
    if not len(d):
        return np.array([], dtype=float)
    return m.predict(io.dmat(d), iteration_range=(0, m.best_iteration + 1))


def residual_target(d: pd.DataFrame) -> pd.Series:
    return np.log((d.y + EPS) / (d.base_rule.clip(lower=0) + EPS))


def direct_target(d: pd.DataFrame) -> pd.Series:
    return np.log1p(d.y)


@dataclass
class EtaModels:
    residual: xgb.Booster
    direct: xgb.Booster
    q10: xgb.Booster
    q90: xgb.Booster

    def predict(self, io: Booster, d: pd.DataFrame) -> pd.DataFrame:
        """p_res, p_dir (hours) and zl, zh (residual-ratio quantiles, ordered)."""
        b = d.base_rule.clip(lower=0) + EPS
        zl, zh = raw_pred(self.q10, io, d), raw_pred(self.q90, io, d)
        return pd.DataFrame(
            {
                "p_res": np.clip(b * np.exp(raw_pred(self.residual, io, d)) - EPS, 0, None),
                "p_dir": np.clip(np.expm1(raw_pred(self.direct, io, d)), 0, None),
                "zl": np.minimum(zl, zh),
                "zh": np.maximum(zl, zh),
            },
            index=d.index,
        )

    def save(self, folder: Path) -> None:
        for n in ("residual", "direct", "q10", "q90"):
            getattr(self, n).save_model(folder / f"{n}.json")

    @classmethod
    def load(cls, folder: Path) -> EtaModels:
        return cls(*(_load(folder / f"{n}.json") for n in ("residual", "direct", "q10", "q90")))


def _load(path: Path) -> xgb.Booster:
    m = xgb.Booster()
    m.load_model(path)
    return m


def train(io: Booster, cfg: ModelCfg, device: str, tr: pd.DataFrame, va: pd.DataFrame) -> EtaModels:
    rt, rv, lt, lv = residual_target(tr), residual_target(va), direct_target(tr), direct_target(va)
    return EtaModels(
        fit(io, cfg, device, tr, rt, va, rv),
        fit(io, cfg, device, tr, lt, va, lv),
        fit(io, cfg, device, tr, rt, va, rv, objective="reg:quantileerror", quantile_alpha=0.1),
        fit(io, cfg, device, tr, rt, va, rv, objective="reg:quantileerror", quantile_alpha=0.9),
    )
