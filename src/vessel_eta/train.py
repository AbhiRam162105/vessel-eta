"""Train stage: one model set per rolling test period (DK v3.1 section 5), then the report.

Per fold, using only arrivals before the fold's test period:
* shuttle ships (≥ 2 calls a day) found from those arrivals are left out (`shuttle_scope: train`; v3.1 used all data);
* if enabled, the sea-lane graph and cruising speeds are built from pings before the test period's earliest possible moment;
* residual, direct, q10, q90, P(wait), if-wait and if-no-wait models are fitted with early stopping on validation;
* the prediction option, scenario spreads and the 80% interval are chosen / calibrated on validation only.
Outputs in runs/<run_name>_<time>/: config.yaml, env.json, run.json, fold_<k>/ (models + calib.json), test_predictions.parquet,
blend_scores.csv, interval_methods.csv, importance_gain.csv and report/.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from . import features, labels, sealanes
from .config import Config, config_to_dict
from .evaluate import report, splits
from .models import eta, intervals, scenarios, select, wait
from .models.eta import Booster
from .util import connect, env_info, pings_view, resolve_device, write_json

LOG = logging.getLogger(__name__)
PRED_COLS = [
    "id",
    "mmsi",
    "port",
    "fold",
    "ts",
    "y",
    "naive_h",
    "rep_h",
    "base_rule",
    "p_res",
    "p_dir",
    "p_ungated",
    "p_model",
    "p_lo",
    "p_hi",
    "in80",
    "iv_method",
    "waited",
    "will_wait",
    "waiting_now",
    "q_ahead",
    "wait_ep_h",
    "p_wait",
    "p_nw",
    "nw_lo",
    "nw_hi",
    "p_w",
    "w_lo",
    "w_hi",
    "p_mix",
    "mix_lo",
    "mix_hi",
    "zl",
    "zh",
]


def new_run_dir(cfg: Config) -> Path:
    d = Path(cfg.runs_dir) / f"{cfg.run_name}_{time.strftime('%Y%m%d-%H%M%S')}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def model_arrivals(cfg: Config, arr: pd.DataFrame) -> pd.DataFrame:
    """Arrivals the model learns from and is tested on: not dropped, with a target (and, for v3.1, no shuttles anywhere)."""
    a = arr[~arr.dropped & arr.target.notna()]
    if cfg.labels.exclude_shuttles and cfg.labels.shuttle_scope == "all":
        a = a[~a.shuttle_all]
    return a.reset_index(drop=True)


def predict_fold(io: Booster, em: eta.EtaModels, wm: wait.WaitModels, d: pd.DataFrame) -> pd.DataFrame:
    """Raw model outputs on a frame of moments."""
    return pd.concat([d, em.predict(io, d), wm.predict(io, d)], axis=1)


def finish(d: pd.DataFrame, calib: dict[str, Any], cfg: Config) -> pd.DataFrame:
    """Scenario ranges, chosen prediction and interval from a fold's calibration."""
    scenarios.apply(d, calib["scenario_tables"])
    c = tuple(calib["chosen"])
    d["p_model"] = select.blend(d, c, cfg.features).to_numpy()
    d["p_ungated"] = select.blend(d, (*c[:2], "nowhere", None), cfg.features).to_numpy()
    return intervals.apply(d, calib["interval"], cfg.model.interval_contains_point)


@dataclass
class FoldModels:
    eta: eta.EtaModels
    wait: wait.WaitModels
    calib: dict[str, Any]
    scores: dict[str, float]


def fit_fold(io: Booster, cfg: Config, device: str, tr: pd.DataFrame, va: pd.DataFrame) -> FoldModels:
    """Everything learned in one fold, from training and validation moments only: models, option choice, spreads, interval."""
    em = eta.train(io, cfg.model, device, tr, va)
    wm = wait.train(io, cfg.model, device, tr, va)
    v = predict_fold(io, em, wm, va)
    calib: dict[str, Any] = {"scenario_tables": scenarios.fit_tables(v, cfg.model.min_cal)}
    scenarios.apply(v, calib["scenario_tables"])
    best, sc = select.choose(v, cfg.model, cfg.features, cfg.evaluate.bins)
    calib["chosen"] = list(best)
    v["p_model"] = select.blend(v, best, cfg.features).to_numpy()
    calib["interval"] = intervals.calibrate(v, cfg.model.min_cal)
    return FoldModels(em, wm, calib, sc)


def run(cfg: Config, run_dir: Path | None = None) -> Path:
    """Train every fold, save models and predictions, and write the report; returns the run folder."""
    run_dir = run_dir or new_run_dir(cfg)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
    write_json(run_dir / "env.json", env_info())
    fp, lp = features.paths(cfg), labels.paths(cfg)
    meta = json.loads(fp.meta.read_text())
    ds = pd.read_parquet(fp.moments)
    arr = model_arrivals(cfg, pd.read_parquet(lp.arrivals))
    ship_days = pd.read_parquet(lp.ship_days)
    ds = ds[ds.id.isin(arr.id)].reset_index(drop=True)
    feats = features.feature_list(meta["has_reported_eta"], sealanes.COLUMNS if cfg.sealanes.enabled else None)
    io = Booster(feats, {c: meta["port_names"] for c in features.CATS})
    device = resolve_device(cfg.model.device)
    folds = splits.folds(arr, cfg.split)
    ds["fold"] = ds.id.map(pd.Series(splits.assign(arr, cfg.split).to_numpy(), index=arr.id))
    LOG.info("%s moments from %d arrivals; %d features; %d folds on %s", f"{len(ds):,}", len(arr), len(feats), len(folds), device)

    con = None
    if cfg.sealanes.enabled:
        con = connect(cfg.duckdb_memory_gb, cfg.source_dir / "_duckdb")
        pings_view(con, cfg.pings_dir)
    cells = pd.read_parquet(lp.ports)

    preds, infos, iv_tabs, blend_scores = [], [], [], []
    em = None
    for f in folds:
        t0 = time.time()
        excl: set[int] = set()
        if cfg.labels.exclude_shuttles and cfg.labels.shuttle_scope == "train":
            excl = splits.shuttles(arr, ship_days, f.test_from, cfg.labels.shuttle_calls_per_day)
        ok = ~ds.mmsi.isin(excl)
        tr, va, te = (ds[ds.id.isin(ids) & ok].copy() for ids in (f.train_ids, f.val_ids, f.test_ids))
        if min(len(tr), len(va), len(te)) == 0:
            raise ValueError(
                f"fold {f.k + 1}: empty train / validation / test set ({len(tr)} / {len(va)} / {len(te)} moments); "
                "use more days of data or fewer folds"
            )
        sl_before = f.test_from - pd.Timedelta(hours=cfg.features.approach_h)
        if con is not None:
            sl = sealanes.build(con, cells, cfg.sealanes, sl_before)
            tr, va, te = (sealanes.add(d, sl, cfg.features.slot_min) for d in (tr, va, te))
            if cfg.sealanes.rule_distance == "sealane":
                tr, va, te = (sealanes.apply_rule_distance(d, cfg.features) for d in (tr, va, te))
        fm = fit_fold(io, cfg, device, tr, va)
        em, wm, calib, sc = fm.eta, fm.wait, fm.calib, fm.scores
        best = tuple(calib["chosen"])
        t = finish(predict_fold(io, em, wm, te), calib, cfg)
        fdir = run_dir / f"fold_{f.k + 1}"
        fdir.mkdir(exist_ok=True)
        em.save(fdir)
        wm.save(fdir)
        write_json(
            fdir / "calib.json",
            {
                **calib,
                "features": feats,
                "categories": io.cats,
                "shuttles_left_out": sorted(int(x) for x in excl),
                "sealane_before": str(sl_before) if con is not None else None,
            },
        )
        iv_tabs.append(pd.DataFrame(calib["interval"]).assign(period=f.k + 1))
        blend_scores.append(pd.Series(sc, name=f"period {f.k + 1}"))
        preds.append(t)
        infos.append(
            {
                "period": f.k + 1,
                "test from": str(f.test_from),
                "validation from": str(f.val_from),
                "train arrivals": int(tr.id.nunique()),
                "val arrivals": int(va.id.nunique()),
                "test arrivals": int(t.id.nunique()),
                "trees residual": em.residual.best_iteration + 1,
                "trees direct": em.direct.best_iteration + 1,
                "trees wait": wm.p_wait.best_iteration + 1,
                "chosen": select.describe(best),
                "shuttle ships left out": len(excl),
                "secs": round(time.time() - t0, 1),
            }
        )
        LOG.info(
            "period %d: %d train / %d val / %d test arrivals, %d + %d + %d trees, %.0f s -> %s",
            f.k + 1,
            infos[-1]["train arrivals"],
            infos[-1]["val arrivals"],
            infos[-1]["test arrivals"],
            infos[-1]["trees residual"],
            infos[-1]["trees direct"],
            infos[-1]["trees wait"],
            infos[-1]["secs"],
            infos[-1]["chosen"],
        )
    if con is not None:
        con.close()

    te_all = pd.concat(preds)
    hist = pd.read_parquet(fp.arrival_stats).set_index("id")
    waited = (hist.waited == 1).reindex(arr.id).fillna(False)
    te_all["waited"] = te_all.id.map(waited).astype(bool)
    te_all[[c for c in PRED_COLS if c in te_all]].to_parquet(run_dir / "test_predictions.parquet", index=False)
    pd.concat(blend_scores, axis=1).to_csv(run_dir / "blend_scores.csv")
    pd.concat(iv_tabs).to_csv(run_dir / "interval_methods.csv", index=False)
    if em is not None:
        pd.Series(em.residual.get_score(importance_type="gain")).sort_values(ascending=False).to_csv(
            run_dir / "importance_gain.csv", header=["gain"]
        )
    summary = report.write(run_dir, te_all, waited, cfg.evaluate.bins, cfg.split.n_folds, cfg.evaluate.reference)
    write_json(
        run_dir / "run.json",
        {
            "run_dir": str(run_dir),
            "device": device,
            "features": feats,
            "periods": infos,
            "final_models": f"fold_{len(folds)}",
            "summary": summary,
        },
    )
    LOG.info("run saved to %s", run_dir)
    return run_dir
