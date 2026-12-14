"""Predict stage: ETAs for ships at given times, with a trained run's final models (its last fold, trained on the most data).

Input: a CSV or Parquet file with columns mmsi, port, ts (UTC) — "where will this ship be, heading to this port, as of ts".
Positions, port calls and port history come from the run's data folder, so bring it up to date first
(`download`, `ingest`, `label`, `features` over the recent days). Each query uses the ship's latest position at or
before ts; `pos_age_h` says how old it is.
Output columns: the query, pos_ts, eta_hours / eta_utc (the chosen prediction), the 80% range, P(wait) and the two scenarios.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from . import features, labels, sealanes
from .config import load_config
from .features.queue import History
from .models import eta, wait
from .models.eta import Booster
from .train import finish, predict_fold
from .util import connect, hours, pings_view, to_us

LOG = logging.getLogger(__name__)
OUT_COLS = [
    "qid",
    "mmsi",
    "port",
    "ts",
    "pos_ts",
    "pos_age_h",
    "dist_km",
    "sog",
    "base_rule",
    "rep_h",
    "eta_hours",
    "eta_utc",
    "p_lo",
    "p_hi",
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
]


def read_queries(path: Path) -> pd.DataFrame:
    q = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = {"mmsi", "port", "ts"} - set(q.columns)
    if missing:
        raise ValueError(f"{path}: needs columns mmsi, port, ts (missing {sorted(missing)})")
    q = q.reset_index(drop=True)
    q["qid"] = q.index.astype("int64")
    q["mmsi"] = q.mmsi.astype("int64")
    q["ts"] = to_us(q.ts)
    return q


def run(run_dir: Path, input_path: Path, out_path: Path | None = None) -> Path:
    """Write predictions for the queries in `input_path`; returns the output file."""
    cfg = load_config(run_dir / "config.yaml")
    final = json.loads((run_dir / "run.json").read_text())["final_models"]
    fdir = run_dir / final
    calib = json.loads((fdir / "calib.json").read_text())
    io = Booster(calib["features"], calib["categories"])
    q = read_queries(input_path)
    unknown = set(q.port) - set(calib["categories"]["port"])
    if unknown:
        raise ValueError(f"unknown port(s) {sorted(unknown)}; the run knows {calib['categories']['port']}")
    fp = features.paths(cfg)
    hist = History(pd.read_parquet(fp.arrival_stats), pd.read_parquet(fp.calls))
    visits = pd.read_parquet(labels.paths(cfg).visits)
    d = features.compute_at(cfg, q[["qid", "mmsi", "port", "ts"]], hist, visits)
    d = d.merge(q[["qid", "ts"]], on="qid")
    if cfg.sealanes.enabled:
        con = connect(cfg.duckdb_memory_gb, cfg.source_dir / "_duckdb")
        pings_view(con, cfg.pings_dir)
        sl = sealanes.build(con, pd.read_parquet(labels.paths(cfg).ports), cfg.sealanes, pd.Timestamp(calib["sealane_before"]))
        con.close()
        d = d.rename(columns={"qid": "id", "pos_ts": "ts_pos", "ts": "ts_q"}).assign(ts=lambda x: x.ts_pos)
        d = sealanes.add(d, sl, cfg.features.slot_min)
        if cfg.sealanes.rule_distance == "sealane":
            d = sealanes.apply_rule_distance(d, cfg.features)
        d = d.drop(columns="ts").rename(columns={"id": "qid", "ts_pos": "pos_ts", "ts_q": "ts"})
    d = predict_fold(io, eta.EtaModels.load(fdir), wait.WaitModels.load(fdir), d.reset_index(drop=True))
    d = finish(d, calib, cfg)
    d["pos_age_h"] = hours(d.ts - d.pos_ts)
    d["eta_hours"] = d.p_model
    d["eta_utc"] = d.pos_ts + pd.to_timedelta(d.p_model, unit="h")
    out = d[[c for c in OUT_COLS if c in d]].sort_values("qid")
    missing = len(q) - len(out)
    if missing:
        LOG.warning("%d of %d queries had no position of that ship in the leg window before ts; left out", missing, len(q))
    out_path = out_path or run_dir / f"predictions_{input_path.stem}.csv"
    out.to_csv(out_path, index=False)
    LOG.info("%d predictions written to %s", len(out), out_path)
    return out_path
