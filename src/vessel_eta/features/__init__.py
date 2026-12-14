"""Features stage: prediction moments with every input the model uses, written to data/<source>/features/.

`compute()` works from a *moment spec* (one row per arrival: id, mmsi, port, win_start, v_start, target, leg_start, prev_port)
and whatever pings and labels a data folder holds, so the same code serves training, prediction and the leakage test
(tests/test_no_leakage.py recomputes features on pings cut off at a time T and checks nothing changes before T).

Feature list = DK v3.1 FEATS; the crew-ETA ones are left out when the source has no reported ETA (NOAA), and the
sea-lane ones (sealanes.py) are added per fold by train.py when `sealanes.enabled`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .. import baselines, labels
from .. import ports as P
from ..config import Config
from ..moments import build_slots, moments_for
from ..util import connect, pings_view, scalar, to_us, write_json
from . import queue, reported_eta, ship, voyage, waiting
from .queue import History

LOG = logging.getLogger(__name__)

FEATS = [
    "dist_km",
    "sog",
    "sog_1h",
    "sog_3h",
    "sog_12h",
    "sog_max_3h",
    "closing_kmh",
    "hdg_off",
    "stopped",
    "stop_h",
    "status",
    "waiting_now",
    "waited_h",
    "eta_lead_h",
    "eta_valid",
    "dest_kind",
    "eta_age_h",
    "dest_age_h",
    "eta_chg_24h",
    "eta_on_hour",
    "rep_minus_naive",
    "naive_h",
    "naive3_h",
    "rep_h",
    "base_rule",
    "base_src",
    "length",
    "width",
    "draft",
    "draft_ratio",
    "is_tanker",
    "ship_calls_before",
    "ship_rep_bias",
    "port",
    "q_wait_now",
    "q_berth_now",
    "port_arr_24h",
    "port_arr_7d",
    "port_wait_7d",
    "port_share_wait_7d",
    "port_rep_bias_7d",
    "leg_age_h",
    "prev_port",
    "hour",
    "dow",
    "at_anchor",
    "q_ahead",
    "wait_ep_h",
    "wait_ratio",
    "port_waiter_wait_7d",
    "port_dep_3h",
    "port_dep_6h",
    "port_berth_6h",
    "ship_port_wait",
    "ship_port_calls",
]
CATS = ["port", "prev_port"]
REPORTED = reported_eta.COLUMNS + reported_eta.HISTORY
TARGETS = ["y", "wait_left_h", "will_wait"]
KEEP = ["id", "mmsi", "ts", "slot", "lat", "lon", "h3_6", "in_port", "arrived"] + TARGETS


def feature_list(has_eta: bool, extra: list[str] | None = None) -> list[str]:
    """Model inputs: FEATS without the crew-ETA ones if the source has none, plus `extra`."""
    f = [c for c in FEATS if has_eta or c not in REPORTED]
    return f + [c for c in (extra or []) if c not in f]


@dataclass
class FeaturePaths:
    moments: Path
    arrival_stats: Path
    calls: Path
    meta: Path


def paths(cfg: Config) -> FeaturePaths:
    d = cfg.features_dir
    return FeaturePaths(d / "moments.parquet", d / "arrival_stats.parquet", d / "calls.parquet", d / "features_meta.json")


def has_reported_eta(con: duckdb.DuckDBPyConnection, cfg: Config) -> bool:
    if cfg.features.reported_eta != "auto":
        return cfg.features.reported_eta == "on"
    return bool(scalar(con, "SELECT count(eta_reported) FROM p"))


def open_data(cfg: Config) -> tuple[duckdb.DuckDBPyConnection, pd.DataFrame, P.PortSpec]:
    """DuckDB with view `p`, tables `port_cells`, `seeds`, `dest_df` and the slot table `s15`."""
    lp = labels.paths(cfg)
    con = connect(cfg.duckdb_memory_gb, cfg.source_dir / "_duckdb")
    pings_view(con, cfg.pings_dir)
    cells, seeds = pd.read_parquet(lp.ports), pd.read_parquet(lp.seeds)
    spec = P.load(cfg.ports.file)
    aliases = spec.aliases
    dest = reported_eta.dest_map(con.sql("SELECT DISTINCT destination FROM p WHERE destination IS NOT NULL").df().destination, aliases)
    for name, df in [("port_cells", cells), ("seeds", seeds), ("dest_df", dest.astype({"destination": object, "port": object}))]:
        con.register(f"{name}_v", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {name}_v")
        con.unregister(f"{name}_v")
    build_slots(con, cfg)
    return con, seeds, spec


def history(cfg: Config, ds: pd.DataFrame, hist_arr: pd.DataFrame, visits: pd.DataFrame) -> History:
    """History events: each arrival's wait and reported-ETA error (from its own moments) and every call's departure / berthing."""
    fc = cfg.features
    slot_h = fc.slot_min / 60
    wait_h = ds.groupby("id").waiting_now.sum() * slot_h
    rep = ds[ds.rep_h.notna() & (ds.y <= 24)] if "rep_h" in ds else ds.iloc[:0]
    rep_bias = (rep.eta_lead_h - rep.y).groupby(rep.id).median() if len(rep) else pd.Series(dtype=float)
    delay = pd.Timedelta(minutes=fc.history_delay_min)
    a = pd.DataFrame(
        {
            "id": hist_arr.id.to_numpy(),
            "port": hist_arr.port.astype(str).to_numpy(),
            "mmsi": hist_arr.mmsi.to_numpy(),
            "t": (to_us(hist_arr.target) + delay).to_numpy(),
        }
    )
    a["wait_h"] = a.id.map(wait_h).fillna(0).to_numpy()
    a["waited"] = (a.wait_h >= 1).astype(float)
    a["rep_bias"] = a.id.map(rep_bias).to_numpy(dtype=float)
    calls = visits[visits.arrived.notna()]
    dep = calls.leave if fc.departure_event == "leave" else calls.v_end + pd.Timedelta(minutes=30)
    c = pd.DataFrame(
        {"port": calls.port.astype(str), "dep_t": to_us(dep), "berth_t": to_us(calls.arrived + pd.Timedelta(minutes=cfg.labels.stop_min))}
    ).reset_index(drop=True)
    return History(a.sort_values("t").reset_index(drop=True), c)


def history_arrivals(cfg: Config, arr: pd.DataFrame) -> pd.DataFrame:
    """Arrivals that feed the history features.

    Default: every arrival with a target, whatever later flags say (flags such as `transit` use information from after the arrival).
    v3.1 reproduction (shuttle_scope "all"): only the arrivals the model uses, as in the notebook.
    """
    a = arr[arr.target.notna()]
    if cfg.labels.shuttle_scope == "all":
        a = a[~a.dropped & ~(a.shuttle_all & cfg.labels.exclude_shuttles)]
    return a


def _frame(cfg: Config, con: duckdb.DuckDBPyConnection, both: pd.DataFrame, seeds: pd.DataFrame, has_eta: bool) -> pd.DataFrame:
    """Moments of the arrivals in `both` with every feature that does not need history, plus the targets."""
    ds = moments_for(con, both)
    ds = queue.add_now(con, ds, cfg.features)
    legi = both.set_index("id")
    ds["leg_start"] = to_us(ds.id.map(legi.leg_start))
    ds["prev_port"] = ds.id.map(legi.prev_port)
    ds = voyage.add(ds, cfg.features, seeds)
    ds = waiting.add(ds, cfg.features)
    if has_eta:
        ds = reported_eta.add(ds, cfg.features)
    else:
        for c in reported_eta.COLUMNS + ["dest_ok"]:
            ds[c] = np.nan
    ds = baselines.add(ds, cfg.features)
    return waiting.add_targets(ds, cfg.features)


def _finish(ds: pd.DataFrame, hist: History) -> pd.DataFrame:
    ds = queue.add_history(ds, hist)
    ds = ship.add(ds, hist)
    for c in ["stopped", "waiting_now", "eta_valid"]:
        ds[c] = ds[c].astype(float)
    ds["eta_lead_h"] = ds.eta_lead_h.clip(-500, 1000)
    return ds


SPEC_COLS = ["id", "mmsi", "port", "win_start", "v_start", "target", "leg_start", "prev_port"]


def compute(
    cfg: Config, spec: pd.DataFrame, hist_arr: pd.DataFrame | None = None, visits: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, History, dict[str, Any]]:
    """Moments and features for the arrivals in `spec`, using the pings and labels under the config's data folder.

    `hist_arr` / `visits` default to the label stage's outputs. Arrivals in `hist_arr` that are not in `spec` get moments too
    (their waits feed the history), but only `spec` rows are returned.
    """
    lp = labels.paths(cfg)
    hist_arr = history_arrivals(cfg, pd.read_parquet(lp.arrivals)) if hist_arr is None else hist_arr
    visits = pd.read_parquet(lp.visits) if visits is None else visits
    con, seeds, pspec = open_data(cfg)
    has_eta = has_reported_eta(con, cfg)
    both = pd.concat([spec[SPEC_COLS], hist_arr[SPEC_COLS]]).drop_duplicates("id", keep="first").reset_index(drop=True)
    both = both[both.target.notna()]
    ds = _frame(cfg, con, both, seeds, has_eta)
    con.close()
    hist = history(cfg, ds, hist_arr, visits)
    ds = _finish(ds[ds.id.isin(spec.id)].reset_index(drop=True), hist)
    feats = feature_list(has_eta)
    meta = {
        "features": feats,
        "categorical": CATS,
        "port_names": pspec.names + [p for p in seeds.port if p not in pspec.names],
        "has_reported_eta": has_eta,
        "moments": len(ds),
        "arrivals": int(ds.id.nunique()),
    }
    keep = list(dict.fromkeys(KEEP + feats + ["dest_ok", "rep_h", "eta_lead_h"]))
    return ds[[c for c in keep if c in ds]], hist, meta


def compute_at(cfg: Config, queries: pd.DataFrame, hist: History, visits: pd.DataFrame) -> pd.DataFrame:
    """Features of ships at given times, for prediction: `queries` has qid, mmsi, port, ts.

    Uses the ship's slot rows from its voyage-leg start (or `approach_h` before) up to `ts`; returns the last one per query,
    with `pos_ts` = time of that position. History is whatever `hist` holds before each position.
    """
    q = queries.copy()
    q["ts"] = to_us(q.ts)
    calls = visits[visits.arrived.notna() & ~visits.port.isin(cfg.ports.no_cut)].sort_values("v_end")
    q = pd.merge_asof(
        q.sort_values("ts"),
        calls[["mmsi", "v_end", "port"]].rename(columns={"v_end": "leg_start", "port": "prev_port"}),
        left_on="ts",
        right_on="leg_start",
        by="mmsi",
        allow_exact_matches=False,
        direction="backward",
    )
    w0 = q.ts - pd.Timedelta(hours=cfg.features.approach_h)
    spec = pd.DataFrame(
        {
            "id": q.qid.to_numpy(),
            "mmsi": q.mmsi.to_numpy(),
            "port": q.port.to_numpy(),
            "win_start": q.leg_start.where(q.leg_start > w0, w0).to_numpy(),
            "v_start": (q.ts + pd.Timedelta(microseconds=1)).to_numpy(),
            "target": (q.ts + pd.Timedelta(days=3650)).to_numpy(),  # unknown: placeholder so every row is kept
            "leg_start": q.leg_start.to_numpy(),
            "prev_port": q.prev_port.to_numpy(),
        }
    )
    con, seeds, _ = open_data(cfg)
    has_eta = has_reported_eta(con, cfg)
    ds = _frame(cfg, con, spec, seeds, has_eta)
    con.close()
    ds = ds.groupby("id", sort=False).tail(1).reset_index(drop=True)
    ds = _finish(ds, hist)
    ds = ds.drop(columns=TARGETS + ["arrived", "wait_left_h"], errors="ignore").rename(columns={"id": "qid"})
    return ds.rename(columns={"ts": "pos_ts"})


def run(cfg: Config) -> FeaturePaths:
    """Features stage for every labelled arrival with a target."""
    out = paths(cfg)
    cfg.features_dir.mkdir(parents=True, exist_ok=True)
    arr = pd.read_parquet(labels.paths(cfg).arrivals)
    spec = arr[arr.target.notna()]
    ds, hist, meta = compute(cfg, spec)
    ds.to_parquet(out.moments, index=False)
    hist.arrivals.to_parquet(out.arrival_stats, index=False)
    hist.calls.to_parquet(out.calls, index=False)
    write_json(out.meta, meta)
    LOG.info(
        "%s moments from %s arrivals, %d features (reported ETA %s); wait ahead on %.1f%% of moments",
        f"{len(ds):,}",
        f"{meta['arrivals']:,}",
        len(meta["features"]),
        "on" if meta["has_reported_eta"] else "off",
        100 * ds.will_wait.mean() if len(ds) else 0,
    )
    return out
