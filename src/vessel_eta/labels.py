"""Label stage: port visits, stops, arrivals and voyage legs.

Definitions (DK v3.1, ais_dma_residual_eta_v3_1_colab.ipynb section 1):
* a **visit** is a run of positions inside one port's cells; a gap of more than `visit_gap_h` or a different port starts a new one;
  its approach is **seen** if the ship was seen outside the port within `approach_gap_h` before entering;
* a **stop** is a run of positions with SOG < `stop_kn` lasting at least `stop_min` minutes (with `use_loiter`, loitering counts too);
* **arrived** is the start of a visit's first stop (the v1–v3.1 label);
* **arrived_berth** is the start of its first *berth* stop (ais_dma_arrival_check_colab.ipynb): a stop that is not at anchor and is
  either moored (nav status 5 on at least half its positions), inside the port's berth zone, or inside the learned berth map
  (res-9 cells where several ships reported moored and few anchored);
* a voyage **leg** starts where the ship left its previous call (ports in `no_cut` do not count), or `approach_h` before arrival.

Flags on arrivals (each optional, see LabelCfg): shuttle ships, transit stops, small craft, short hops.
Outputs in data/<source>/labels/: visits, stops, arrivals, ship_days and ports_resolved Parquet, plus label_summary.json.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from h3.api import basic_int as h3i

from . import ports as P
from .config import Config, LabelCfg
from .features.reported_eta import dest_map
from .util import connect, hours, pings_view, scalar, to_us, write_json

LOG = logging.getLogger(__name__)


@dataclass
class LabelPaths:
    visits: Path
    stops: Path
    arrivals: Path
    ship_days: Path
    ports: Path
    seeds: Path
    summary: Path


def paths(cfg: Config) -> LabelPaths:
    d = cfg.labels_dir
    return LabelPaths(
        d / "visits.parquet",
        d / "stops.parquet",
        d / "arrivals.parquet",
        d / "ship_days.parquet",
        d / "ports_resolved.parquet",
        d / "port_seeds.parquet",
        d / "label_summary.json",
    )


def waiting_sql(src: str, lc: LabelCfg) -> str:
    """SELECT over `src` adding `stopped` and `loiter` (US: moving < 4 kn but making little progress, centred ±90 min window).

    The loiter window looks ahead in time: it is used for labels and port zones only, never for features.
    """
    return f"""
      WITH w AS (
        SELECT *, avg(sog) OVER win AS sog_avg,
               first_value(lat) OVER win AS la0, first_value(lon) OVER win AS lo0,
               last_value(lat) OVER win AS la1, last_value(lon) OVER win AS lo1,
               (epoch(max(ts) OVER win) - epoch(min(ts) OVER win)) / 3600.0 AS span_h
        FROM {src}
        WINDOW win AS (PARTITION BY mmsi ORDER BY ts RANGE BETWEEN INTERVAL {lc.loiter_win_min} MINUTES PRECEDING
                                                         AND INTERVAL {lc.loiter_win_min} MINUTES FOLLOWING))
      SELECT * EXCLUDE (sog_avg, la0, lo0, la1, lo1, span_h),
             coalesce(sog < {lc.stop_kn}, false) AS stopped,
             coalesce(sog >= {lc.stop_kn} AND sog_avg < {lc.loiter_max_kn} AND span_h >= {lc.loiter_min_span_h}
                      AND hav_km(la0, lo0, la1, lo1) < {lc.loiter_max_eff} * sog_avg * 1.852 * span_h, false) AS loiter
      FROM w"""


def cell_stats(con: duckdb.DuckDBPyConnection, lc: LabelCfg, start: str, end: str) -> pd.DataFrame:
    """Per res-7 cell over the build period: pings, ships, share waiting, ships waiting (US build_ports.py)."""
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW pb AS SELECT mmsi, ts, lat, lon, sog, h3_7 FROM p WHERE date BETWEEN DATE '{start}' AND DATE '{end}'"
    )
    st = con.sql(f"""
        WITH x AS ({waiting_sql("pb", lc)})
        SELECT h3_7 AS cell, count(*) AS pings, count(DISTINCT mmsi) AS vessels, avg((stopped OR loiter)::INT) AS wait_share,
               count(DISTINCT mmsi) FILTER (WHERE stopped OR loiter) AS wait_vessels, avg(lat) AS lat, avg(lon) AS lon
        FROM x GROUP BY 1""").df()
    st["cell"] = st.cell.astype("uint64")
    return st


def resolve_ports(cfg: Config, con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load the ports file; learn anchorage zones from the build period if the file asks for it."""
    spec = P.load(cfg.ports.file)
    stats = None
    if spec.learn is not None:
        if not (cfg.ports.build_start and cfg.ports.build_end):
            raise ValueError(f"{cfg.ports.file} learns anchorage zones: set ports.build_start and ports.build_end")
        stats = cell_stats(con, cfg.labels, cfg.ports.build_start, cfg.ports.build_end)
    return P.resolve(spec, stats)


def visit_tables(con: duckdb.DuckDBPyConnection, lc: LabelCfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Visits and stops from view `p` and table `port_cells` (DK SQL, plus `leave` and per-stop status shares)."""
    st_expr = "(stopped OR loiter)" if lc.use_loiter else "stopped"
    con.execute(f"""CREATE OR REPLACE TABLE pp AS
        WITH x AS ({
        waiting_sql(
            "(SELECT p.mmsi, p.ts, p.sog, p.lat, p.lon, p.nav_status, pc.port, pc.zone FROM p LEFT JOIN port_cells pc ON pc.cell = p.h3_7)",
            lc,
        )
        if lc.use_loiter
        else "SELECT p.mmsi, p.ts, p.sog, p.lat, p.lon, p.nav_status, pc.port, pc.zone, "
        f"coalesce(p.sog < {lc.stop_kn}, false) AS stopped FROM p LEFT JOIN port_cells pc ON pc.cell = p.h3_7"
    })
        SELECT mmsi, ts, sog, lat, lon, nav_status, port, zone, {st_expr} AS st FROM x""")
    con.execute(f"""CREATE OR REPLACE TABLE e AS
        WITH a AS (SELECT *, lag(ts) OVER w AS pts, lag(port) OVER w AS pport, lead(ts) OVER w AS nts
                   FROM pp WINDOW w AS (PARTITION BY mmsi ORDER BY ts)),
        b AS (SELECT *, (port IS NOT NULL AND (pport IS DISTINCT FROM port OR ts - pts > INTERVAL {lc.visit_gap_h} HOUR))::INT AS new_v,
                     (port IS NOT NULL AND pport IS NULL AND ts - pts <= INTERVAL {lc.approach_gap_h} HOUR) AS seen_out FROM a),
        c AS (SELECT *, sum(new_v) OVER (PARTITION BY mmsi ORDER BY ts) AS v FROM b),
        d AS (SELECT * FROM c WHERE port IS NOT NULL),
        d2 AS (SELECT *, coalesce(lag(st) OVER (PARTITION BY mmsi, v ORDER BY ts), false) AS pst FROM d)
        SELECT *, sum((st AND NOT pst)::INT) OVER (PARTITION BY mmsi, v ORDER BY ts) AS run FROM d2""")
    vis = con.sql("""SELECT mmsi, v, any_value(port) AS port, min(ts) AS v_start, max(ts) AS v_end, arg_max(nts, ts) AS leave,
                            coalesce(bool_or(seen_out AND new_v = 1), false) AS approach_seen
                     FROM e GROUP BY mmsi, v""").df()
    stops = con.sql(f"""SELECT mmsi, v, run, any_value(port) AS port, min(ts) AS s, max(ts) AS t, median(lat) AS lat, median(lon) AS lon,
                               avg((nav_status = 5)::INT) AS moored_share, avg((nav_status = 1)::INT) AS anchor_share,
                               avg((zone = 'berth')::INT) AS berth_zone_share, count(*) AS n
                        FROM e WHERE st GROUP BY mmsi, v, run HAVING max(ts) - min(ts) >= INTERVAL {lc.stop_min} MINUTE""").df()
    for df, cols in [(vis, ["v_start", "v_end", "leave"]), (stops, ["s", "t"])]:
        for c in cols:
            df[c] = to_us(df[c])
    return vis, stops


def classify_stops(stops: pd.DataFrame, lc: LabelCfg) -> tuple[pd.DataFrame, set[int]]:
    """Each stop → berth / anchor / unclear, using status, the berth zone and a berth map learned from moored stops."""
    b = lc.berth
    s = stops.copy()
    s["dur_h"] = hours(s.t - s.s)
    s["c9"] = (
        np.fromiter((h3i.latlng_to_cell(a, c, b.res) for a, c in zip(s.lat, s.lon, strict=True)), np.uint64, len(s))
        if len(s)
        else np.array([], dtype=np.uint64)
    )
    moor, anch = s.moored_share >= b.status_share, s.anchor_share >= b.status_share
    cs = pd.DataFrame({"c9": s.c9, "anch": anch}).groupby("c9").anch.mean().rename("anchor_share").to_frame()
    cs["moored_ships"] = s[moor].groupby("c9").mmsi.nunique().reindex(cs.index).fillna(0).astype(int)
    core = cs[(cs.moored_ships >= b.min_ships) & (cs.anchor_share <= b.max_anchor)].index
    anchor_cells = set(cs[cs.anchor_share > 0.5].index.astype("uint64").tolist())
    berth_map: set[int] = set()
    for c in core:
        berth_map.update(x for x in h3i.grid_disk(int(c), b.ring) if x not in anchor_cells)
    in_map = s.c9.astype("uint64").isin(berth_map)
    in_zone = s.berth_zone_share >= 0.5
    s["cls"] = np.select([anch, moor | in_map | in_zone], ["anchor", "berth"], "unclear")
    return s, berth_map


def merge_same_port(vis: pd.DataFrame, stops: pd.DataFrame, gap_h: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """US option: back-to-back visits to the same port less than `gap_h` apart become one visit."""
    v = vis.sort_values(["mmsi", "v_start"]).reset_index(drop=True)
    by = v.groupby("mmsi")
    gap = hours(v.v_start - by.leave.shift())
    new = ~((v.port == by.port.shift()) & (v.mmsi == v.mmsi.shift()) & (gap < gap_h))
    v["g"] = new.cumsum()
    key = v.set_index(["mmsi", "v"]).g
    g = v.groupby("g")
    m = (
        g.agg(
            mmsi=("mmsi", "first"),
            port=("port", "first"),
            v_start=("v_start", "min"),
            v_end=("v_end", "max"),
            leave=("leave", "last"),
            approach_seen=("approach_seen", "first"),
        )
        .reset_index()
        .rename(columns={"g": "v"})
    )
    s = stops.copy()
    s["v"] = key.reindex(pd.MultiIndex.from_arrays([s.mmsi, s.v])).to_numpy()
    return m, s


def build_visits(vis: pd.DataFrame, stops: pd.DataFrame) -> pd.DataFrame:
    """Add `arrived` (first stop) and `arrived_berth` (first berth stop) to the visits."""
    s = stops.sort_values(["mmsi", "v", "s"])
    first = s.groupby(["mmsi", "v"]).agg(arrived=("s", "first"), first_cls=("cls", "first"), n_stops=("s", "size"))
    berth = s[s.cls == "berth"].groupby(["mmsi", "v"]).s.min().rename("arrived_berth")
    V = vis.set_index(["mmsi", "v"]).join(first).join(berth).reset_index()
    V["n_stops"] = V.n_stops.fillna(0).astype(int)
    return V


def add_legs(arr: pd.DataFrame, V: pd.DataFrame, no_cut: list[str]) -> pd.DataFrame:
    """leg_start = end of the ship's latest earlier visit with a stop (not at a no-cut port); prev_port = that port."""
    calls = V[V.arrived.notna() & ~V.port.isin(no_cut)][["mmsi", "v_end", "port"]].rename(
        columns={"port": "prev_port", "v_end": "leg_start"}
    )
    calls = calls.sort_values("leg_start")
    a = arr.sort_values("v_start")
    out = pd.merge_asof(a, calls, left_on="v_start", right_on="leg_start", by="mmsi", allow_exact_matches=False, direction="backward")
    return out.sort_values("arrived", kind="stable").reset_index(drop=True)


def arrival_id(mmsi: pd.Series, v_start: pd.Series) -> np.ndarray:
    """Stable arrival id from (ship, visit start): the same arrival gets the same id however much later data is added."""
    h = pd.util.hash_pandas_object(pd.DataFrame({"m": mmsi.to_numpy(), "v": to_us(v_start).to_numpy()}), index=False)
    return h.to_numpy().view("int64")


def destination_at(con: duckdb.DuckDBPyConnection, arr: pd.DataFrame, aliases: dict[str, list[str]]) -> pd.Series:
    """Port named by the ship's latest Destination at its arrival time (null if none of ours)."""
    has = scalar(con, "SELECT count(destination) FROM p")
    if not has or not len(arr):
        return pd.Series(None, index=arr.index, dtype=object)
    con.register("arr_q", arr[["mmsi", "arrived"]].reset_index().rename(columns={"index": "k"}))
    d = con.sql("""SELECT a.k, p.destination FROM arr_q a ASOF JOIN (SELECT mmsi, ts, destination FROM p WHERE destination IS NOT NULL) p
                   ON a.mmsi = p.mmsi AND a.arrived >= p.ts""").df()
    con.unregister("arr_q")
    m = dest_map(d.destination, aliases).set_index("destination").port
    return d.set_index("k").destination.map(m).reindex(arr.index)


def run(cfg: Config) -> LabelPaths:
    """Label stage: read ingested pings, write visits / stops / arrivals and the resolved ports."""
    lc = cfg.labels
    out = paths(cfg)
    cfg.labels_dir.mkdir(parents=True, exist_ok=True)
    con = connect(cfg.duckdb_memory_gb, cfg.source_dir / "_duckdb")
    n_days = pings_view(con, cfg.pings_dir)
    cells, seeds, plog = resolve_ports(cfg, con)
    for line in plog:
        LOG.info("ports: %s", line)
    con.register("port_cells_df", cells)
    con.execute("CREATE OR REPLACE TABLE port_cells AS SELECT * FROM port_cells_df")
    LOG.info("%d days of pings; %d ports, %d port cells", n_days, cells.port.nunique(), len(cells))

    vis, stops = visit_tables(con, lc)
    stops, berth_map = classify_stops(stops, lc)
    if lc.same_port_merge_h:
        vis, stops = merge_same_port(vis, stops, lc.same_port_merge_h)
    V = build_visits(vis, stops)

    arr = V[V.arrived.notna() & V.approach_seen & ~V.port.isin(cfg.ports.drop)].copy()
    if lc.start:
        arr = arr[arr.arrived >= pd.Timestamp(lc.start)]
    arr = add_legs(arr, V, cfg.ports.no_cut)
    arr["id"] = arrival_id(arr.mmsi, arr.v_start)
    arr["target"] = arr.arrived if lc.target == "arrived" else arr.arrived_berth
    w0 = arr.target - pd.Timedelta(hours=cfg.features.approach_h)
    arr["win_start"] = arr.leg_start.where(arr.leg_start > w0, w0)

    # flags
    spec = P.load(cfg.ports.file)
    arr["dest_port_at_arrival"] = destination_at(con, arr, spec.aliases)
    arr["transit"] = arr.arrived_berth.isna() & arr.dest_port_at_arrival.notna() & (arr.dest_port_at_arrival != arr.port)
    lens = con.sql("SELECT mmsi, max(length) AS length FROM p GROUP BY mmsi").df().set_index("mmsi").length
    arr["length"] = arr.mmsi.map(lens)
    arr["small_craft"] = ~(arr.length >= lc.min_length_m) if lc.min_length_m else False
    arr["short_hop"] = ((hours(arr.v_start - arr.leg_start) < lc.min_sea_h) & (arr.prev_port != arr.port)) if lc.min_sea_h else False
    arr["no_target"] = arr.target.isna()
    arr["dropped"] = (arr.transit & lc.drop_transit_stops) | arr.small_craft | arr.short_hop | arr.no_target

    ship_days = con.sql("SELECT DISTINCT mmsi, date FROM p").df()
    ship_days["date"] = pd.to_datetime(ship_days.date).astype("datetime64[us]")
    days_seen = ship_days.groupby("mmsi").size()
    kept = arr[~arr.dropped]
    per_day = kept.groupby("mmsi").size() / kept.groupby("mmsi").mmsi.first().map(days_seen)
    shuttles = set(per_day.index[per_day >= lc.shuttle_calls_per_day].tolist())
    arr["shuttle_all"] = arr.mmsi.isin(shuttles)

    V.to_parquet(out.visits, index=False)
    stops.drop(columns=["c9"]).to_parquet(out.stops, index=False)
    arr.to_parquet(out.arrivals, index=False)
    ship_days.to_parquet(out.ship_days, index=False)
    cells.to_parquet(out.ports, index=False)
    seeds.to_parquet(out.seeds, index=False)
    m = arr[~arr.dropped]
    sh = hours(m.arrived_berth - m.arrived).dropna()
    summary: dict[str, Any] = {
        "visits": len(V),
        "stops": len(stops),
        "candidate_arrivals": len(arr),
        "arrivals_kept": int((~arr.dropped).sum()),
        "dropped": {k: int(arr[k].sum()) for k in ["transit", "small_craft", "short_hop", "no_target"]},
        "transit_dropped": bool(lc.drop_transit_stops),
        "shuttle_ships_all_data": sorted(int(x) for x in shuttles),
        "shuttle_arrivals_all_data": int(m.shuttle_all.sum()),
        "berth_map_cells": len(berth_map),
        "first_stop_class": m.first_cls.value_counts(normalize=True).round(4).to_dict(),
        "berthed_share": float(m.arrived_berth.notna().mean()) if len(m) else None,
        "label_shift_ge_1h_share": float((sh >= 1).mean()) if len(sh) else None,
        "label_shift_median_h_if_ge_1h": float(sh[sh >= 1].median()) if (sh >= 1).any() else None,
        "arrivals_by_port": m.port.value_counts().to_dict(),
        "ports_log": plog,
        "target": lc.target,
    }
    write_json(out.summary, summary)
    LOG.info(
        "%d visits, %d candidate arrivals, %d kept (dropped: %s); %d shuttle ships",
        len(V),
        len(arr),
        summary["arrivals_kept"],
        summary["dropped"],
        len(shuttles),
    )
    con.close()
    return out
