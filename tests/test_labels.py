"""Labels: arrivals match the simulated berth arrivals; transit stops, shuttles and legs are flagged right; port resolution rules."""

from __future__ import annotations

import pandas as pd
import pytest

from vessel_eta import labels
from vessel_eta import ports as P
from vessel_eta import synthetic as S
from vessel_eta.config import Config


@pytest.fixture(scope="module")
def arr(labelled: Config) -> pd.DataFrame:
    return pd.read_parquet(labels.paths(labelled).arrivals)


def _kept_truth(world, cfg: Config) -> pd.DataFrame:
    end = pd.Timestamp(cfg.source.end) + pd.Timedelta(days=1) - pd.Timedelta(minutes=40)
    t = world.truth[(world.truth.arrived < end) & ~world.truth.mmsi.isin([219000090, 219000091])]
    return t.assign(arrived=t.arrived.astype("datetime64[us]")).reset_index(drop=True)


def test_arrivals_match_truth(arr: pd.DataFrame, world, labelled: Config) -> None:
    truth = _kept_truth(world, labelled)
    truth = truth.assign(arrived=truth.first_stop.where(truth.anchored_inside, truth.arrived).astype("datetime64[us]"))
    got = arr[~arr.transit].sort_values("arrived")
    m = pd.merge_asof(
        truth.sort_values("arrived"),
        got[["mmsi", "port", "arrived"]].rename(columns={"arrived": "got"}),
        left_on="arrived",
        right_on="got",
        by=["mmsi", "port"],
        direction="nearest",
        tolerance=pd.Timedelta(minutes=10),
    )
    assert m.got.notna().mean() >= 0.97, m[m.got.isna()]
    assert ((m.got - m.arrived).abs().dropna() <= pd.Timedelta(minutes=5)).all()
    assert len(got) <= len(truth) + 2


def test_waiters_arrive_at_berth_not_anchorage(arr: pd.DataFrame, world, labelled: Config) -> None:
    truth = _kept_truth(world, labelled)
    waited = truth[truth.waited]
    assert len(waited) >= 10
    got = arr[~arr.dropped]
    assert (got.first_cls == "berth").mean() > 0.95  # waits outside the circle are not port stops
    assert (got.arrived_berth == got.arrived).mean() > 0.95


def test_anchor_inside_port_moves_berth_label(arr: pd.DataFrame, world, labelled: Config) -> None:
    t = _kept_truth(world, labelled)
    t = t[t.anchored_inside].iloc[0]
    a = arr[(arr.mmsi == 219000013) & (arr.port == t.port)]
    a = a.iloc[(a.arrived - t.first_stop).abs().argmin()]
    assert abs(a.arrived - t.first_stop) <= pd.Timedelta(minutes=5)  # arrived = the anchor stop
    assert abs(a.arrived_berth - t.arrived) <= pd.Timedelta(minutes=5)  # arrived_berth = the berth stop, ~4 h later
    assert a.first_cls == "anchor" and not a.dropped


def test_transit_stop_is_dropped(arr: pd.DataFrame) -> None:
    t = arr[(arr.mmsi == 219000006) & (arr.port == "C")].sort_values("arrived").iloc[0]
    assert t.transit and t.dropped and t.dest_port_at_arrival == "B" and pd.isna(t.arrived_berth)
    assert arr.transit.sum() == 1


def test_shuttle_flagged(arr: pd.DataFrame) -> None:
    assert set(arr.mmsi[arr.shuttle_all]) == {219000007}


def test_legs(arr: pd.DataFrame, labelled: Config) -> None:
    V = pd.read_parquet(labels.paths(labelled).visits)
    a = arr[arr.leg_start.notna()]
    assert (a.leg_start < a.v_start).all()
    assert (a.win_start >= a.target - pd.Timedelta(hours=72)).all() and (a.win_start >= a.leg_start).all()
    # leg_start is the end of the ship's previous visit with a stop
    for _, r in a.sample(10, random_state=0).iterrows():
        prev = V[(V.mmsi == r.mmsi) & V.arrived.notna() & (V.v_end < r.v_start)].sort_values("v_end").iloc[-1]
        assert prev.v_end == r.leg_start and prev.port == r.prev_port
    assert arr.id.is_unique


def test_arrival_id_stable() -> None:
    m = pd.Series([219000001, 219000002])
    v = pd.Series(pd.to_datetime(["2026-09-01 10:00", "2026-09-02 11:00"]))
    assert (labels.arrival_id(m, v) == labels.arrival_id(m.iloc[::-1], v.iloc[::-1])[::-1]).all()


def test_circle_cells_nearest_centre() -> None:
    a = P.Port("X", 56.0, 10.0, 6)
    b = P.Port("Y", 56.0, 10.12, 6)  # 7.5 km apart: circles overlap
    cells = P.circle_cells([a, b])
    assert cells.cell.is_unique
    import h3.api.basic_int as h3i

    from vessel_eta.util import hav_km

    for c, p in zip(cells.cell, cells.port, strict=True):
        la, lo = h3i.cell_to_latlng(int(c))
        da, db = hav_km(la, lo, a.lat, a.lon), hav_km(la, lo, b.lat, b.lon)
        assert (p == "X") == (da <= db)


def test_learned_anchorage_and_edits() -> None:
    import h3.api.basic_int as h3i

    spec = P.PortSpec(
        [P.Port("N", 30.0, -90.0, 3), P.Port("S", 29.0, -90.0, 3)],
        7,
        {"min_wait_vessels": 5, "min_wait_share": 0.5, "dilate_k": 0},
        {"merge": {"NS": ["N", "S"]}},
    )
    wcell = h3i.latlng_to_cell(29.85, -90.0, 7)  # waiting cell 17 km south of N
    stats = pd.DataFrame({"cell": [wcell], "lat": [29.85], "lon": [-90.0], "wait_vessels": [8], "wait_share": [0.7]})
    cells, seeds, log = P.resolve(spec, stats)
    z = cells.set_index("cell")
    assert z.loc[wcell, "zone"] == "anchorage" and z.loc[wcell, "port"] == "NS"
    assert set(cells.port) == {"NS"} and list(seeds.port) == ["NS"]
    assert any("NS = N + S" in x for x in log)


def test_synthetic_ports_file(tmp_path) -> None:
    p = tmp_path / "p.yaml"
    p.write_text(S.ports_yaml())
    spec = P.load(p)
    assert spec.names == ["A", "B", "C"] and spec.aliases["B"] == ["BRAVO", "DKBBB"]
