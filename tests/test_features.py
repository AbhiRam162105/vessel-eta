"""Features: definitions match v3.1 on the synthetic world."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from vessel_eta import features, labels
from vessel_eta.config import Config
from vessel_eta.features._history import past


@pytest.fixture(scope="module")
def ds(featured: Config) -> pd.DataFrame:
    return pd.read_parquet(features.paths(featured).moments)


@pytest.fixture(scope="module")
def pings(featured: Config) -> pd.DataFrame:
    return pd.read_parquet(featured.pings_dir)


def test_feature_list(featured: Config) -> None:
    meta = json.loads(features.paths(featured).meta.read_text())
    assert meta["features"] == features.FEATS and len(features.FEATS) == 55 and meta["has_reported_eta"]
    no_eta = features.feature_list(False)
    assert "rep_h" not in no_eta and "ship_rep_bias" not in no_eta and "base_rule" in no_eta
    assert not set(features.TARGETS) & set(features.FEATS)


def test_moments_inside_window(ds: pd.DataFrame, featured: Config) -> None:
    arr = pd.read_parquet(labels.paths(featured).arrivals).set_index("id")
    assert (ds.y > 0).all()
    assert (ds.ts >= ds.id.map(arr.win_start)).all() and (ds.ts < ds.id.map(arr.v_start)).all()
    assert np.allclose(ds.y, (ds.id.map(arr.target) - ds.ts).dt.total_seconds() / 3600)
    assert not ds.duplicated(["id", "slot"]).any()


def test_reported_eta_is_latest_known(ds: pd.DataFrame, pings: pd.DataFrame) -> None:
    s = ds[ds.eta_lead_h.notna()].sample(200, random_state=1)
    p = pings.set_index(["mmsi", "ts"]).eta_reported
    eta = s.ts + pd.to_timedelta(s.eta_lead_h, unit="h")
    sent = [p.loc[(m, t)] for m, t in zip(s.mmsi, s.ts, strict=True)]
    assert (abs(eta.to_numpy() - np.array(sent, dtype="datetime64[us]")) < np.timedelta64(1, "s")).all()


def test_late_eta_ship(ds: pd.DataFrame) -> None:
    d = ds[(ds.mmsi == 219000002) & ds.rep_h.notna()]
    first = d.groupby("id").head(1)
    assert ((first.rep_h - first.y) > 3).mean() > 0.7  # first ETA of each voyage is about 5 h late
    assert (d.eta_chg_24h >= 1).all() and (d.eta_age_h >= 0).all()


def test_base_rule(ds: pd.DataFrame) -> None:
    near = ds.naive_h < 3
    assert np.allclose(ds.base_rule[near], ds.naive_h[near])
    r = ~near & ds.rep_h.notna()
    assert np.allclose(ds.base_rule[r], ds.rep_h[r])
    assert set(ds.base_src.unique()) <= {0, 1, 2, 3}
    fb = ds.base_src == 3
    assert np.allclose(ds.base_rule[fb], ds.dist_km[fb] / (10 * 1.852))


def test_waiting_and_queue(ds: pd.DataFrame) -> None:
    w = ds[ds.waiting_now == 1]
    assert len(w) > 50
    assert (w.at_anchor == 1).mean() > 0.95 and w.dist_km.between(6, 10).all()
    assert (w.q_wait_now >= 1).all() and (w.q_ahead <= w.q_wait_now - 1).all() and (w.wait_ep_h >= 0).all()
    ep = w.sort_values("ts").groupby("id").wait_ep_h.diff().dropna()
    assert (ep >= 0).mean() > 0.9  # the wait so far grows while waiting
    assert (ds.will_wait == (ds.wait_left_h >= 1)).all()
    assert ((ds.waited_h + ds.wait_left_h) > 0).groupby(ds.id).any().sum() > 10


def test_history_counts_only_past(ds: pd.DataFrame, featured: Config) -> None:
    hist = pd.read_parquet(features.paths(featured).arrival_stats)
    s = ds.sample(100, random_state=2)
    for _, r in s.iterrows():
        n = ((hist.port == r.port) & (hist.t < r.ts) & (hist.t >= r.ts - pd.Timedelta(hours=24))).sum()
        assert r.port_arr_24h == n
        assert r.ship_calls_before == ((hist.mmsi == r.mmsi) & (hist.t < r.ts)).sum()


def test_past_window_edges() -> None:
    t = np.array(["2026-09-01T10:00"], dtype="datetime64[us]")
    ev_t = np.array(["2026-09-01T10:00", "2026-09-01T09:00", "2026-08-31T09:59", "2026-09-01T08:00"], dtype="datetime64[us]")
    mean, cnt = past(np.array(["A"]), t, np.array(["A", "A", "A", "B"]), ev_t, np.array([100.0, 2.0, 4.0, 7.0]), window_h=24)
    assert cnt[0] == 1 and mean[0] == 2.0  # same instant excluded, 24 h + 1 min ago excluded, other key excluded
    mean, cnt = past(np.array(["A"]), t, np.array(["A", "A", "A"]), ev_t[:3], np.array([100.0, 2.0, 4.0]))
    assert cnt[0] == 2 and mean[0] == 3.0
