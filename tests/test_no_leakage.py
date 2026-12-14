"""Leakage: features never change when later data is removed; splits never share a voyage; fitting never sees test truths."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import write_config
from vessel_eta import features, labels, train
from vessel_eta.config import Config, load_config
from vessel_eta.evaluate import splits
from vessel_eta.models.eta import Booster

CUT = pd.Timestamp("2026-09-05 13:07")


@pytest.fixture(scope="module")
def truncated(featured: Config, tmp_path_factory: pytest.TempPathFactory) -> Config:
    """The same world with every position after CUT removed, labelled from scratch."""
    root = tmp_path_factory.mktemp("cut")
    cfg = load_config(write_config(root))
    for part in sorted(featured.pings_dir.glob("date=*/part.parquet")):
        d = pd.read_parquet(part)
        d = d[d.ts <= CUT]
        if len(d):
            out = cfg.pings_dir / part.parent.name / "part.parquet"
            out.parent.mkdir(parents=True)
            d.to_parquet(out, index=False)
    labels.run(cfg)
    return cfg


def test_features_unchanged_by_later_data(featured: Config, truncated: Config) -> None:
    full = pd.read_parquet(features.paths(featured).moments)
    arr = pd.read_parquet(labels.paths(featured).arrivals)
    spec = arr[arr.target.notna()]
    cut, _, meta = features.compute(truncated, spec)
    slot = pd.Timedelta(minutes=featured.features.slot_min)
    a = full[full.slot + slot <= CUT].set_index(["id", "slot"]).sort_index()
    b = cut.set_index(["id", "slot"]).sort_index().reindex(a.index)
    assert len(a) > 500 and b.ts.notna().all()
    for c in meta["features"]:
        x, y = a[c], b[c]
        if x.dtype == object or str(x.dtype) in ("string", "str"):
            same = x.astype(str) == y.astype(str)
        else:
            same = np.isclose(x.astype(float), y.astype(float), equal_nan=True)
        assert np.all(same), f"{c} changes when data after {CUT} is removed: {(~np.asarray(same)).sum()} moments"


def test_known_arrivals_unchanged(featured: Config, truncated: Config) -> None:
    full = pd.read_parquet(labels.paths(featured).arrivals).set_index("id")
    cut = pd.read_parquet(labels.paths(truncated).arrivals).set_index("id")
    known = full[full.target + pd.Timedelta(minutes=featured.labels.stop_min) <= CUT]
    assert set(known.index) <= set(cut.index)
    pd.testing.assert_frame_equal(
        known[["target", "leg_start", "prev_port", "win_start"]], cut.loc[known.index, ["target", "leg_start", "prev_port", "win_start"]]
    )


def test_folds_never_share_a_voyage(featured: Config) -> None:
    arr = train.model_arrivals(featured, pd.read_parquet(labels.paths(featured).arrivals))
    for f in splits.folds(arr, featured.split):
        tr, va, te = set(f.train_ids), set(f.val_ids), set(f.test_ids)
        assert tr and va and te and not (tr & va) and not (tr & te) and not (va & te)
        t = arr.set_index("id").target
        assert t[list(tr)].max() < f.val_from <= t[list(va)].min() and t[list(va)].max() < f.test_from <= t[list(te)].min()


def test_shuttles_use_only_past(featured: Config) -> None:
    arr = pd.read_parquet(labels.paths(featured).arrivals)
    sd = pd.read_parquet(labels.paths(featured).ship_days)
    assert splits.shuttles(arr, sd, pd.Timestamp("2026-09-09"), 2.0) == {219000007}
    late = arr.assign(target=arr.target.where(arr.mmsi != 219000007, pd.Timestamp("2026-09-20")))
    assert 219000007 not in splits.shuttles(late, sd, pd.Timestamp("2026-09-09"), 2.0)


def test_fitting_ignores_test_truth(featured: Config) -> None:
    ds = pd.read_parquet(features.paths(featured).moments)
    arr = train.model_arrivals(featured, pd.read_parquet(labels.paths(featured).arrivals))
    meta = json.loads(features.paths(featured).meta.read_text())
    f = splits.folds(arr, featured.split)[0]
    tr, va, te = (ds[ds.id.isin(ids)].copy() for ids in (f.train_ids, f.val_ids, f.test_ids))
    io = Booster(meta["features"], {c: meta["port_names"] for c in features.CATS})
    fm = train.fit_fold(io, featured, "cpu", tr, va)
    p1 = train.finish(train.predict_fold(io, fm.eta, fm.wait, te), fm.calib, featured)
    te2 = te.assign(y=te.y.sample(frac=1, random_state=0).to_numpy() * 3, will_wait=1 - te.will_wait)
    p2 = train.finish(train.predict_fold(io, fm.eta, fm.wait, te2), fm.calib, featured)
    for c in ["p_model", "p_lo", "p_hi", "p_wait", "p_mix"]:
        assert np.allclose(p1[c], p2[c], equal_nan=True), c


def test_model_ignores_target_columns(featured: Config) -> None:
    ds = pd.read_parquet(features.paths(featured).moments)
    meta = json.loads(features.paths(featured).meta.read_text())
    io = Booster(meta["features"], {c: meta["port_names"] for c in features.CATS})
    x = io.frame(ds)
    assert not {"y", "wait_left_h", "will_wait", "arrived"} & set(x.columns)
