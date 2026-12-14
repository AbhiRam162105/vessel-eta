"""End to end through the CLI: run-all, evaluate and predict on the synthetic world, in under a minute.

A second run mimics NOAA: no crew ETA, sea lanes on, local solar time, sea-lane distance in the rule.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import write_config
from vessel_eta.cli import app

RUNNER = CliRunner()


def _fresh(raw_root: Path, tmp: Path, name: str, extra: str = "") -> Path:
    shutil.copytree(raw_root / "data" / "raw", tmp / "data" / "raw")
    return write_config(tmp, name, extra)


def _run_dir(cfg_path: Path) -> Path:
    runs = sorted((cfg_path.parent / "runs").glob("*"))
    assert len(runs) == 1
    return runs[0]


def test_run_all_evaluate_predict(raw_root: Path, tmp_path: Path) -> None:
    t0 = time.time()
    cfg = _fresh(raw_root, tmp_path, "pipe")
    r = RUNNER.invoke(app, ["run-all", "--config", str(cfg)])
    assert r.exit_code == 0, r.output + repr(r.exception)
    run = _run_dir(cfg)
    for f in [
        "config.yaml",
        "env.json",
        "run.json",
        "test_predictions.parquet",
        "report/summary.json",
        "report/same_moments_vs_reported.csv",
        "report/at_anchor.csv",
        "report/mae_by_band.csv",
        "fold_3/residual.json",
        "fold_3/calib.json",
    ]:
        assert (run / f).exists(), f
    s = json.loads((run / "report" / "summary.json").read_text())
    assert s["band score, all moments"]["model"] < s["band score, all moments"]["rule"]
    env = json.loads((run / "env.json").read_text())
    assert env["packages"]["xgboost"] and "commit" in env

    r = RUNNER.invoke(app, ["evaluate", "--run", str(run)])
    assert r.exit_code == 0, r.output + repr(r.exception)
    assert json.loads((run / "report" / "summary.json").read_text())["band score, all moments"] == s["band score, all moments"]

    q = pd.DataFrame(
        {
            "mmsi": [219000001, 219000004, 219000003],
            "port": ["B", "C", "A"],
            "ts": ["2026-09-08 12:00", "2026-09-08 06:30", "2026-09-07 23:00"],
        }
    )
    qp = tmp_path / "q.csv"
    q.to_csv(qp, index=False)
    r = RUNNER.invoke(app, ["predict", "--run", str(run), "--input", str(qp)])
    assert r.exit_code == 0, r.output + repr(r.exception)
    out = pd.read_csv(run / "predictions_q.csv")
    assert len(out) == 3 and out.eta_hours.ge(0).all() and (out.p_lo <= out.eta_hours + 1e-9).all() and (out.pos_age_h < 1).all()
    assert time.time() - t0 < 60


def test_noaa_like_run(raw_root: Path, tmp_path: Path) -> None:
    extra = """features: {reported_eta: "off", local_solar_time: true}
sealanes: {enabled: true, min_lane_vessels: 2, rule_distance: sealane}
"""
    cfg = _fresh(raw_root, tmp_path, "noaa_like", extra)
    r = RUNNER.invoke(app, ["run-all", "--config", str(cfg)])
    assert r.exit_code == 0, r.output + repr(r.exception)
    run = _run_dir(cfg)
    rj = json.loads((run / "run.json").read_text())
    assert "rep_h" not in rj["features"] and "sea_km" in rj["features"]
    te = pd.read_parquet(run / "test_predictions.parquet")
    assert te.rep_h.isna().all()


@pytest.mark.parametrize("bad", ["--yes-please"])
def test_cli_rejects_unknown_option(bad: str) -> None:
    assert RUNNER.invoke(app, ["train", bad]).exit_code != 0


def test_reference_tolerance() -> None:
    from vessel_eta.evaluate.report import compare_reference

    T = {"median_by_band": pd.DataFrame({"model": [0.30, 12.0]}, index=["(0, 3]", "(36, 48]"])}
    summary = {"band score, all moments": {"model": 6.40}}
    ref = {"summary": {"band score, all moments": {"model": 6.256}}, "median_by_band": {"model": {"(0, 3]": 0.28, "(36, 48]": 12.38}}}
    c = compare_reference(summary, T, ref).set_index("what")["within tolerance"]
    assert c["band score, all moments: model"]  # +2.3%
    assert c["median |error| model (0, 3]"]  # +0.02 h
    assert c["median |error| model (36, 48]"]  # −3.1%
    ref["summary"]["band score, all moments"]["model"] = 6.0
    assert not compare_reference(summary, T, ref).set_index("what")["within tolerance"]["band score, all moments: model"]
