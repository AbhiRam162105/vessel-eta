"""Results tables of a run (DK v3.1 section 6), written as CSV plus a JSON summary. No plots.

Inputs: the test predictions of every fold (`test_predictions.parquet`) and each arrival's `waited` flag.
Main comparisons, per band of true hours to arrival (0–3, 3–6, 6–12, 12–24, 24–36, 36–48, 48–72):
* model vs the cleaned crew ETA on the same moments (moments that have a valid reported ETA for this port);
* model vs the rule on all moments, and on moments without a reported ETA;
* ships waiting outside the port now (at-anchor subset);
* the 80% interval: coverage and median width, by true and by predicted band;
plus per port, per test period, waiters, P(wait) quality, scenarios and the near-port gate.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..baselines import methods
from ..models.scenarios import PBINS
from .metrics import auc, band_score, bands, by_band, rel_score

LOG = logging.getLogger(__name__)


def vs(d: pd.DataFrame, a: str, b: str, na: str, nb: str, bins: list[float]) -> pd.DataFrame:
    """Two predictions side by side on the same moments, per band: n, median, MAE, bias, share within ±2 h."""
    ta, tb = by_band(d, d[a], bins), by_band(d, d[b], bins)
    n = bands(d.y, bins).astype(str).value_counts().reindex(ta.index, fill_value=0)
    return pd.concat(
        {
            "n": n,
            f"{na} median": ta.median_abs,
            f"{nb} median": tb.median_abs,
            f"{na} MAE": ta.MAE,
            f"{nb} MAE": tb.MAE,
            f"{na} bias": ta.bias,
            f"{nb} bias": tb.bias,
            f"{na} ±2h": ta.within_2h,
            f"{nb} ±2h": tb.within_2h,
        },
        axis=1,
    )


def _anchor_row(d: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            "moments": len(d),
            "arrivals": d.id.nunique(),
            "model median error": (d.p_model - d.y).abs().median(),
            "model MAE": (d.p_model - d.y).abs().mean(),
            "model bias": (d.p_model - d.y).mean(),
            "rule median error": (d.base_rule - d.y).abs().median(),
            "rule MAE": (d.base_rule - d.y).abs().mean(),
            "rank correlation model vs truth": d[["p_model", "y"]].corr("spearman").iloc[0, 1] if len(d) > 2 else np.nan,
        }
    )


def tables(te: pd.DataFrame, waited: pd.Series, bins: list[float], n_folds: int) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Every results table, and the summary numbers."""
    te = te.copy()
    T: dict[str, pd.DataFrame] = {}
    M = methods(te)
    for k in ("naive", "reported", "rule"):
        T[f"baselines_{k}"] = by_band(te, M[k], bins)
    T["median_by_band"] = pd.concat({k: by_band(te, v, bins)["median_abs"] for k, v in M.items()}, axis=1)
    T["mae_by_band"] = pd.concat({k: by_band(te, v, bins)["MAE"] for k, v in M.items()}, axis=1)
    T["within2h_by_band"] = pd.concat({k: by_band(te, v, bins)["within_2h"] for k, v in M.items()}, axis=1)
    has = te.rep_h.notna()
    T["same_moments_vs_reported"] = vs(te[has], "rep_h", "p_model", "reported", "model", bins)
    T["no_reported_eta"] = vs(te[~has], "base_rule", "p_model", "rule", "model", bins)
    T["all_moments_vs_rule"] = vs(te, "base_rule", "p_model", "rule", "model", bins)

    per = []
    for k in range(n_folds):
        d = te[te.fold == k]
        h = d.rep_h.notna()
        per.append(
            {
                "period": k + 1,
                "test arrivals": d.id.nunique(),
                "rule (all)": band_score(d, d.base_rule, bins),
                "model (all)": band_score(d, d.p_model, bins),
                "rule MAE (all)": (d.base_rule - d.y).abs().mean(),
                "model MAE (all)": (d.p_model - d.y).abs().mean(),
                "reported (same)": band_score(d[h], d.rep_h[h], bins),
                "model (same)": band_score(d[h], d.p_model[h], bins),
            }
        )
    T["per_period"] = pd.DataFrame(per).set_index("period")

    te["band"] = bands(te.y, bins)
    te["pband"] = pd.cut(te.p_model, PBINS, include_lowest=True)
    te["iv_width"] = te.p_hi - te.p_lo
    T["interval_true_band"] = te.groupby("band", observed=True).agg(
        moments=("y", "size"), coverage=("in80", "mean"), median_width=("iv_width", "median")
    )
    T["interval_pred_band"] = te.groupby("pband", observed=True).agg(
        moments=("y", "size"), coverage=("in80", "mean"), median_width=("iv_width", "median")
    )

    for c, col in [("ae_rep", "rep_h"), ("ae_rule", "base_rule"), ("ae_model", "p_model")]:
        te[c] = (te[col] - te.y).abs()
    for c, col in [("e_rep", "rep_h"), ("e_model", "p_model")]:
        te[c] = te[col] - te.y
    near = te[te.y <= 24]
    g, g2 = near.groupby("port", observed=True), near[near.rep_h.notna()].groupby("port", observed=True)
    pt = pd.DataFrame(
        {
            "arrivals": g.id.nunique(),
            "rule (all)": g.ae_rule.median(),
            "model (all)": g.ae_model.median(),
            "rule MAE (all)": g.ae_rule.mean(),
            "model MAE (all)": g.ae_model.mean(),
            "share with reported": g2.size() / g.size(),
            "reported (same)": g2.ae_rep.median(),
            "model (same)": g2.ae_model.median(),
        }
    )
    T["by_port"] = pt[pt.arrivals >= 3].sort_values("arrivals", ascending=False)

    te["waited"] = te.id.map(waited).fillna(False).astype(bool)
    g, gh = te.groupby("waited"), te[te.rep_h.notna()].groupby("waited")
    T["waited"] = pd.DataFrame(
        {
            "arrivals": g.id.nunique(),
            "rule median (all)": g.ae_rule.median(),
            "model median (all)": g.ae_model.median(),
            "reported median (same)": gh.ae_rep.median(),
            "model median (same)": gh.ae_model.median(),
            "reported bias (same)": gh.e_rep.mean(),
            "model bias (same)": gh.e_model.mean(),
        }
    )
    g = te.groupby("pband", observed=True)
    T["by_predicted_band"] = pd.DataFrame({"moments": g.size(), "rule": g.ae_rule.median(), "model": g.ae_model.median()})

    yw = te.will_wait.to_numpy()
    brier, brier0 = float(np.mean((te.p_wait - yw) ** 2)), float(np.mean((yw.mean() - yw) ** 2))
    wait_q = {
        "moments": len(te),
        "share with wait ahead": float(yw.mean()),
        "AUC": auc(yw, te.p_wait.to_numpy()),
        "Brier": brier,
        "Brier of base rate": brier0,
        "skill (1 - Brier / base)": 1 - brier / brier0 if brier0 else np.nan,
    }
    rel = te.assign(pbin=pd.cut(te.p_wait, [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)).groupby("pbin", observed=True)
    T["wait_calibration"] = pd.DataFrame({"moments": rel.size(), "mean P(wait)": rel.p_wait.mean(), "observed share": rel.will_wait.mean()})

    def scen_rows(d: pd.DataFrame, name: str, pcol: str, lo: str, hi: str) -> pd.DataFrame:
        e = d[pcol] - d.y
        g = pd.DataFrame(
            {
                "band": d.band,
                "ae": e.abs(),
                "e": e,
                "in": (d.y >= d[lo]) & (d.y <= d[hi]),
                "w": d[hi] - d[lo],
                "ae1": (d.p_model - d.y).abs(),
                "in1": d.in80,
                "w1": d.iv_width,
            }
        ).groupby("band", observed=True)
        return pd.DataFrame(
            {
                "scenario": name,
                "moments": g.size(),
                "scenario median error": g.ae.median(),
                "scenario bias": g.e.mean(),
                "single-model median error": g.ae1.median(),
                "scenario range: share inside": g["in"].mean(),
                "scenario range: median width": g.w.median(),
                "single range: share inside": g.in1.mean(),
                "single range: median width": g.w1.median(),
            }
        )

    T["scenarios"] = pd.concat(
        [
            scen_rows(te[te.will_wait == 0], "no wait ahead (if it doesn't)", "p_nw", "nw_lo", "nw_hi"),
            scen_rows(te[te.will_wait == 1], "wait ahead (if it waits)", "p_w", "w_lo", "w_hi"),
        ]
    )
    likely_w = te.p_wait >= 0.5
    te["in_pick"] = np.where(likely_w, (te.y >= te.w_lo) & (te.y <= te.w_hi), (te.y >= te.nw_lo) & (te.y <= te.nw_hi))
    te["w_pick"] = np.where(likely_w, te.w_hi - te.w_lo, te.nw_hi - te.nw_lo)
    te["in_either"] = ((te.y >= te.nw_lo) & (te.y <= te.nw_hi)) | ((te.y >= te.w_lo) & (te.y <= te.w_hi))
    te["in_mix"], te["w_mix"] = (te.y >= te.mix_lo) & (te.y <= te.mix_hi), te.mix_hi - te.mix_lo
    g = te.groupby("pband", observed=True)
    T["live_ranges"] = pd.DataFrame(
        {
            "moments": g.size(),
            "single range: inside": g.in80.mean(),
            "single range: width": g.iv_width.median(),
            "likelier scenario: inside": g.in_pick.mean(),
            "likelier scenario: width": g.w_pick.median(),
            "inside one of the two": g.in_either.mean(),
            "mixture 10-90%: inside": g.in_mix.mean(),
            "mixture 10-90%: width": g.w_mix.median(),
        }
    )
    T["waiters"] = pd.DataFrame(
        {
            k: {
                "arrivals": d.id.nunique(),
                "moments": len(d),
                "reported median error": d.ae_rep[d.rep_h.notna()].median(),
                "reported bias": d.e_rep[d.rep_h.notna()].mean(),
                "model median error": d.ae_model.median(),
                "model bias": d.e_model.mean(),
                "mixture median error": (d.p_mix - d.y).abs().median(),
                "mixture bias": (d.p_mix - d.y).mean(),
                "'if it waits' median error": (d.p_w - d.y).abs().median(),
                "'if it waits' bias": (d.p_w - d.y).mean(),
                "mean P(wait)": d.p_wait.mean(),
            }
            for k, d in [("waited >= 1 h", te[te.waited]), ("did not wait", te[~te.waited])]
        }
    ).T
    an = te[te.waiting_now == 1]
    anchor = an.groupby("band", observed=True)[["id", "p_model", "y", "base_rule"]].apply(_anchor_row) if len(an) else pd.DataFrame()
    if len(an):
        anchor.loc["all"] = _anchor_row(an)
        anchor.index = anchor.index.map(str)
    T["at_anchor"] = anchor
    nr = te[te.rep_h.isna() & (te.y <= 6)]
    T["near_port_gate"] = (
        vs(nr, "base_rule", "p_ungated", "rule", "no gate", bins).join(
            by_band(nr, nr.p_model, bins)[["median_abs", "MAE", "bias", "within_2h"]].rename(columns=lambda c: f"final {c}")
        )
        if len(nr)
        else pd.DataFrame()
    )

    summary: dict[str, Any] = {
        "band score, all moments": {k: band_score(te, v, bins) for k, v in M.items() if k not in ("naive", "reported")},
        "relative score, all moments": {k: rel_score(te, v, bins) for k, v in M.items() if k not in ("naive", "reported")},
        "MAE, all moments": {k: float((v - te.y).abs().mean()) for k, v in M.items() if k not in ("naive", "reported")},
        "band score, moments with reported ETA": {
            "reported": band_score(te[has], te.rep_h[has], bins),
            "model": band_score(te[has], te.p_model[has], bins),
        }
        if has.any()
        else {},
        "MAE, moments with reported ETA": {"reported": float(te.ae_rep[has].mean()), "model": float(te.ae_model[has].mean())}
        if has.any()
        else {},
        "at anchor (waiting outside now)": {
            "moments": int(len(an)),
            "model MAE": float(an.ae_model.mean()) if len(an) else None,
            "rule MAE": float(an.ae_rule.mean()) if len(an) else None,
        },
        "interval": {"coverage": float(te.in80.mean()), "median width": float(te.iv_width.median())},
        "wait model": wait_q,
        "test": {"moments": len(te), "arrivals": int(te.id.nunique())},
    }
    return T, summary


def compare_reference(
    summary: dict[str, Any],
    T: dict[str, pd.DataFrame],
    ref: dict[str, Any],
    rel_tol: float = 0.03,
    band_abs_h: float = 0.1,
    band_rel: float = 0.05,
) -> pd.DataFrame:
    """This run's headline numbers next to a reference run's (e.g. v3.1).

    Tolerance (docs/decisions.md): summary scores within `rel_tol`; per-band medians within `band_abs_h` hours or `band_rel`.
    """
    rows = []
    for sect, vals in ref.get("summary", {}).items():
        for k, v in vals.items():
            ours = summary.get(sect, {}).get(k)
            rows.append({"what": f"{sect}: {k}", "reference": v, "this run": ours, "per_band": False})
    for k, vals in ref.get("median_by_band", {}).items():
        for band, v in vals.items():
            ours = T["median_by_band"].get(k, pd.Series(dtype=float)).get(band)
            rows.append({"what": f"median |error| {k} {band}", "reference": v, "this run": ours, "per_band": True})
    df = pd.DataFrame(rows)
    if len(df):
        r, o = df.reference.astype(float), pd.to_numeric(df["this run"], errors="coerce")
        df["rel diff"] = (o - r) / r.abs()
        ok_band = ((o - r).abs() <= band_abs_h) | (df["rel diff"].abs() <= band_rel)
        df["within tolerance"] = np.where(df.per_band, ok_band, df["rel diff"].abs() <= rel_tol)
    return df.drop(columns="per_band")


def write(
    run_dir: Path, te: pd.DataFrame, waited: pd.Series, bins: list[float], n_folds: int, reference: str | None = None
) -> dict[str, Any]:
    """Compute every table and write them to `run_dir/report/`; returns the summary."""
    out = run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    T, summary = tables(te, waited, bins, n_folds)
    for name, tb in T.items():
        tb.to_csv(out / f"{name}.csv")
    if reference:
        ref = json.loads(Path(reference).read_text())
        cmp = compare_reference(summary, T, ref)
        cmp.to_csv(out / "reference_comparison.csv", index=False)
        summary["reference"] = {
            "file": reference,
            "rows": len(cmp),
            "within tolerance": int(cmp["within tolerance"].sum()) if len(cmp) else 0,
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=_num))
    LOG.info("report: %d tables in %s", len(T), out)
    return summary


def _num(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    return str(x)
