"""Look-back aggregates over past events (DK v3.1 `past()`)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def past(
    keys: np.ndarray, times: np.ndarray, ev_keys: np.ndarray, ev_times: np.ndarray, ev_vals: np.ndarray, window_h: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and count of `ev_vals` over events with the same key and time in [t − window, t).

    An event exactly at t is not counted, so a moment never sees an event that happens at the same instant.
    Events with a null value are ignored. Without `window_h` every earlier event counts.
    """
    mean, cnt = np.full(len(keys), np.nan), np.zeros(len(keys))
    ev = pd.DataFrame({"k": ev_keys, "t": ev_times, "v": ev_vals}).dropna(subset=["v", "t"]).sort_values("t", kind="stable")
    keys = np.asarray(keys)
    times = np.asarray(times).astype("datetime64[us]")
    for k, e in ev.groupby("k"):
        idx = np.where(keys == k)[0]
        if not len(idx):
            continue
        et = e.t.to_numpy().astype("datetime64[us]")
        cs = np.concatenate([[0.0], np.cumsum(e.v.to_numpy(dtype=float))])
        t = times[idx]
        hi = np.searchsorted(et, t, "left")
        lo = np.searchsorted(et, t - np.timedelta64(int(window_h * 3600), "s"), "left") if window_h else np.zeros_like(hi)
        n = hi - lo
        cnt[idx] = n
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[idx] = np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
    return mean, cnt
