"""The ship itself: size, load, type and its own history (DK v3.1)."""

from __future__ import annotations

import pandas as pd

from ..ingest.schema import is_tanker
from ._history import past
from .queue import History

COLUMNS = ["length", "width", "draft", "draft_ratio", "is_tanker", "ship_calls_before", "ship_port_wait", "ship_port_calls"]
REPORTED = ["ship_rep_bias"]


def add(ds: pd.DataFrame, hist: History) -> pd.DataFrame:
    """draft_ratio (draught ÷ the highest seen so far), is_tanker, and this ship's earlier calls, waits and reported-ETA error."""
    a = hist.arrivals
    ds["draft_ratio"] = ds.draft / ds.draft_max_sofar
    ds["is_tanker"] = is_tanker(ds.vessel_type)
    T, M = ds.ts.to_numpy(), ds.mmsi.to_numpy()
    ds["ship_rep_bias"], _ = past(M, T, a.mmsi.to_numpy(), a.t.to_numpy(), a.rep_bias.to_numpy())
    _, ds["ship_calls_before"] = past(M, T, a.mmsi.to_numpy(), a.t.to_numpy(), pd.Series(1.0, index=a.index).to_numpy())
    sp = (ds.mmsi.astype(str) + "|" + ds.port.astype(str)).to_numpy()
    sp_ev = (a.mmsi.astype(str) + "|" + a.port.astype(str)).to_numpy()
    ds["ship_port_wait"], ds["ship_port_calls"] = past(sp, T, sp_ev, a.t.to_numpy(), a.wait_h.to_numpy())
    return ds
