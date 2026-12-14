# Decisions

Where the two source notebooks disagree, the Danish v3.1 model (`ais_dma_residual_eta_v3_1_colab.ipynb`, "DK") wins over the US
model (`ais_residual_eta_colab.ipynb` and its label notebooks, "US"). Each entry says what was chosen, why, and the setting that
changes it. Entries 1–18 are the conflicts listed in `plan.md`. Entries 19 onward came up during the build.

Settings are written `section.key`, as in the YAML configs (`src/vessel_eta/config.py` has every default).

## Conflicts between the notebooks

| # | Topic | Chosen | Setting |
|---|---|---|---|
| 1 | Arrival label | DK: first stop (SOG < 0.5 kn) of ≥ 20 min inside the port's cells. Also computed: `arrived_berth`, the first stop classed as a berth (not at anchor, and moored by status, in the berth zone or in the learned berth map, as in `ais_dma_arrival_check_colab.ipynb`). US loitering counts as a stop only when switched on. | `labels.target`, `labels.use_loiter` (NOAA: on) |
| 2 | Port areas | One ports-file format for both. A circle is cut into res-7 cells, and where circles overlap the nearest centre wins (DK; the US code let the earlier port win). It can learn anchorage cells from a build period and apply the US v2 edits (extend, split, trim, merge). DMA uses circles only, so v3.1 reproduces. | `ports/*.yaml`, `ports.build_start/end` |
| 3 | Visit merging | DK: a gap of more than 2 h or a different port starts a new visit. The US merge of same-port visits under 12 h apart is optional. | `labels.visit_gap_h`, `labels.same_port_merge_h` (NOAA: 12) |
| 4 | Window start | DK: max(end of the previous call, arrival − 72 h). Calls at Kiel never start a leg. The US short-hop filter is optional. | `features.approach_h`, `ports.no_cut`, `labels.min_sea_h` (NOAA: 3) |
| 5 | Transit anchorages | New, as the spec asks. A stop in a port that never reaches a berth, while the ship's Destination names another of our ports, is not a call there. It is flagged `transit` and dropped. NOAA has no Destination, so it is off there. | `labels.drop_transit_stops` (repro: off) |
| 6 | Moments | DK: the ship's first position in each 15-min slot inside the window. y = arrival − that position's time. The US fixed grid with ASOF positions was **not built** (plan said optional). | `features.slot_min` |
| 7 | Speed thresholds | Same values in both. The US-only ones (lane ≥ 3 kn, cruise ≥ 5 kn) are in the `sealanes` block. | `labels.stop_kn`, `sealanes.*` |
| 8 | Rule and residual base | The DK rule is the base. Sea-lane outputs are features (`snap_km`, `sea_km`, `sea_h_cells`, `zone_km`, `detour`, `slow_factor`, `v_ship`, `speed_ratio`, `sea_eta_h`, `progress_3h`). `sea_eta_h` is US B3 without the port entry→wait median. The rule can use sea-lane distance. | `sealanes.enabled` (NOAA: on), `sealanes.rule_distance` |
| 9 | XGBoost settings | DK (eta .03, depth 8, min child weight 5, early stop 200, seed 7). | `model.xgb`, `model.rounds`, `model.early_stop`, `model.seed` |
| 10 | Splits | DK rolling origin: 3 test periods over the latest 45% of arrivals. Validation is the latest 15% of each period's earlier arrivals. | `split.*` |
| 11 | Intervals | DK `add_interval`, per predicted band: the quantile and spread methods are both calibrated on validation and the narrower one is kept. Split into `calibrate` (validation) and `apply` (test or live) so `predict` can use it. | `model.min_cal` |
| 12 | Wait model | DK: P(≥ 1 h of waiting still ahead), the if-wait and if-no-wait models, and their mixture. Isotonic calibration of P(wait) on validation is available but off, because v3.1's P(wait) was already well calibrated (AUC 0.94, Brier skill 0.63). | `model.wait_calibrate` |
| 13 | Congestion | DK live state: ships waiting outside, ships stopped in port, queue position, wait so far, departures and berthings. The US hourly counts of labelled intervals and `waiting_same_cat` were **not built**. | — |
| 14 | Time of day | UTC for DMA (DK). Local solar time (port longitude ÷ 15) for NOAA (US). | `features.local_solar_time` |
| 15 | Ship history | DK `past()`: mean and count of events strictly before the moment. The US `ship_past_ratio` was **not built**. | — |
| 16 | Shuttle ships | v3.1 decided which ships are shuttles (≥ 2 calls a day) from all data, test periods included. That is a small leak. The default decides per fold from arrivals before that fold's test period, and leaves those ships out of that fold's train, validation and test. | `labels.shuttle_scope` (repro: `all`) |
| 17 | Crew ETA | DK cleaning: valid from 1 h before to 30 days after the moment, and only when the destination maps to this port. The latest ETA sent at or before the moment is used. The MMDDHHMM year-rollover parser is in `reported_eta.py` and tested, but DMA sends full dates, so nothing calls it yet. | `features.eta_min_h`, `features.eta_max_d` |
| 18 | Near-port handover | DK gate (distance ÷ speed under 3 h with no valid crew ETA): never, always, only when the model says under 4/6/8 h, or only when P(wait) is under 0.2/0.4. Chosen on validation. Off, as in v3.1. The handover test on v3.1's predictions found no gain. | `model.near_gate` |

## Decisions made during the build

**19. Leak fixes on by default, off in the reproduction config.** v3.1 had three small leaks. The default config fixes them;
`configs/dma_v31_repro.yaml` keeps them so v3.1's numbers can be checked:
- an arrival entered port and ship history at the instant its stop began, though a stop is only known after 20 min.
  Default: 20 min later (`features.history_delay_min: 20`; repro 0);
- a departure counted at the last position in port + 30 min, which can come before the ship has visibly left.
  Default: at the first position outside the port (`features.departure_event: leave`; repro `v_end_plus_30`);
- shuttle ships were picked from all data (entry 16).

**20. Which arrivals feed history features.** The flags `transit` and `shuttle` use information from after the arrival:
whether the ship later reached a berth, and its calls in later weeks. So by default every arrival with a target feeds port
and ship history, whatever its flags. Only the training and test sets drop flagged arrivals. The reproduction config uses v3.1's
rule: history comes only from the arrivals the model uses.

**21. Port and ship history is as of the moment, not training-only.** The spec says port stats and ship history use
training-period data only. The rolling features (arrivals in the last 24 h or 7 days, recent waits, this ship's earlier calls) use
every event known **before the moment** (tested in `test_no_leakage.py`). A live system knows these values, and a test-period
moment seeing last week's arrivals is not a leak. Statistics fixed per run are built from training data only: the sea-lane
graph and ship cruising speeds (entry 22). If "training-only" was meant literally for the rolling features too, this is the place
to change it (`features/queue.py`, `features/ship.py`). Say if you want it.

**22. Sea-lane graph per fold.** It is built from positions up to 72 h before the fold's test period, so no test arrival's
approach is in it. `predict` rebuilds it from the run's data with the same cutoff (stored in `calib.json`) instead of saving the
graph.

**23. Same-slot traffic.** `q_wait_now`, `q_berth_now` and `q_ahead` count other ships' first positions in the same 15-min
slot, as v3.1 did. That can be up to 15 min after the moment's own position. This was kept for reproduction. The leakage test
compares moments whose slot has ended before the cutoff. The look-ahead is at most one slot.

**24. Interval always contains the prediction.** The quantile method is centred on the residual model. When validation chose the
direct model or the mixture, the 80% range could lie entirely on one side of the prediction: in a synthetic run, a predicted
2.5 h came with a range starting at 8.0 h. Default: widen the range to include the prediction. The repro config keeps v3.1's ranges.
(`model.interval_contains_point`)

**25. Tiny scenario subsets.** If fewer than 20 training moments have a wait ahead (or none without one), the scenario model
trains on all training moments. v3.1 would have stopped with an error. This never triggers on the real DMA data, which has
tens of thousands of such moments.

**26. Stable arrival ids.** An arrival's id is a hash of (MMSI, visit start), not a row number, so the same arrival keeps its id
when more days are added. The leakage test relies on this.

**27. Pings partition and manifest.** One Parquet file per day under `data/<source>/pings/date=YYYY-MM-DD/`. The ingest
manifest is `data/<source>/ingest_manifest.csv`, outside the pings folder, so the folder reads as one dataset.

**28. Not carried over from the US notebooks:** the grid-and-ASOF moments, the extra rolling features (SOG over 6 h, stopped
share, turning, hours since moving), bases B0–B3 and the entry→wait median, congestion from labelled intervals,
`ship_past_ratio`, the long-voyage holdout, the ablations and the hit-rate metric. The LightGBM sailing model and the hurdle
wait model in `ais_fix_labels_and_model_colab.ipynb` are replaced by the DK models (as planned).

**29. Library versions.** Built and tested with Python 3.13, pandas 3.1, DuckDB 2.0 and XGBoost 3.4. DuckDB 2 no longer allows
`fetchone()` on a relation, so `util.scalar()` reads single values.

**30. NOAA 2025 format unconfirmed.** NOAA's index refused automated reads when this was written. The reader matches column
names through aliases (`ingest/noaa.py`) and is tested on a synthetic file with snake-case names. If a real 2025 file fails,
the error lists its columns: add them to `ALIASES`.

## Reproducing v3.1

`configs/dma_v31_repro.yaml` with the v3.1 data period. `evaluate` writes `report/reference_comparison.csv` against
`configs/reference/dma_v31.json` (built from the notebook's saved outputs).

**Status: not yet run on the real data.** The repo has only run on synthetic data here. The 91 days of DMA files are on your
Drive.

Target: band scores within ±3% of v3.1, per-band medians within ±0.1 h or ±5%. Expected sources of drift, none of which
should move a band score by more than a few percent:
- CPU and GPU XGBoost build slightly different trees (v3.1 ran on a GPU);
- pandas 3 / DuckDB 2 row order where the notebook relied on it (ties in `rank()`, `arg_max`, first row in a slot);
- the ingest is re-implemented: the same filters as the DMA EDA notebook, but separate code.

If the repro run misses the tolerance, the per-band comparison file shows where. Add the explanation here.
