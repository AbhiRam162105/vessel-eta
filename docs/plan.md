# vessel-eta: build plan

Status: **approved and built.** Where the build differs from this plan, docs/decisions.md says so (entries 6, 13, 15, 28).

## 0. Sources read

| Short name | File | Role |
|---|---|---|
| **DK** | `ais_dma_residual_eta_v3_1_colab.ipynb` (21 cells) | Danish v3.1 model: source of truth for labels, moments, features, models, splits, evaluation |
| DK-ingest | `ais_dma_eda_colab.ipynb`, cells 1–4 | DMA download and convert (the v3.1 notebook reads its Parquet) |
| **US** | `ais_residual_eta_colab.ipynb` (29 cells) | US model: sea-lane graph, B0–B3 bases, congestion, residual vs direct |
| US-labels | `ais_fix_labels_and_model_colab.ipynb`, cells 2, 15, 19 | Port sets v2 edits and labels v2 (merge, small craft, short hops), which US trains on |
| US-ingest | `pipeline/{config,core,ingest,build_ports,label_calls}.py` | NOAA download, clean, port cell sets, loiter flag, visit labelling |

The US model can't run alone: it reads labels and port sets made by the two upstream NOAA steps. Those steps are in scope as the NOAA adapter and the NOAA side of `ports.py` and `labels.py`.

The US-labels notebook also has a LightGBM sailing model and a hurdle wait model (cells 21–28). US and DK both replace these, so they are **not carried over**.

## 1. Module map and data flow

Every stage reads and writes Parquet under `data/<source>/…` or `runs/<run_id>/…`, so any stage can be rerun on its own.

```
download  → data/raw/<source>/<file>.zip                       (+ download_log.csv)
ingest    → data/<source>/pings/date=YYYY-MM-DD/part.parquet   common schema, cleaned, + h3_6, h3_7
label     → data/<source>/labels/{visits,stops,arrivals}.parquet  (+ ports_resolved.parquet: final cell sets)
features  → data/<source>/features/moments.parquet             one row per moment, all features + targets
train     → runs/<run_id>/{config.yaml, env.json, folds/k/*.json models, sealanes/k/*.parquet, test_predictions.parquet}
evaluate  → runs/<run_id>/metrics/*.csv, summary.json
predict   → <out>.parquet
```

**Sea lanes per fold.** The sea-lane graph has to come from training-period data only. Its lookups depend on the fold, so `features` writes fold-independent columns. The sea-lane columns (`sea_km`, `snap_km`, `detour`, `slow_factor`, `B3`, `progress_3h`) are added inside `train` for each fold, from a graph built on pings before that fold's test start. `predict` uses the graph saved with the run. This is the main structural change from US, which built one graph from January and labelled February–March.

## 2. Notebook cell → module

### DK (v3.1)
| Cell | Content | Module |
|---|---|---|
| 1 | settings, PORTS, ALIASES | `configs/dma.yaml`, `ports/dma_ports.yaml` (aliases live with each port) |
| 2 | DuckDB setup | `vessel_eta.io` helper (connection, `hav_km` macro); Colab parts dropped |
| 4a | `norm`, `to_port`, circles → res-7 cells | `ports.py` |
| 4b | `s15` 15-min slots, rolling speeds, ETA/destination change times | `moments.py` (slots), `features/voyage.py`, `features/reported_eta.py` |
| 4c | visits, first stop ≥ 20 min, approach seen, Kiel dropped | `labels.py` |
| 4d | voyage legs, `win_start` | `labels.py` (leg start), `moments.py` (window) |
| 4e | shuttles (≥ 2 calls/day) | `labels.py` |
| 6 | moments, distance, bearing; traffic; queue `wq`; waiting; wait label; reported ETA; bases | `moments.py`, `features/waiting.py`, `features/queue.py`, `features/reported_eta.py`, `features/ship.py`, `baselines.py`; wait label → `labels.py` (target columns, never features) |
| 7 | `past()` history: port wait, arrivals, rep bias, ship history, departures/berthings, waiter wait, ship×port | `features/queue.py` (port), `features/ship.py` (ship); `past()` → `features/_history.py` |
| 9 | rolling-origin folds | `evaluate/splits.py` |
| 11 | `score`, `by_band`, `band_score`, `rel_score` | `evaluate/metrics.py` |
| 13 | fit, residual/direct/quantile, P(wait), if-wait/if-no-wait, spread tables, mixture, blend candidates, selection, interval | `models/eta.py`, `models/wait.py`, `models/scenarios.py`, `models/handover.py`, `models/select.py`, `models/intervals.py`; fold loop → `train.py` (called by the CLI) |
| 15–18 | result tables: all methods, same moments, no-ETA, per period, intervals, by port, waited, predicted band, P(wait) quality, scenarios, live ranges, waiters, at anchor, gate | `evaluate/report.py` |
| 20 | save | `train.py` (models, predictions), `evaluate/report.py` (CSV/JSON) |

### US
| Cell | Content | Module |
|---|---|---|
| 2 | settings | `configs/noaa.yaml` (`sealanes:` block, also used by DMA) |
| 5 | labels v2, port cells, offshore waiting cells | `ports.py` (zones), `labels.py` |
| 7–8 | lane stats, ship cruise speed, graph, Dijkstra fields, KD-tree snapping, `lookup` | `sealanes.py` |
| 9 | path plots | dropped (plotting) |
| 11 | ASOF moments, `apf` rolling features (sog 1/3/6 h, stopped share, turn, since moving) | `features/voyage.py` (adds the US-only features to DK's set) |
| 12 | sea-lane lookup, cruise speed, entry→wait, B0–B3, detour, slow factor, speed ratio, progress | `sealanes.py` (lookup), `baselines.py` (B1–B3), `features/voyage.py` |
| 13 | congestion grid, local time, ship history (past ratio) | `features/queue.py`, `features/ship.py` |
| 15 | detour check | `evaluate/report.py` → `sealane_check.csv` |
| 16 | `evaluate`, hit rate | `evaluate/metrics.py` (`hit_rate` added as an extra column) |
| 18–26 | M0/M1/M2 fits, long-voyage holdout, ablations, p10/p50/p90 | holdout and ablations → optional `evaluate` flags (`--ablations`, later); p10/p90 replaced by DK intervals |
| 27 | save | `train.py` |

### US-labels and pipeline
| Source | Content | Module |
|---|---|---|
| `ingest.py` `read_day`, `clean` | CSV read, MMSI text fix, cargo/tanker codes, sentinels (511, 102.2, 360, status 15), dims ≤ 0, duplicates, single-ping spikes > 60 kn | `ingest/noaa.py` (format), `ingest/clean.py` (rules shared by both sources) |
| DK-ingest `convert` | Class A + Cargo/Tanker, 9-digit MMSI, ts formats, nav-status text → code, carry-forward of draught/destination/ETA within the day, 60 s thinning | `ingest/dma.py` (format) + `ingest/clean.py` |
| `core.load_pings` | stopped, loiter (centred ±90 min window) | `labels.py` (loiter is label-only: it looks at the future) |
| `core.label_visits` | hysteresis, visits, `arrived_area`, `arrived_inner`, outcomes | `labels.py` (NOAA path) |
| `build_ports.build_sets` | inner = seed circle, outer = waiting cells within the search radius, dilated | `ports.py` `build_zones()`, run inside `label` on the config's `build_period` |
| US-labels cell 15 | v2 edits: extend Houston, split Galveston, trim Gulfport, merge Lower Mississippi and Puget Sound | `ports/noaa_ports.yaml` (declarative `edits:`), applied by `ports.py` |
| US-labels cell 19 | merge same-port visits < 12 h apart, small craft < 100 m, short hop < 3 h at sea | `labels.py` (config switches) |

## 3. Conflicts between the two models, and what I'll do

Rule: prefer DK v3.1. Each item becomes an entry in `docs/decisions.md`.

| # | Topic | DK v3.1 | US | Decision |
|---|---|---|---|---|
| 1 | Arrival label | first **stop** (SOG < 0.5) ≥ 20 min inside the port cells | first **wait** (stop or loiter) ≥ 20 min anywhere in inner + outer zone (`arrived_area`) | DK. `arrived` = DK first stop. `arrived_berth` = first stop classified *berth*: not anchored, and either moored by nav status or in the berth zone. The stop classifier comes from `ais_dma_arrival_check_colab.ipynb`; for NOAA the inner zone is the berth zone. Loiter kept as an option, `labels.use_loiter`, default false. |
| 2 | Port areas | circle → res-7 cells | inner circle + data-learned outer (waiting) cells + v2 edits | `ports.yaml` supports both: `circle` or `cells`, plus optional `berth_zone` / `anchorage` cell lists or `learn_anchorage: true`. DMA = DK circles (no learned zones, so v3.1 can be reproduced). NOAA = US seeds + v2 edits, with outer cells learned from `build_period`. |
| 3 | Visit merging | gap > 2 h or a different port starts a new visit | 2 h hysteresis, then same-port merge < 12 h | DK 2 h. `labels.same_port_merge_h` (default null; NOAA config 12 to stay near US). |
| 4 | Window start | `max(prev call v_end, arrival − 72 h)`, Kiel never cuts | same idea via `prev_call_end`, plus "short hop" < 3 h at sea dropped | DK window. Short-hop drop is a NOAA config option (`min_sea_h: 3`), off for DMA. |
| 5 | Transit anchorages | not handled | not handled | New, as your spec asks: a stop inside a port's cells is not that port's call if the latest destination maps to a *different* known port and the ship leaves without a berth stop. Off by default for the v3.1 reproduction run (`labels.drop_transit_stops`), on for the default config. Effect reported in the label summary. |
| 6 | Moments | the ship's first ping in each 15-min slot inside the window; y = arrival − ping time | every 15 min on a fixed grid, latest ping via ASOF, `age_h` | DK, needed to reproduce v3.1. `age_h` is kept as a feature (0 to 15 min under DK). Grid mode is a config option (`moments.mode: slot_ping | grid_asof`). |
| 7 | Speed thresholds | stop < 0.5 kn; naive needs ≥ 3 kn | same; cruise ≥ 5 kn, lane ≥ 3 kn | Same values; the US-only ones go in the `sealanes:` block. |
| 8 | Base / residual target | `base_rule` (naive < 3 h → crew ETA → naive → 10 kn), straight-line distance | B3 (sea-lane distance at lane speeds + port entry→wait median) | DK rule is the residual base. Sea-lane outputs become **features** (`sea_km`, `snap_km`, `detour`, `slow_factor`, `progress_3h`, `B1`–`B3`), off by default for DMA so v3.1 reproduces. `baselines.rule_distance: straight | sealane` lets the rule use sea-lane distance. Reported as an experiment, not the default. |
| 9 | XGBoost params | eta .03, depth 8, mcw 5, early stop 200, seed 7 | eta .05, mcw 50, early stop 100, seed 0 | DK. |
| 10 | Splits | rolling: 3 folds over the latest 45%, val = latest 15% of each pool | one cut date, val = latest 15% | DK. |
| 11 | Intervals | per predicted band: quantile-CQR vs spread, narrower on val wins, `MIN_CAL` 50 | raw p10/p90 | DK; `intervals.py` = DK `add_interval`. |
| 12 | Wait model | P(≥ 1 h waiting still ahead) at every moment; if-wait / if-no-wait; log-normal mixture | hurdle on the wait *after* arrival | DK. Spec asks "with calibration": optional isotonic on validation, `wait.calibrate`, default **off**, because it changes P(wait) and so the mixture, and v3.1 was already well calibrated (AUC 0.94). |
| 13 | Congestion | live AIS state: stopped within 30 km ring outside the port, stopped in port, queue rank, departures/berthings with a 30 min / 20 min delay | counts of labelled intervals on an hourly grid | DK. US `waiting_same_cat` added as `q_wait_same_cat` from the same live state (new feature, off for repro). |
| 14 | Time features | UTC hour and weekday | local solar hour and weekday, also at the base arrival time | `time.local_solar` option; DMA off (repro), NOAA on. |
| 15 | Ship history | `past()`: events strictly before the moment | expanding mean of past arrivals' realised ratio | DK `past()`; the US `ship_past_ratio` becomes a NOAA-only option. |
| 16 | Shuttles | ≥ 2 calls/day over **all** days, including test | none | DK, but this is a mild leak: test-period calls decide which ships are dropped. For repro I keep it as is; default config computes it on each fold's training pool. Logged in decisions. |
| 17 | Crew ETA | DMA gives a full timestamp; carried forward within each daily file | none | DK cleaning (valid if −1 h … 30 d ahead, destination maps to this port). The spec's "year rollover for MMDDHHMM" isn't in either notebook, because DMA already sends a full date. I'll add it in `reported_eta.py` for raw AIS sources and test it, but DMA won't use it. |
| 18 | Near-port handover | gate options, `NEAR_GATE = False` | none | `handover.py` = DK gate, chosen on validation, default off. Your handover test on v3.1 predictions found no gain. |

## 4. Things I need to check or ask before coding them

1. **Download URLs and formats (spec rule).** I'll read the DMA bucket listing and NOAA's AISDataHandler index pages (read-only), and NOAA's notes on the 2025 format change. The local notes say 2024 files returned 404 earlier. I won't download sample files without asking you first (name, source, size). Instead I'll code the NOAA 2025 column map from the published docs, and test it with a synthetic file in that layout.
2. **NOAA port sets.** The v2 port JSON lives on your Drive, not here; the local `port_cells_res7.json` is an early 3-day, 15-port build. So `ports/noaa_ports.yaml` will hold the seeds plus the v2 edits, and the outer zones are relearned from `build_period` (January 2023) at `label` time. This matches how the US notebooks made them.
3. **Reproducing v3.1.** I can only run the synthetic tests here; the 91 days of DMA data are on your Drive. You'll run `run-all` on the real data and `evaluate` prints the comparison against the v3.1 reference numbers (stored in `tests/fixtures/v31_reference.json`). The run can't match bit-for-bit, for two reasons:
   - XGBoost on CPU and on GPU builds slightly different trees.
   - The notebook used `rank()` ties and DuckDB row order that pandas/polars won't copy exactly.

   Tolerance I'll aim for: band scores within ±3% and per-band medians within ±0.1 h or ±5%. Anything outside that gets explained in `decisions.md`.
4. **Repo location and git.** `vessel-eta/` would sit in `/Users/abhiram/Desktop/P44/`. Your Desktop is one big git repo, so I'd `git init` inside `vessel-eta/` to make it its own repo. Runs record its commit. Nothing is pushed anywhere.
5. **Library.** pandas + pyarrow + DuckDB, as both notebooks use them (not polars). That keeps the port to the notebooks' code close and makes the reproduction more likely.

## 5. Test plan (written first)

`tests/conftest.py`: a synthetic AIS generator, written to a temp dir in both raw formats (DMA CSV and NOAA CSV). It makes:
- 3 ports on a small grid with land between two of them, so the sea-lane path must detour;
- about 8 ships, 6 days, 1-minute pings;
- known arrivals, including one ship with a planted **4 h anchorage wait** inside the circle before the berth (so `arrived` and `arrived_berth` differ);
- one ship whose crew ETA changes midway (checks "latest at or before");
- one shuttle; one transit anchorage with a destination elsewhere;
- junk rows: bad MMSI, 0/0 position, 102.3 kn, a duplicate, a spike.

| Test | Checks |
|---|---|
| `test_ingest.py` | both adapters give the common schema; every junk row removed; NOAA 2023 and 2025 layouts give identical output; day partitioning |
| `test_labels.py` | planted arrivals found to the minute; `arrived` vs `arrived_berth` differ by 4 h for the anchorage ship; shuttle dropped; transit stop not a call |
| `test_sealanes.py` | detour path longer than the straight line and shorter than 1.5× it; graph built only from pings before the cutoff (moving a late-only lane changes nothing) |
| `test_features.py` | hand-computed values for distance, naive, queue rank, wait label, crew ETA cleaning, rollover helper |
| `test_no_leakage.py` | recompute every feature for a sample of moments on data cut at the moment's ts; values must be identical. Also: graph, port stats and ship history change when future data is added only for moments after the cutoff; fold train/val/test arrival ids are disjoint; selection, handover and interval code never sees test rows (asserted by passing in a guarded frame) |
| `test_pipeline.py` | `run-all` on the synthetic DMA data in < 60 s on CPU, with small rounds via config; every expected output file exists; metrics JSON parses |

## 6. Build order after you approve

1. Scaffold the repo: pyproject, ruff, typer CLI skeleton, config dataclasses, logging, run metadata (config, git commit, versions).
2. Synthetic generator and the tests above, written to fail first.
3. Stages in pipeline order, running tests at each step: download → ingest → ports/labels → sealanes → moments/features → baselines → models → splits/train → evaluate/report → predict.
4. `run-all` on synthetic data; README with the CLI walkthrough, data sources and terms of use, known limits; `decisions.md`.
5. I give you the exact commands for the real DMA run, plus the v3.1 comparison it prints.

## 7. Decisions for you

- **A.** OK to make `drop_transit_stops` and the per-fold shuttle rule **on in the default config but off in a `dma_v31_repro.yaml`** used to check reproduction? (I'd add that third config.)
- **B.** OK to put the repo at `P44/vessel-eta/` with its own `git init`?
- **C.** pandas + DuckDB rather than polars?
