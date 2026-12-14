# vessel-eta

Predicts **hours until a cargo ship or tanker arrives at a port** from AIS position reports. Every prediction comes with an 80%
range, the chance the ship will wait at anchor first, and an ETA for each case: it waits, or it doesn't.

It is the Danish v3.1 model (`ais_dma_residual_eta_v3_1_colab.ipynb`) rebuilt as a package. The US model's sea-lane graph is an
option, and the code works for two data sources: the Danish Maritime Authority (DMA, with the crew's reported ETA) and NOAA Marine
Cadastre (US, without it). `docs/plan.md` maps every notebook cell to a module. `docs/decisions.md` lists every choice where the
notebooks disagreed, and the leak fixes.

## How it works

![Pipeline: download, ingest, label, features, train; then evaluate or predict](docs/img/pipeline.svg)

**Labels.** An arrival is the first stop of at least 20 minutes inside a port. A ship stopped outside the port is waiting, not
arrived. A leg starts when the ship leaves its previous port.

![Port cells, the waiting area outside them, and the arrival stop](docs/img/port_areas.svg)

**Prediction moments.** One every 15 minutes while the ship is on its way, at most 72 h before arrival. The target is the hours
from the moment to the arrival. Each moment has 55 inputs: position and speed, waiting and queue, the crew's ETA and destination,
the ship's size and history, port traffic, time of day. Every input uses only what was known at that moment.

![Timeline of one voyage leg: window, moments, waiting and arrival](docs/img/voyage.svg)

**Rule.** A simple ETA used as the starting point: distance ÷ speed when that says under 3 h, else the crew's ETA when it is
valid for this port, else distance ÷ speed, else distance at 10 knots.

**Models (XGBoost).** A correction to the rule, a direct model, P(wait), "if it waits" and "if it doesn't" models, and their
mixture. Which one is used is chosen on validation data. The 80% range is calibrated on validation, per band of predicted hours.

![Model structure: rule, residual and direct models, wait models, choice on validation, prediction with range](docs/img/model.svg)

**Testing.** Three consecutive test periods. Each is predicted by models trained only on arrivals before it.

![Three rolling test periods with train, validation and test arrivals](docs/img/folds.svg)

## Install

Python 3.11 or later.

```bash
git clone <this repo> vessel-eta && cd vessel-eta
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest              # 43 tests on synthetic data, about 15 s
```

XGBoost uses a GPU when `nvidia-smi` finds one (`model.device: auto`); set `VESSEL_ETA_GPU=0` to force the CPU.

## Try it without downloading anything

```bash
vessel-eta synthetic --out data_synthetic                  # 8 days, 15 ships, 3 ports, written as DMA daily files
vessel-eta run-all --config data_synthetic/synthetic.yaml  # ingest → label → features → train + report, about 5 s
```

## Real data, step by step

Each stage reads the previous stage's Parquet files and writes its own, so any stage can be rerun alone.

```bash
# 1. download: skips files already there, retries, logs days with no file and carries on;
#    over confirm_above_gb (5 GB) it prints the size and stops unless you add --yes
vessel-eta download --source dma --start 2026-09-01 --end 2026-11-30 --out data/raw --config configs/dma.yaml --yes

# 2. ingest: raw zips → data/dma/pings/date=YYYY-MM-DD/part.parquet (cleaned, common schema)
vessel-eta ingest --config configs/dma.yaml --workers 4

# 3. label: visits, stops, arrivals, voyage legs → data/dma/labels/
vessel-eta label --config configs/dma.yaml

# 4. features: one row per arrival per 15 min → data/dma/features/moments.parquet
vessel-eta features --config configs/dma.yaml

# 5. train: three rolling test periods, models, test predictions and the report → runs/dma_<time>/
vessel-eta train --config configs/dma.yaml

# rebuild the report of a run without retraining
vessel-eta evaluate --run runs/dma_<time>

# predict: a CSV with mmsi, port, ts (UTC) → runs/dma_<time>/predictions_<name>.csv
vessel-eta predict --run runs/dma_<time> --input queries.csv

# or steps 2–5 in one go
vessel-eta run-all --config configs/dma.yaml --workers 4
```

Configs:

| File | Use |
|---|---|
| `configs/dma.yaml` | DMA, September–November 2026, v3.1 model with the leak fixes (default choice) |
| `configs/dma_v31_repro.yaml` | Same downloaded files, v3.1 exactly as the notebook ran, to check the reproduction (own folder `data/v31_repro/`, as it cleans differently) |
| `configs/noaa.yaml` | NOAA, January–March 2023: no crew ETA, sea-lane graph on, anchorage zones learned from January |

Every setting not in a config takes its default from `src/vessel_eta/config.py`. A misspelt key is an error.

Each run folder holds:
* `config.yaml`: the full settings used;
* `env.json`: the git commit, whether there were uncommitted changes, and package versions;
* `run.json`: per-period details and the summary;
* `fold_<k>/`: models and calibration;
* `test_predictions.parquet`;
* `report/`: CSV tables plus `summary.json`.

Seeds are fixed. Two runs on the same data and machine give identical results.

### Disk and time

* DMA daily files are about 0.55–0.65 GB each, so 91 days come to about 55 GB of zips. The ingested Parquet is much smaller,
  since only cargo ships and tankers are kept.
* NOAA daily files are smaller; the downloader prints its estimate before starting.
* v3.1 trained each test period in about 1 minute on a Colab T4 GPU; expect several times that on a CPU.

## Data sources and terms of use

| Source | What | Where (base URL in the config) | Terms |
|---|---|---|---|
| Danish Maritime Authority | AIS from Danish waters; daily CSV in a zip; includes the crew's destination and ETA | `http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com` (current year at the top level, earlier years under `YYYY/`; before March 2024 only monthly files, which this tool does not handle) | DMA offers the data as a free download. Read DMA's AIS data terms before using or sharing it; this repo has not checked the licence wording. |
| NOAA Marine Cadastre (BOEM/NOAA) | AIS from US waters; daily CSV in a zip; no destination or ETA | `https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{y}/AIS_{y}_{m}_{d}.zip` (checked for 2023; the 2025 layout was not checked) | US government data. Check the Marine Cadastre data page for current terms and citation wording. |

Data never goes into the repo: `data/` and `runs/` are in `.gitignore`.

## Results

**Not yet run on the real data with this repo.** The table below is the v3.1 notebook's result on the same DMA period
(`configs/reference/dma_v31.json`, 2,607 test arrivals over three periods). `configs/dma_v31_repro.yaml` should reproduce it;
`evaluate` writes the comparison to `report/reference_comparison.csv`.

![v3.1 median error by hours to arrival for the model, the crew ETA and the rule](docs/img/results_v31.svg)

The same numbers: median |error| in hours by true hours to arrival (v3.1). Each row is scored on the moments where that method exists, so the
crew-ETA row covers fewer moments than the others; `report/same_moments_vs_reported.csv` compares them on the same moments:

| Hours to arrival | 0–3 | 3–6 | 6–12 | 12–24 | 24–36 | 36–48 | 48–72 |
|---|---|---|---|---|---|---|---|
| Rule | 0.56 | 1.35 | 1.85 | 4.48 | 19.83 | 34.56 | 50.60 |
| Crew ETA (where valid) | 0.80 | 0.95 | 1.14 | 1.65 | 4.21 | 21.32 | 42.60 |
| Model | 0.28 | 0.59 | 1.18 | 2.58 | 6.20 | 12.38 | 20.59 |

Summary (v3.1):
* Mean over bands of the median error: model 6.26 h vs rule 16.18 h.
* On moments that have a valid crew ETA: model 9.24 h vs crew 10.38 h on the same measure. MAE on those moments: 4.37 h vs
  5.54 h.
* P(wait) AUC is 0.94.
* The 80% range covers 79% of arrivals, with a median width of 21.3 h.

On the synthetic world (a pipeline check only, not a result):
* Mean over bands of the median error: model 1.70 h vs rule 3.17 h.
* On moments with a crew ETA: model 1.70 h vs crew 3.07 h.

## Known limits

* **Ships waiting at anchor are the weak spot.** The label is the first stop *in* the port. A ship that anchors inside the
  port's circle counts as arrived when it drops anchor. `labels.target: arrived_berth` uses the first berth stop instead, but
  without berth or port-call records neither can be checked against the truth. Run `ais_dma_arrival_check_colab.ipynb` on the
  real data to see how often the two differ.
* **Arrival counts vs official statistics.** Compared with Statistics Denmark's 2025 port-call counts, several small ports
  have 1.6–2.1× too many arrivals in v3.1's labels: Skagen, Hirtshals, Nyborg, Frederikshavn. That points to anchorage stops
  inside their circles.
* **Not run on real data yet.** v3.1 is not yet confirmed to reproduce within tolerance. The NOAA path has run only on
  synthetic files, and the 2025 NOAA column names are guessed from aliases.
* **Small leaks kept on purpose.** Queue counts use other ships' positions up to 15 minutes after the moment, as v3.1 did
  (decisions.md, entry 23).
* **Missing parts.**
  * The monthly DMA files before March 2024 are not handled.
  * `predict` needs the data folder brought up to date (download, ingest, label, features) before it can answer queries about
    recent times.
  * There is no streaming input.
