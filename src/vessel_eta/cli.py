"""Command line: `vessel-eta <stage> …`. Each stage reads and writes Parquet under data/<source>/ or runs/."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer

from .config import load_config
from .util import setup_logging

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Vessel port-arrival ETA model: download → ingest → label → features → train."
)
LOG = logging.getLogger("vessel_eta")
NOAA_URL = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{y}/AIS_{y}_{m}_{d}.zip"
ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False, help="Run config YAML")]


@app.callback()
def main(log_level: Annotated[str, typer.Option(help="DEBUG, INFO, WARNING")] = "INFO") -> None:
    setup_logging(log_level.upper())


@app.command()
def download(
    source: Annotated[str, typer.Option(help="dma or noaa")],
    start: Annotated[str, typer.Option(help="first day, YYYY-MM-DD")],
    end: Annotated[str, typer.Option(help="last day, YYYY-MM-DD")],
    out: Annotated[Path, typer.Option(help="folder for the raw files")] = Path("data/raw"),
    config: Annotated[Path | None, typer.Option("--config", "-c", help="take base URLs from this config")] = None,
    yes: Annotated[bool, typer.Option("--yes", help="go ahead with a large download")] = False,
) -> None:
    """Fetch raw daily AIS files (skips files already there, retries, logs missing days)."""
    from . import download as dl
    from .config import SourceCfg

    if config:
        src = load_config(config).source
        if src.name != source:
            raise typer.BadParameter(f"--source {source} but {config} is for {src.name}")
    else:
        src = SourceCfg(name=source, url_template=NOAA_URL if source == "noaa" else "")  # type: ignore[arg-type]
    folder = out / source if out.name != source else out
    try:
        res = dl.run(src, start, end, folder, yes=yes)
    except dl.NeedsConfirmation as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from e
    LOG.info("%s", res)


@app.command()
def ingest(
    config: ConfigOpt,
    workers: Annotated[int, typer.Option(help="days in parallel")] = 1,
    force: Annotated[bool, typer.Option(help="redo days already ingested")] = False,
) -> None:
    """Raw files → cleaned common-schema Parquet, one partition per day."""
    from . import ingest as ing

    man = ing.run(load_config(config), workers=workers, force=force)
    if len(man) and (man.status != "ok").any():
        raise typer.Exit(1)


@app.command()
def label(config: ConfigOpt) -> None:
    """Port visits, stops, arrivals and voyage legs."""
    from . import labels

    labels.run(load_config(config))


@app.command()
def features(config: ConfigOpt) -> None:
    """Prediction moments and their features."""
    from . import features as ft

    ft.run(load_config(config))


@app.command()
def train(config: ConfigOpt) -> None:
    """Rolling-origin training, test predictions and the report (runs/<run_name>_<time>/)."""
    from . import train as tr

    typer.echo(tr.run(load_config(config)))


@app.command()
def evaluate(run: Annotated[Path, typer.Option("--run", exists=True, file_okay=False, help="run folder")]) -> None:
    """Rebuild a run's report from its saved test predictions."""
    from . import evaluate as ev

    ev.run(run)


@app.command()
def predict(
    run: Annotated[Path, typer.Option("--run", exists=True, file_okay=False, help="run folder")],
    input: Annotated[Path, typer.Option("--input", exists=True, dir_okay=False, help="CSV / Parquet with mmsi, port, ts")],  # noqa: A002
    out: Annotated[Path | None, typer.Option(help="output CSV")] = None,
) -> None:
    """ETAs for ships at given times with a trained run."""
    from . import predict as pr

    typer.echo(pr.run(run, input, out))


@app.command()
def synthetic(
    out: Annotated[Path, typer.Option(help="folder for the synthetic world")] = Path("data_synthetic"),
    days: Annotated[int, typer.Option(help="days to simulate")] = 8,
    seed: int = 0,
) -> None:
    """Write a small synthetic world (raw DMA-format files, ports, config) to try the pipeline without downloading."""
    from . import synthetic as syn

    cfg = syn.make(out.resolve(), days, seed)
    typer.echo(f"wrote {out}; now run: vessel-eta run-all --config {cfg}")


@app.command("run-all")
def run_all(config: ConfigOpt, workers: Annotated[int, typer.Option(help="ingest days in parallel")] = 1) -> None:
    """ingest → label → features → train (raw files must already be downloaded)."""
    from . import features as ft
    from . import ingest as ing
    from . import labels
    from . import train as tr

    cfg = load_config(config)
    man = ing.run(cfg, workers=workers)
    if len(man) and (man.status != "ok").any():
        LOG.warning("%d day(s) failed to ingest; continuing with the rest", int((man.status != "ok").sum()))
    labels.run(cfg)
    ft.run(cfg)
    typer.echo(tr.run(cfg))


if __name__ == "__main__":
    app()
