"""Shared fixtures: one synthetic world, written as DMA raw files, and one pipeline run over it (session scope)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from vessel_eta import synthetic as S
from vessel_eta.config import Config, load_config

DAYS = 8


def write_config(root: Path, name: str = "synthetic", extra: str = "") -> Path:
    return S.write_config(root, name, DAYS, extra)


@dataclass
class World:
    rows: pd.DataFrame
    truth: pd.DataFrame


@pytest.fixture(scope="session")
def world() -> World:
    rows, truth = S.simulate(days=DAYS)
    return World(rows, truth)


@pytest.fixture(scope="session")
def raw_root(tmp_path_factory: pytest.TempPathFactory, world: World) -> Path:
    root = tmp_path_factory.mktemp("syn")
    S.write_dma(world.rows, root / "data" / "raw" / "dma")
    return root


@pytest.fixture(scope="session")
def cfg(raw_root: Path) -> Config:
    return load_config(write_config(raw_root))


@pytest.fixture(scope="session")
def ingested(cfg: Config) -> Config:
    from vessel_eta import ingest

    man = ingest.run(cfg)
    assert (man.status == "ok").all(), man
    return cfg


@pytest.fixture(scope="session")
def labelled(ingested: Config) -> Config:
    from vessel_eta import labels

    labels.run(ingested)
    return ingested


@pytest.fixture(scope="session")
def featured(labelled: Config) -> Config:
    from vessel_eta import features

    features.run(labelled)
    return labelled


@pytest.fixture(scope="session")
def trained(featured: Config) -> Path:
    from vessel_eta import train

    return train.run(featured)
