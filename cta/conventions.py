"""Calibrated conventions shared by the model (written by scripts/pin_conventions.py). This is important, for real"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, db

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def conventions() -> dict:
    return json.loads((ROOT / "data" / "conventions.json").read_text())


@lru_cache(maxsize=1)
def asof_dates() -> pd.DataFrame:
    return db.read_table("asof_dates", parse_dates=["report_date", "asof_date"])


def roll_days(name: str) -> int:
    return conventions()["roll_days"][name]


def roll_cycle(name: str) -> str | None:
    """Contract months traded, if overridden from universe.ROLL_CYCLE."""
    return conventions().get("roll_cycle", {}).get(name)


CACHE = ROOT / "data" / "cache"


def rolled_cached(name: str, rd: int, cycle: str | None = None) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"rolled_{name}_{rd}{'_' + cycle if cycle else ''}.parquet"
    if f.exists() and f.stat().st_mtime > data.contracts_mtime():
        return pd.read_parquet(f)
    df = data.rolled(name, rd, cycle)
    df.to_parquet(f)
    return df


@lru_cache(maxsize=64)
def rolled(name: str) -> pd.DataFrame:
    """Rolled series at the calibrated roll offset and cycle (cached)."""
    return rolled_cached(name, roll_days(name), roll_cycle(name))


def returns(name: str) -> pd.Series:
    return rolled(name)["ret"]


def realized_vol(r: pd.Series, window: int) -> pd.Series:
    return r.rolling(window).std() * np.sqrt(conventions()["annualization"])


def asof_position(index: pd.DatetimeIndex, asof) -> int:
    """Position of the last session on or before `asof`."""
    return int(index.searchsorted(pd.Timestamp(asof), side="right") - 1)
