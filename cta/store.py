"""hstory of model output: data/metrics.db.

    runs(asof_date PK, run_time, scaling, n_paths)
    metrics(asof_date, name PK, sector, is_metal, session_date, <metrics...>)
"""

import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import model
from .config import METALS

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "metrics.db"
RESTATE_DAYS = 120  # calendar days of stored runs the daily run keeps in line with the model
METRICS = model.PART1 + model.PART2 + ["liquidity"]
KEYS = {"metrics": ["asof_date", "name"], "runs": ["asof_date"]}


def connect(path: Path = DB) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS runs (asof_date TEXT PRIMARY KEY, run_time TEXT, "
                "scaling REAL, n_paths INTEGER)")
    cols = ", ".join(f"{c} REAL" for c in METRICS)
    con.execute("CREATE TABLE IF NOT EXISTS metrics (asof_date TEXT, name TEXT, sector TEXT, "
                f"is_metal INTEGER, session_date TEXT, {cols}, PRIMARY KEY (asof_date, name))")
    return con


def save_snapshot(snap: pd.DataFrame, asof, n_paths: int | None = None) -> None:
    """Store a model.snapshot() result under its as-of date (will replace any earlier run)."""
    d = pd.Timestamp(asof).strftime("%Y-%m-%d")
    n_paths = n_paths or model.mc_params()["n_paths"]
    records = [[d, name, r["sector"], int(name in METALS), str(r["asof"]),
                *[None if pd.isna(r[c]) else float(r[c]) for c in METRICS]]
               for name, r in snap.iterrows()]
    run_rec = (d, datetime.now().isoformat(timespec="seconds"), float(snap.attrs["scaling"]), int(n_paths))
    marks = ", ".join("?" * (5 + len(METRICS)))
    con = connect()
    with con:
        con.execute("DELETE FROM metrics WHERE asof_date = ?", (d,))
        con.executemany(f"INSERT INTO metrics VALUES ({marks})", records)
        con.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?)", run_rec)
    con.close()


def load(start=None, end=None) -> pd.DataFrame:

    a = str(pd.Timestamp(start or "1900-01-01").date())
    b = str(pd.Timestamp(end or "2999-01-01").date())
    con = connect()
    df = pd.read_sql_query("SELECT * FROM metrics WHERE asof_date >= ? AND asof_date <= ? "
                           "ORDER BY asof_date, name", con, params=[a, b])
    con.close()
    return df


def load_runs(start=None) -> pd.DataFrame:
    """Stored runs (asof_date, run_time, scaling, n_paths) from `start` on."""
    a = str(pd.Timestamp(start or "1900-01-01").date())
    con = connect()
    df = pd.read_sql_query("SELECT * FROM runs WHERE asof_date >= ? ORDER BY asof_date", con, params=[a])
    con.close()
    return df


def dates_to_restate(asof, days: int = RESTATE_DAYS) -> list:
    """Stored as-of dates before `asof` that no longer match the model.

    The latest one always counts: when it ran, closes that settle after the run were not
    final yet. Earlier ones count when their stored S_t differs from the scaling table as
    it is now (a new report re-anchors S_t back to the report before it).
    """
    t = pd.Timestamp(asof)
    runs = load_runs(t - pd.Timedelta(days=days))
    runs = runs[pd.to_datetime(runs["asof_date"]) < t].sort_values("asof_date")
    if runs.empty:
        return []
    now = runs["asof_date"].map(model.portfolio_scaling).astype(float)
    moved = ~np.isclose(runs["scaling"].astype(float), now, rtol=1e-9, atol=0.0)
    moved[-1] = True
    return runs.loc[moved, "asof_date"].tolist()
