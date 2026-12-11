"""Model tables: data/<name>.csv in this folder.

    read_table("adv")            data/adv.csv
    write_table(df, "adv")       replaces data/adv.csv

The model reads liquidity, adv, their _derived tables, portfolio_scaling and asof_dates.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATE_COLS = {"report_date", "asof_date", "effective_from", "session_date"}

# table -> key columns
TABLES = {
    "asof_dates": ["report_date"],
    "adv": ["name", "effective_from"],
    "adv_derived": ["name", "effective_from"],
    "liquidity": ["name"],
    "liquidity_derived": ["name"],
    "portfolio_scaling": ["report_date"],
}


def read_table(name: str, parse_dates=(), missing_ok: bool = False) -> pd.DataFrame | None:
    """data/<name>.csv (None if `missing_ok` and the file does not exist)."""
    f = DATA / f"{name}.csv"
    if not f.exists():
        if missing_ok:
            return None
        raise FileNotFoundError(f"{f} missing")
    return pd.read_csv(f, parse_dates=list(parse_dates) or False)


def write_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    """Write data/<name>.csv."""
    if index:
        df = df.reset_index()
    f = DATA / f"{name}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    print(f"saved {name}: {f.name} ({len(df)} rows)")
