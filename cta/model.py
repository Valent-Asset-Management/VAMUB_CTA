"""UBS-like CTA commodity model: snapshot of signals, vols, positions and flows.

    Position($mn)     = Signal / Vol(3m) x L_i x S_t
    Exp. Position     = Exp.Signal(MC, t+2w) / Exp.Vol(2m) x L_i x S_t
    %ADV              = Position / ADV
    Recent flows      = Pos%ADV(t) - Pos%ADV(t-2w)
    Expected flows    = ExpPos%ADV - Pos%ADV(t), split into signal / vol parts
"""

from __future__ import annotations

import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import conventions as cv
from . import db
from .signal import load_spec, signal_series, simulate_terminal_signal
from .universe import BY_NAME, NAMES, seed_name

ROOT = Path(__file__).resolve().parents[1]

PART1 = ["sig_t", "sig_t2w", "exp_sig", "vol_t", "vol_t2w", "exp_vol", "pos_t", "pos_t2w", "exp_pos"]
PART2 = ["pos_adv_t", "pos_adv_t2w", "exp_pos_adv", "recent_flow_adv", "exp_flow_adv",
         "exp_flow_sig", "exp_flow_vol", "adv_bn"]


def _read_params(stem: str, parse_dates=()) -> pd.DataFrame:
    """UBS-fitted table plus the derived rows of unpublished markets, if any."""
    frames = [db.read_table(stem, parse_dates=parse_dates),
              db.read_table(f"{stem}_derived", parse_dates=parse_dates, missing_ok=True)]
    return pd.concat([f for f in frames if f is not None], ignore_index=True)


@lru_cache(maxsize=1)
def liquidity() -> pd.Series:
    return _read_params("liquidity").set_index("name")["liquidity"]


@lru_cache(maxsize=1)
def scaling_table() -> pd.Series:
    s = db.read_table("portfolio_scaling", parse_dates=["report_date"])
    asof = cv.asof_dates().set_index("report_date")["asof_date"]
    s["asof_date"] = s["report_date"].map(asof)
    return s.set_index("asof_date")["scaling"].sort_index()


def portfolio_scaling(asof, exclude_after=None) -> float:
    """S_t: linear interpolation between calibration snapshots.

    `exclude_after` drops snapshots after a date .
    """
    s = scaling_table()
    s = s[s.index >= "2024-01-01"]  # the 2022 method report used an older book size
    if exclude_after is not None:
        s = s[s.index <= pd.Timestamp(exclude_after)]
    t = pd.Timestamp(asof)
    if t <= s.index[0]:
        return float(s.iloc[0])
    if t >= s.index[-1]:
        return float(s.iloc[-1])
    x = s.index.values.astype("M8[ns]").astype("int64")
    return float(np.interp(np.int64(t.to_datetime64().astype("M8[ns]")), x, s.values))


@lru_cache(maxsize=1)
def adv_table() -> pd.DataFrame:

    a = _read_params("adv", parse_dates=["effective_from"])
    asof = cv.asof_dates().set_index("report_date")["asof_date"]
    a["effective_from"] = a["effective_from"].map(asof).fillna(a["effective_from"])
    return a


def adv_bn(name: str, asof) -> float:
    a = adv_table()
    a = a[(a["name"] == name) & (a["effective_from"] <= pd.Timestamp(asof))]
    if a.empty:
        a = adv_table()[adv_table()["name"] == name]
        return float(a.sort_values("effective_from")["adv_bn"].iloc[0])
    return float(a.sort_values("effective_from")["adv_bn"].iloc[-1])


@lru_cache(maxsize=64)
def _signals(name: str) -> pd.DataFrame:
    return signal_series(cv.returns(name), load_spec())


@lru_cache(maxsize=64)
def _vols(name: str) -> pd.DataFrame:
    c = cv.conventions()
    r = cv.returns(name)
    return pd.DataFrame({"vol3m": cv.realized_vol(r, c["vol_window"]),
                         "vol2m": cv.realized_vol(r, c["exp_vol_window"])})


@lru_cache(maxsize=1)
def mc_params() -> dict:
    return json.loads((ROOT / "data" / "mc_params.json").read_text())


def expected_signal(name: str, pos: int, exp_vol: float, n_paths: int | None = None,
                    seed: int = 0) -> float:
    """Monte Carlo mean of the signal two weeks ahead.

    Paths are centered on the forward: log returns get drift -sigma^2/2 . The path vol is the
    2m realized vol times a multiplier calibrated to the published forecasts.
    """
    c, mp = cv.conventions(), mc_params()
    H = c["flow_horizon"]
    n_paths = n_paths or mp["n_paths"]
    sd = mp["vol_mult"] * exp_vol / np.sqrt(c["annualization"])
    rng = np.random.default_rng(seed + zlib.crc32(seed_name(name).encode()))
    eps = rng.standard_normal((n_paths // 2, H))
    eps = np.concatenate([eps, -eps])  # antithetic
    sims = -0.5 * sd * sd + sd * eps
    s = simulate_terminal_signal(cv.returns(name), pos, sims, load_spec())
    return float(np.mean(s))


def snapshot(asof, scaling: float | None = None, n_paths: int | None = None, seed: int = 0,
             names: list[str] | None = None) -> pd.DataFrame:
    """All published commodity metrics for one as-of date (n_paths=0 skips forward simus)."""
    c = cv.conventions()
    H = c["flow_horizon"]
    S = portfolio_scaling(asof) if scaling is None else scaling
    rows = []
    for name in names or NAMES:
        r = cv.returns(name)
        pos = cv.asof_position(r.index, asof)
        sig = _signals(name)["signal"].values
        v = _vols(name)
        vol_t, vol_t2w, exp_vol = v["vol3m"].iat[pos], v["vol3m"].iat[pos - H], v["vol2m"].iat[pos]
        exp_sig = expected_signal(name, pos, exp_vol, n_paths, seed) if n_paths != 0 else np.nan
        K = liquidity()[name] * S
        adv = adv_bn(name, asof) * 1000  # $mn
        row = {"name": name, "sector": BY_NAME[name].sector, "asof": r.index[pos].date(),
               "sig_t": sig[pos], "sig_t2w": sig[pos - H], "exp_sig": exp_sig,
               "vol_t": vol_t, "vol_t2w": vol_t2w, "exp_vol": exp_vol}
        row["pos_t"] = row["sig_t"] / vol_t * K
        row["pos_t2w"] = row["sig_t2w"] / vol_t2w * K
        row["exp_pos"] = exp_sig / exp_vol * K
        row["pos_adv_t"] = 100 * row["pos_t"] / adv
        row["pos_adv_t2w"] = 100 * row["pos_t2w"] / adv
        row["exp_pos_adv"] = 100 * row["exp_pos"] / adv
        row["recent_flow_adv"] = row["pos_adv_t"] - row["pos_adv_t2w"]
        row["exp_flow_adv"] = row["exp_pos_adv"] - row["pos_adv_t"]
        inv_avg = 0.5 * (1 / vol_t + 1 / exp_vol)
        sig_avg = 0.5 * (row["sig_t"] + exp_sig)
        row["exp_flow_sig"] = 100 * (exp_sig - row["sig_t"]) * inv_avg * K / adv
        row["exp_flow_vol"] = 100 * sig_avg * (1 / exp_vol - 1 / vol_t) * K / adv
        row["adv_bn"] = adv / 1000
        row["liquidity"] = liquidity()[name]
        rows.append(row)
    df = pd.DataFrame(rows).set_index("name")
    df.attrs["scaling"] = S
    return df.sort_values("sig_t")


def max_abs_position_10y(name: str, asof, scaling: float | None = None) -> float:
    """Max |Signal/Vol| over the last 10y, scaled at today's L_i x S_t ($mn)."""
    S = portfolio_scaling(asof) if scaling is None else scaling
    r = cv.returns(name)
    pos = cv.asof_position(r.index, asof)
    x = (_signals(name)["signal"] / _vols(name)["vol3m"]).iloc[: pos + 1]
    x = x[x.index > r.index[pos] - pd.DateOffset(years=10)]
    return float(x.abs().max() * liquidity()[name] * S)
