"""Load cached Bloomberg data and build roll-adjusted daily return series."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .universe import BY_NAME, ROLL_CYCLE

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


@lru_cache(maxsize=1)
def raw_prices() -> pd.DataFrame:
    df = pd.read_parquet(RAW / "prices.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df


@lru_cache(maxsize=1)
def expiries() -> pd.DataFrame:
    e = pd.read_csv(RAW / "expiries.csv", parse_dates=["LAST_TRADEABLE_DT", "FUT_NOTICE_FIRST"])
    # Bloomberg returns placeholder last-trade dates for some far-dated listings
    bad = e["LAST_TRADEABLE_DT"] < e["FUT_NOTICE_FIRST"] - pd.Timedelta(days=60)
    e.loc[bad, "LAST_TRADEABLE_DT"] = pd.NaT
    return e


@lru_cache(maxsize=1)
def static() -> pd.DataFrame:
    s = pd.read_csv(RAW / "static.csv")
    return s.set_index("name")


def market(name: str) -> pd.DataFrame:
    df = raw_prices()
    m = df[df["name"] == name].set_index("date").sort_index()
    return m.dropna(subset=["px1"])


CONTRACT_FILES = ["contracts.parquet", "contracts_full.parquet"] #always use parquet, not sure why csv was causing issues


# every raw file a rolled series is built from; the disk cache of rolled series is older than none of them
ROLL_INPUTS = CONTRACT_FILES + ["prices.parquet", "lme_generics.parquet", "expiries.csv", "holidays.csv"]


def contracts_mtime() -> float:
    return max((RAW / f).stat().st_mtime for f in ROLL_INPUTS if (RAW / f).exists())


@lru_cache(maxsize=1)
def contracts() -> pd.DataFrame:
    """Daily contract prices: roll-cycle """
    c = pd.concat([pd.read_parquet(RAW / f) for f in CONTRACT_FILES if (RAW / f).exists()],
                  ignore_index=True)
    c["date"] = pd.to_datetime(c["date"])
    return c.drop_duplicates(["contract", "date"], keep="last")


def unfinished_contracts(cached: pd.DataFrame, exp: pd.DataFrame) -> set:
    """Contracts in a cached price table that a refresh has to pull again.

    `exp` has one row per contract with its roll reference in `ref`. The model can hold a
    contract through its reference session (roll_days 0), so a contract is finished only
    when its prices run through the reference and a later pull has confirmed that last
    close. It is pulled again while its prices stop before the reference, and once more
    if the reference fell on or after the last session of the previous pull (a close
    taken on the day itself may predate the settlement).
    """
    if cached.empty:
        return set()
    last = pd.to_datetime(cached.groupby("contract")["date"].max())
    ref = exp.set_index("contract")["ref"].reindex(last.index)
    return set(last.index[(last < ref) | (ref >= last.max())])


def use_settlement(h: pd.DataFrame) -> pd.DataFrame:
    """Daily history of one contract with PX_LAST of its last row set to PX_SETTLE, if published.

    On past dates PX_LAST is the settlement. On the day of the pull it is the last trade
    until the session ends, which for contracts that keep trading after their settlement
    (ICE Brent, gasoil) is not the price the date ends up with. PX_SETTLE is dropped.
    """
    if "PX_SETTLE" not in h:
        return h
    h = h.copy()
    if len(h) and pd.notna(h.at[h.index.max(), "PX_SETTLE"]):
        h.at[h.index.max(), "PX_LAST"] = h.at[h.index.max(), "PX_SETTLE"]
    return h.drop(columns="PX_SETTLE")


@lru_cache(maxsize=1)
def _holiday_table() -> pd.DataFrame:
    f = RAW / "holidays.csv"
    if not f.exists():
        return pd.DataFrame({"name": pd.Series(dtype=str), "date": pd.Series(dtype="M8[ns]")})
    return pd.read_csv(f, parse_dates=["date"])


@lru_cache(maxsize=64)
def holidays(name: str) -> np.ndarray:
    """Exchange holidays of the market (Bloomberg settlement calendar); empty if not pulled."""
    h = _holiday_table()
    return np.sort(h.loc[h["name"] == name, "date"].values.astype("M8[D]"))


def sessions_ahead(name: str, last, dates) -> np.ndarray:
    """Sessions from the last session in the data to the first session on or after each
    later date: weekdays that are not exchange holidays. Without a holiday calendar this
    is a plain weekday count."""
    first = (pd.Timestamp(last) + pd.Timedelta(days=1)).date()
    return 1 + np.busday_count(first, np.asarray(dates, dtype="M8[D]"), holidays=holidays(name))


def _cycle_contracts(name: str, cycle: str | None = None) -> pd.DataFrame:
    cycle = cycle or ROLL_CYCLE[BY_NAME[name].root]
    e = expiries()
    e = e[e["name"] == name].copy()
    e["ref"] = e[["LAST_TRADEABLE_DT", "FUT_NOTICE_FIRST"]].min(axis=1)
    e["month"] = e["contract"].str.extract(r"([FGHJKMNQUVXZ])\d{1,2} Comdty$")[0]
    have = contracts()
    have = have[have["name"] == name]["contract"].unique()
    e = e[e["contract"].isin(have) & e["month"].isin(list(cycle))]
    return e.sort_values("ref").reset_index(drop=True)


@lru_cache(maxsize=1)
def lme_generics() -> pd.DataFrame:
    g = pd.read_parquet(RAW / "lme_generics.parquet")
    g["date"] = pd.to_datetime(g["date"])
    return g


def _third_wednesdays(start, end) -> pd.DatetimeIndex:
    months = pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS")
    return pd.DatetimeIndex([pd.date_range(m, m + pd.offsets.MonthEnd(0), freq="W-WED")[2]
                             for m in months])


@lru_cache(maxsize=64)
def _lme_switch_rows(name: str) -> np.ndarray:
    """Row of every switch day in the market's LME generics calendar.

    A switch day lies a fixed number of sessions from the third Wednesday; the offset is
    the one that best explains the jumps of the 1st generic and is fitted only on third
    Wednesdays that are in the data. Third Wednesdays after the last session (the rest of
    this month and next month) are placed by counting the sessions up to them
    (`sessions_ahead`), as `rolled` does for roll references, so their switch rows can be
    >= len(calendar): that switch is still ahead and only times the move into the 2nd
    generic.
    """
    m = market(name)
    g = lme_generics()
    g = g[g["name"] == name].set_index("date").sort_index()
    p1 = np.log(m["lme_fut_px"]).reindex(g.index)
    p2 = np.log(g["px2"])
    gain = ((p1 - p1.shift(1)).abs() - (p1 - p2.shift(1)).abs()).values
    idx = g.index
    tw = _third_wednesdays(idx[0], idx[-1] + pd.offsets.MonthBegin(1))
    ahead = np.asarray(tw > idx[-1])
    base = idx.searchsorted(tw)
    base[ahead] = len(idx) - 1 + sessions_ahead(name, idx[-1], tw[ahead].values)
    best = None
    for k in range(-3, 4):
        pos = base[~ahead] + k
        pos = pos[(pos >= 1) & (pos < len(idx))]
        score = np.nansum(gain[pos])
        if best is None or score > best[0]:
            best = (score, k)
    rows = base + best[1]
    return rows[rows >= 1]


@lru_cache(maxsize=64)
def lme_switch_days(name: str) -> pd.DatetimeIndex:
    """dates on which the LME 1st monthly generic moves to the next prompt."""
    g = lme_generics()
    idx = g[g["name"] == name].set_index("date").sort_index().index
    rows = _lme_switch_rows(name)
    return idx[rows[rows < len(idx)]]


def lme_rolled(name: str, roll_days: int = 0) -> pd.DataFrame:
    """Roll-adjusted LME position monthy, 1st -> 2nd generic)."""
    m = market(name)
    g = lme_generics()
    g = g[g["name"] == name].set_index("date").sort_index()
    idx = g.index
    lp1 = np.log(m["lme_fut_px"]).reindex(idx).ffill(limit=3)
    lp2 = np.log(g["px2"]).ffill(limit=3)
    lp3 = np.log(g["px3"]).ffill(limit=3)
    sw = _lme_switch_rows(name)  # includes the next switch still ahead of the data
    nxt = np.full(len(idx), 10**9)
    k = len(sw) - 1
    for i in range(len(idx) - 1, -1, -1):
        while k >= 0 and sw[k] > i:
            k -= 1
        if k + 1 < len(sw):
            nxt[i] = sw[k + 1] - i
    held2 = pd.Series(nxt <= roll_days, index=idx).shift(1, fill_value=False)
    is_sw = pd.Series(np.isin(np.arange(len(idx)), sw), index=idx)
    r1, r2 = lp1.diff(), lp2.diff()
    ret = np.where(held2 & is_sw, lp1 - lp2.shift(1), np.where(held2, r2, np.where(is_sw, lp1 - lp2.shift(1), r1)))
    held_next = (pd.Series(nxt, index=idx) <= roll_days)
    px = np.exp(np.where(held_next, lp2, lp1))
    next_px = np.exp(np.where(held_next, lp3, lp2))
    out = pd.DataFrame({"ret": ret, "px": px, "next_px": next_px, "t_gap": 1 / 12}, index=idx)
    return out.dropna(subset=["ret"])


@lru_cache(maxsize=256)
def rolled(name: str, roll_days: int = 5, cycle: str | None = None) -> pd.DataFrame:
    """joined position in roll-cycle contracts (`cycle` overrides ROLL_CYCLE).

    Columns: ret (daily log return of the held contract), px (cnct 
    px), next_px (next contract price), t_gap (years between the held
    and next contract's dates), contract (held at close).
    """
    inst = BY_NAME[name]
    if not inst.root:
        return lme_rolled(name, roll_days)

    cc = _cycle_contracts(name, cycle)
    c = contracts()
    px = c[c["name"] == name].pivot_table(index="date", columns="contract", values="PX_LAST")
    px = px.where(px > 0)
    cal = px.index
    ref_pos = cal.searchsorted(cc["ref"].values)  # index of first session >= ref
    beyond = ref_pos >= len(cal)  # reference dates after the data: count the sessions up to them
    ref_pos[beyond] = len(cal) - 1 + sessions_ahead(name, cal[-1], cc["ref"].values[beyond])
    roll_pos = ref_pos - roll_days  # switch at the close of this session

    held = np.full(len(cal), -1)
    j = 0
    for i in range(len(cal)):
        while j < len(cc) and roll_pos[j] < i:
            j += 1
        held[i] = j  # contract held over the interval (i-1, i]
    lpx = np.log(px.ffill(limit=3))
    cols = {k: n for n, k in enumerate(lpx.columns)}
    L = lpx.values
    ret = np.full(len(cal), np.nan)
    hp = np.full(len(cal), np.nan)
    npx = np.full(len(cal), np.nan)
    gap = np.full(len(cal), np.nan)
    held_name = np.full(len(cal), None, dtype=object)
    for i in range(1, len(cal)):
        k = held[i]
        if k >= len(cc):
            continue
        col = cols.get(cc.at[k, "contract"])
        if col is None:
            continue
        ret[i] = L[i, col] - L[i - 1, col]
        # price of what is held at the close of i (after any roll at i)
        k2 = held[i + 1] if i + 1 < len(cal) else k
        if k2 < len(cc) and cc.at[k2, "contract"] in cols:
            hp[i] = np.exp(L[i, cols[cc.at[k2, "contract"]]])
            held_name[i] = cc.at[k2, "contract"]
            if k2 + 1 < len(cc) and cc.at[k2 + 1, "contract"] in cols:
                npx[i] = np.exp(L[i, cols[cc.at[k2 + 1, "contract"]]])
                gap[i] = (cc.at[k2 + 1, "ref"] - cc.at[k2, "ref"]).days / 365.25
    out = pd.DataFrame({"ret": ret, "px": hp, "next_px": npx, "t_gap": gap,
                        "contract": held_name}, index=cal)
    return out.dropna(subset=["ret"])


def carry(name: str, roll_days: int = 5) -> pd.Series:
    """Annualised log roll yield implied by held vs next contract (+ = backwardation)."""
    r = rolled(name, roll_days)
    if "next_px" not in r:
        return pd.Series(0.0, index=r.index)
    return (np.log(r["px"] / r["next_px"]) / r["t_gap"]).ffill().fillna(0.0)


@lru_cache(maxsize=1)
def fx() -> pd.DataFrame:
    """USD per unit of each non-USD quote currency. For now just EUR, GBP, MYR"""
    f = pd.read_parquet(RAW / "fx.parquet")
    return f.set_index(pd.to_datetime(f["date"])).drop(columns="date").sort_index()


def notional_per_contract(name: str) -> pd.Series:
    """Contract notional in USD."""
    m = market(name)
    vp = float(static().loc[name, "FUT_VAL_PT"])
    px = m["lme_fut_px"] if "lme_fut_px" in m and m["lme_fut_px"].notna().any() else m["px1"]
    ccy = static().loc[name, "CRNCY"]
    rate = 1.0 if ccy == "USD" else fx()[ccy].reindex(m.index).ffill()
    return px * vp * rate


def adv_usd(name: str, window: int = 252, field: str = "vol1") -> pd.Series:
    """Rolling average daily traded notional (USD).

    The defaults (front generic, 1y) reproduce the UBS-implied ADV of the
    markets with a median ratio of 1.00 (scripts/derive_params.py).
    """
    m = market(name)
    notional = (m[field] * notional_per_contract(name)).where(m[field] > 0)
    return notional.rolling(window, min_periods=window // 2).mean()
