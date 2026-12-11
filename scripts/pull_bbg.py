"""Pull and cache daily Bloomberg data for the commodity universe.

Per futures market: generic 1st/2nd PX_LAST, 1st generic volume/OI, aggregate
volume/OI, and last-tradeable/first-notice dates for the contract chain.
Per LME metal: 3M forward PX_LAST and LME 1st generic volume/OI.

Per LME metal: 2nd/3rd monthly generics; per roll-cycle contract: PX_LAST.
FX: daily USD rates for the non-USD quote currencies (ADV conversion).

Output: data/raw/prices.parquet (long format), lme_generics.parquet,
contracts.parquet, expiries.csv, static.csv, holidays.csv, fx.parquet. Re-running only
fetches what is missing; --refresh extends histories to --end; --force re-pulls
everything; --names pulls only the listed markets and merges them into the cache.

Reference data (expiries.csv, static.csv, holidays.csv) is also brought up to date by
--refresh once a file is REFERENCE_DAYS old: new listings and the dates of contracts
still ahead, contract values, and the exchange holiday calendars. A refresh ends with
a check that every contract the model holds has a price for the market's last session.
"""

import argparse
import re
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cta import conventions as cv  # noqa: E402
from cta.bbg import bdh, bdh_many, bdp  # noqa: E402
from cta import data  # noqa: E402
from cta.data import unfinished_contracts, use_settlement  # noqa: E402
from cta.universe import BY_NAME, FULL_CYCLE, ROLL_CYCLE, UNIVERSE  # noqa: E402

RAW = ROOT / "data" / "raw"
START = "2005-01-01"
PX_FIELDS = ["PX_LAST"]
VOL_FIELDS = ["PX_LAST", "PX_VOLUME", "OPEN_INT", "FUT_AGGTE_VOL", "FUT_AGGTE_OPEN_INT"]
FX_TICKERS = {"GBP": "GBPUSD Curncy"}  # USD per unit of the quote currency
DATE_FIELDS = ["LAST_TRADEABLE_DT", "FUT_NOTICE_FIRST"]
REFERENCE_DAYS = 7       # a refresh updates reference files older than this
REFERENCE_MAX_DAYS = 35  # older than this and still not refreshable: the run stops
EXPIRY_HORIZON = 400     # days ahead for which listed contracts get their dates read again


def generic(root: str, n: int) -> str:
    return f"{root}{n} Comdty"


def pull_history(end: str, insts) -> pd.DataFrame:
    frames = []
    for inst in insts:
        if inst.root:
            g1, g2 = generic(inst.root, 1), generic(inst.root, 2)
            a = bdh([g1], VOL_FIELDS, START, end)
            b = bdh([g2], PX_FIELDS, START, end)
            df = pd.DataFrame({
                "px1": a[(g1, "PX_LAST")],
                "vol1": a.get((g1, "PX_VOLUME")),
                "oi1": a.get((g1, "OPEN_INT")),
                "agg_vol": a.get((g1, "FUT_AGGTE_VOL")),
                "agg_oi": a.get((g1, "FUT_AGGTE_OPEN_INT")),
            })
            df["px2"] = b[(g2, "PX_LAST")]
        else:
            fwd, g1 = inst.lme_ticker, inst.lme_vol_ticker
            a = bdh([fwd], ["PX_LAST"], START, end)
            b = bdh([g1], VOL_FIELDS, START, end)
            df = pd.DataFrame({"px1": a[(fwd, "PX_LAST")]})
            df = df.join(pd.DataFrame({
                "lme_fut_px": b[(g1, "PX_LAST")],
                "vol1": b.get((g1, "PX_VOLUME")),
                "oi1": b.get((g1, "OPEN_INT")),
                "agg_vol": b.get((g1, "FUT_AGGTE_VOL")),
                "agg_oi": b.get((g1, "FUT_AGGTE_OPEN_INT")),
            }), how="left")
        df["name"] = inst.name
        frames.append(df.rename_axis("date").reset_index())
        print(f"{inst.name:18s} {len(df):5d} rows  {df.index.min().date()} .. {df.index.max().date()}")
    return pd.concat(frames, ignore_index=True)


def pull_lme_generics(end: str, insts) -> pd.DataFrame:
    """LME 2nd/3rd monthly generics, used to roll-adjust the 1st generic."""
    frames = []
    for inst in insts:
        if inst.root:
            continue
        root = inst.lme_vol_ticker.split("1 ")[0]
        t2, t3 = f"{root}2 Comdty", f"{root}3 Comdty"
        h = bdh([t2, t3], ["PX_LAST"], START, end)
        df = pd.DataFrame({"px2": h[(t2, "PX_LAST")], "px3": h[(t3, "PX_LAST")]})
        df["name"] = inst.name
        frames.append(df.rename_axis("date").reset_index())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def pull_fx(end: str) -> pd.DataFrame:
    h = bdh(list(FX_TICKERS.values()), ["PX_LAST"], START, end)
    df = pd.DataFrame({ccy: h[(tk, "PX_LAST")] for ccy, tk in FX_TICKERS.items()})
    return df.rename_axis("date").reset_index()


def _keep_contract(ticker: str) -> bool:
    m = re.match(r"^.+?[FGHJKMNQUVXZ](\d{1,2}) Comdty$", ticker)
    if not m:
        return False
    y = m.group(1)
    return len(y) == 1 or 4 <= int(y) <= 40


def pull_expiries(insts) -> pd.DataFrame:
    rows = []
    for inst in insts:
        if not inst.root:
            continue
        g1 = generic(inst.root, 1)
        chain = bdp([g1], ["FUT_CHAIN"], {"INCLUDE_EXPIRED_CONTRACTS": "Y"}).iloc[0, 0] or []
        tickers = [c["Security Description"] for c in chain]
        tickers = [t for t in tickers if _keep_contract(t)]
        info = bdp(tickers, ["LAST_TRADEABLE_DT", "FUT_NOTICE_FIRST"])
        info["name"] = inst.name
        info.index.name = "contract"
        rows.append(info.reset_index())
        print(f"{inst.name:18s} {len(tickers)} contracts")
    out = pd.concat(rows, ignore_index=True)
    for c in ["LAST_TRADEABLE_DT", "FUT_NOTICE_FIRST"]:
        out[c] = pd.to_datetime(out[c])
    return out


def roll_reference(exp: pd.DataFrame) -> pd.Series:
    """Date a contract must be exited: first notice for physicals, else last trade."""
    return exp[["LAST_TRADEABLE_DT", "FUT_NOTICE_FIRST"]].min(axis=1)


def refresh_expiries(insts, end: str) -> pd.DataFrame:
    """expiries.csv with the listed contracts brought up to date.

    New listings are added, and contracts whose roll reference is still ahead (within
    EXPIRY_HORIZON days) have their dates read again; a date is only replaced by another
    date, never by a blank. Contracts past their reference keep their row unchanged.
    """
    old = pd.read_csv(RAW / "expiries.csv", parse_dates=DATE_FIELDS)
    out = old.set_index("contract")
    ref = roll_reference(out)
    end_ts = pd.Timestamp(end)
    near = ref.isna() | ((ref >= end_ts) & (ref <= end_ts + pd.Timedelta(days=EXPIRY_HORIZON)))
    added, changed = [], []
    as_date = lambda x: pd.NaT if x is None or pd.isna(x) else pd.Timestamp(x)  # noqa: E731
    for inst in insts:
        if not inst.root:
            continue
        chain = bdp([generic(inst.root, 1)], ["FUT_CHAIN"], {"INCLUDE_EXPIRED_CONTRACTS": "N"}).iloc[0, 0] or []
        listed = [t for t in (c["Security Description"] for c in chain) if _keep_contract(t)]
        mine = out["name"] == inst.name
        ask = sorted(set(out.index[mine & near]) | (set(listed) - set(out.index)))
        if not ask:
            continue
        info = bdp(ask, DATE_FIELDS)
        for tk in ask:
            new = {f: as_date(info.at[tk, f]) for f in DATE_FIELDS}
            if tk not in out.index:
                if not all(pd.isna(v) for v in new.values()):
                    added.append({"contract": tk, **new, "name": inst.name})
                continue
            for f, v in new.items():
                if pd.notna(v) and v != out.at[tk, f]:
                    changed.append(f"{tk} {f} {out.at[tk, f]:%Y-%m-%d} -> {v:%Y-%m-%d}"
                                   if pd.notna(out.at[tk, f]) else f"{tk} {f} blank -> {v:%Y-%m-%d}")
                    out.at[tk, f] = v
    print(f"expiries: {len(added)} new listings, {len(changed)} dates changed")
    for line in changed:
        print(f"  {line}")
    out = out.reset_index()
    if added:
        out = pd.concat([out, pd.DataFrame(added)], ignore_index=True)
    return out[list(old.columns)]


def pull_holidays(insts, end: str) -> pd.DataFrame:
    """Exchange holidays per market: Bloomberg's non-settlement dates for the calendar of
    its 1st generic (CDR_SETTLE_CODE), from START to two years past `end`."""
    tick = {i.name: (generic(i.root, 1) if i.root else i.lme_vol_ticker) for i in insts}
    codes = bdp(list(tick.values()), ["CDR_SETTLE_CODE"])["CDR_SETTLE_CODE"]
    stop = pd.Timestamp(end).year + 2
    cal = {}
    for code in sorted(set(codes.dropna())):
        tk = codes[codes == code].index[0]
        dates = []
        for y in range(int(START[:4]), stop + 1, 8):
            got = bdp([tk], ["CALENDAR_NON_SETTLEMENT_DATES"],
                      {"SETTLEMENT_CALENDAR_CODE": code, "CALENDAR_START_DATE": f"{y}0101",
                       "CALENDAR_END_DATE": f"{min(y + 7, stop)}1231"}).iloc[0, 0]
            dates += [pd.Timestamp(list(r.values())[0]) for r in (got or [])]
        cal[code] = sorted(set(dates))
    ahead = {n: [d for d in cal.get(codes[t], []) if d > pd.Timestamp(end)] for n, t in tick.items()}
    missing = [n for n, d in ahead.items() if not d]
    if missing:
        raise RuntimeError(f"no holiday calendar for {', '.join(missing)}")
    out = pd.DataFrame([(n, d) for n, t in tick.items() for d in cal[codes[t]]], columns=["name", "date"])
    print(f"holidays: {len(out)} dates, calendars {', '.join(sorted(cal))}")
    return out


def refresh_reference(end: str, force: bool, refresh: bool) -> None:
    """Pull expiries.csv, static.csv and holidays.csv when missing or with --force; a
    refresh also updates files that are REFERENCE_DAYS old. A failed update of a file
    that exists is reported and tried again next run, until it is REFERENCE_MAX_DAYS old."""
    age = lambda f: (time.time() - (RAW / f).stat().st_mtime) / 86400  # noqa: E731  days
    jobs = {
        "static.csv": (lambda: pull_static(UNIVERSE),) * 2,
        "expiries.csv": (lambda: pull_expiries(UNIVERSE), lambda: refresh_expiries(UNIVERSE, end)),
        "holidays.csv": (lambda: pull_holidays(UNIVERSE, end),) * 2,
    }
    for f, (full, update) in jobs.items():
        exists = (RAW / f).exists()
        if force or not exists:
            full().to_csv(RAW / f, index=False)
        elif refresh and age(f) >= REFERENCE_DAYS:
            try:
                df = update()
                if f == "static.csv" and df[["FUT_VAL_PT", "CRNCY"]].isna().any().any():
                    raise RuntimeError("blank contract value or currency")
                df.to_csv(RAW / f, index=False)
                print(f"{f} refreshed")
            except Exception as exc:  # noqa: BLE001  the file in place still works
                if age(f) >= REFERENCE_MAX_DAYS:
                    raise
                print(f"WARNING: {f} not refreshed ({type(exc).__name__}: {exc})")


def check_fresh() -> None:
    """Stop the run if a market has a last session for which a contract the model holds
    has no price: the return of that session would silently be zero."""
    c = data.contracts()
    last = pd.to_datetime(c.groupby("contract")["date"].max())
    e = data.expiries()
    ref = roll_reference(e.set_index("contract"))
    g = data.lme_generics().set_index("date")
    stale = []
    for inst in UNIVERSE:
        m = data.market(inst.name)
        day = m.index[-1]
        if inst.root:
            held = cv.rolled(inst.name)["contract"].iloc[-2:].dropna().unique()
            stale += [f"{inst.name} {k} ends {last[k]:%Y-%m-%d}, market {day:%Y-%m-%d}"
                      for k in held if last[k] < day <= ref[k]]
        else:
            gi = g[g["name"] == inst.name]
            if gi.index.max() < day or pd.isna(m.at[day, "lme_fut_px"]) or pd.isna(gi["px2"].get(day, np.nan)):
                stale.append(f"{inst.name} LME generics incomplete for {day:%Y-%m-%d}")
    if stale:
        sys.exit("STALE PRICES: " + "; ".join(stale))


def pull_contracts(end: str, insts, refresh: bool = False) -> pd.DataFrame:
    """PX_LAST of each roll-cycle contract, only over the window it is held."""
    exp = pd.read_csv(RAW / "expiries.csv", parse_dates=["LAST_TRADEABLE_DT", "FUT_NOTICE_FIRST"])
    exp["month"] = exp["contract"].str.extract(r"([FGHJKMNQUVXZ])\d{1,2} Comdty$")[0]
    exp["ref"] = roll_reference(exp)
    end_ts = pd.Timestamp(end)
    out_path = RAW / "contracts.parquet"
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()
    # unfinished contracts are pulled again; their cached rows stay until the new history
    # arrives (replaced below), so a failed request cannot remove a contract from the cache
    repull = unfinished_contracts(done, exp) if refresh else set()
    have = set(done["contract"].unique()) - repull if not done.empty else set()
    first = pd.to_datetime(done.groupby("contract")["date"].min()) if not done.empty else pd.Series(dtype="M8[ns]")
    frames = [done] if not done.empty else []
    for inst in insts:
        if not inst.root:
            continue
        cyc = "".join(sorted(set(ROLL_CYCLE[inst.root]) | set(FULL_CYCLE.get(inst.root, ""))))
        e = exp[(exp["name"] == inst.name) & exp["month"].isin(list(cyc))].dropna(subset=["ref"])
        e = e.sort_values("ref")
        e = e[(e["ref"] >= pd.Timestamp(START) + pd.Timedelta(days=20))]
        # contracts beyond today: up to the one after the contract held at `end` under the
        # calibrated roll offset (needed for the forward curve); long offsets (e.g. 30
        # sessions) can put the held contract several listings out
        future = e[e["ref"] > end_ts]
        model_cyc = list(cv.roll_cycle(inst.name) or ROLL_CYCLE[inst.root])
        fut_refs = future.loc[future["month"].isin(model_cyc), "ref"]
        rd = cv.conventions()["roll_days"].get(inst.name, 0)
        exits = fut_refs - pd.offsets.BDay(rd)
        held = int(np.argmax(exits.values > end_ts)) if (exits > end_ts).any() else len(fut_refs) - 1
        last_ref = fut_refs.iloc[min(held + 1, len(fut_refs) - 1)] if len(fut_refs) else end_ts
        e = pd.concat([e[e["ref"] <= end_ts], future[future["ref"] <= last_ref]])
        # window starts from the previous contract in the model's roll cycle, which is held
        # longest; the wider FULL_CYCLE predecessor would cut the window short
        roll_refs = np.sort(e.loc[e["month"].isin(list(ROLL_CYCLE[inst.root])), "ref"].values)
        k = np.searchsorted(roll_refs, e["ref"].values) - 1
        prev_ref = pd.Series(np.where(k >= 0, roll_refs[np.clip(k, 0, None)],
                                      (e["ref"].iloc[0] - pd.Timedelta(days=200)).to_datetime64()))
        prev_ref = pd.to_datetime(prev_ref)
        jobs = []
        for (_, row), pr in zip(e.iterrows(), prev_ref):
            s_ts = min(pr - pd.Timedelta(days=45), end_ts - pd.Timedelta(days=90))
            if row["contract"] in have:
                # recent contracts whose cached window starts too late get re-pulled
                short = refresh and row["ref"] > end_ts - pd.Timedelta(days=400) and \
                    first.get(row["contract"], s_ts) > s_ts + pd.Timedelta(days=7)
                if not short:
                    continue
            s = s_ts.strftime("%Y-%m-%d")
            t = min(row["ref"], end_ts).strftime("%Y-%m-%d")
            jobs.append((row["contract"], s, t))
        got = bdh_many(jobs, ["PX_LAST", "PX_VOLUME", "PX_SETTLE"]) if jobs else {}
        if got and frames:
            frames[0] = frames[0][~frames[0]["contract"].isin(list(got))]
        for tk, h in got.items():
            df = use_settlement(h).reset_index()
            df["contract"] = tk
            df["name"] = inst.name
            frames.append(df)
        n_new = len(got)
        print(f"{inst.name:18s} cycle={cyc:12s} contracts={len(e)} new={n_new}")
        pd.concat(frames, ignore_index=True).to_parquet(out_path, index=False)
    return pd.concat(frames, ignore_index=True)


def pull_static(insts) -> pd.DataFrame:
    tickers, names = [], []
    for inst in insts:
        tickers.append(generic(inst.root, 1) if inst.root else inst.lme_vol_ticker)
        names.append(inst.name)
    s = bdp(tickers, ["NAME", "FUT_VAL_PT", "FUT_CONT_SIZE", "CRNCY", "QUOTE_UNITS", "EXCH_CODE"])
    s.insert(0, "name", names)
    s.index.name = "ticker"
    return s.reset_index()


def merge(path: Path, new: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Replace the rows of `names` in a cached table with `new`."""
    if not path.exists():
        return new
    if path.suffix == ".parquet":
        old = pd.read_parquet(path)
    else:
        old = pd.read_csv(path)
        new = new.copy()
        for c in new.select_dtypes("datetime").columns:
            new[c] = new[c].dt.strftime("%Y-%m-%d")
    return pd.concat([old[~old["name"].isin(names)], new], ignore_index=True)


def save(path: Path, df: pd.DataFrame):
    df.to_parquet(path, index=False) if path.suffix == ".parquet" else df.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-pull everything")
    ap.add_argument("--refresh", action="store_true",
                    help="extend histories to --end (generics, LME, live contracts)")
    ap.add_argument("--names", nargs="+", help="pull only these markets and merge into the cache")
    ap.add_argument("--end", default=date.today().isoformat())
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    again = args.force or args.refresh

    if args.names:
        insts = [BY_NAME[n] for n in args.names]
        for f, pull in (("static.csv", lambda: pull_static(insts)),
                        ("expiries.csv", lambda: pull_expiries(insts)),
                        ("prices.parquet", lambda: pull_history(args.end, insts)),
                        ("lme_generics.parquet", lambda: pull_lme_generics(args.end, insts))):
            save(RAW / f, merge(RAW / f, pull(), args.names))
        pull_fx(args.end).to_parquet(RAW / "fx.parquet", index=False)
        pull_contracts(args.end, insts)
        print("done")
        return

    refresh_reference(args.end, args.force, args.refresh)
    if again or not (RAW / "prices.parquet").exists():
        pull_history(args.end, UNIVERSE).to_parquet(RAW / "prices.parquet", index=False)
    if again or not (RAW / "lme_generics.parquet").exists():
        pull_lme_generics(args.end, UNIVERSE).to_parquet(RAW / "lme_generics.parquet", index=False)
    if again or not (RAW / "fx.parquet").exists():
        pull_fx(args.end).to_parquet(RAW / "fx.parquet", index=False)
    pull_contracts(args.end, UNIVERSE, refresh=args.refresh)
    full = RAW / "contracts_full.parquet"
    if args.refresh and full.exists():
        import pull_full_contracts
        pull_full_contracts.main(sorted(pd.read_parquet(full, columns=["name"])["name"].unique()), args.end)
    if args.refresh:
        check_fresh()
    print("done")


if __name__ == "__main__":
    main()
