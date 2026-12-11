"""Pull full-life daily histories of every listed delivery month for selected markets.

Needed to test alternative roll cycles (which months the CTA holds). Writes
data/raw/contracts_full.parquet. Delivery months of one market count as one
instrument, so this does not add to the instrument count.

    python scripts/pull_full_contracts.py SoybeanMeal Soybean LeanHogs ...
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cta.bbg import bdh_many  # noqa: E402
from cta.data import unfinished_contracts, use_settlement  # noqa: E402

RAW = ROOT / "data" / "raw"
START = pd.Timestamp("2010-01-01")
LIFE_DAYS = 400


def main(names, end=None):
    end = pd.Timestamp(end or date.today())
    exp = pd.read_csv(RAW / "expiries.csv", parse_dates=["LAST_TRADEABLE_DT", "FUT_NOTICE_FIRST"])
    exp["ref"] = exp[["LAST_TRADEABLE_DT", "FUT_NOTICE_FIRST"]].min(axis=1)
    out_path = RAW / "contracts_full.parquet"
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=["contract", "date"])
    # unfinished contracts are pulled again; their cached rows stay until the new history arrives
    have = set(done["contract"]) - unfinished_contracts(done, exp)
    frames = [done] if len(done) else []
    for name in names:
        e = exp[(exp["name"] == name) & (exp["ref"] >= START)].sort_values("ref")
        e = pd.concat([e[e["ref"] <= end], e[e["ref"] > end].head(4)])
        jobs = [(r.contract, min(r.ref - pd.Timedelta(days=LIFE_DAYS), end - pd.Timedelta(days=90)).strftime("%Y-%m-%d"),
                 min(r.ref, end).strftime("%Y-%m-%d"))
                for r in e.itertuples() if r.contract not in have]
        got = bdh_many(jobs, ["PX_LAST", "PX_VOLUME", "PX_SETTLE"]) if jobs else {}
        if got and frames:
            frames[0] = frames[0][~frames[0]["contract"].isin(list(got))]
        for tk, h in got.items():
            df = use_settlement(h).reset_index()
            df["contract"], df["name"] = tk, name
            frames.append(df)
        print(f"{name:18s} contracts={len(e)} new={len(got)}")
        pd.concat(frames, ignore_index=True).to_parquet(out_path, index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
