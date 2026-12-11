"""Populate data/metrics.db for past sessions.

    python scripts\\backfill_metrics.py [--days 14] [--end YYYY-MM-DD]

Runs the model for every common session in the last N calendar days up to --end
(default: latest common session) and stores all markets, metals included.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cta import conventions as cv  # noqa: E402
from cta import model, store  # noqa: E402
from cta.universe import NAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--end")
    args = ap.parse_args()
    last = min(cv.returns(n).index[-1] for n in NAMES)
    end = pd.Timestamp(args.end) if args.end else last
    idx = cv.returns("Crude").index
    dates = idx[(idx <= end) & (idx >= end - pd.Timedelta(days=args.days))]
    for d in dates:
        snap = model.snapshot(d)
        store.save_snapshot(snap, d)
        print(f"{d.date()}  stored {len(snap)} markets (S_t {snap.attrs['scaling']:.2f})")


if __name__ == "__main__":
    main()
