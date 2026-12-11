"""Produce the UBS-style CTA commodity tables (Part 1 and Part 2) for an as-of date.

    python scripts/run_report.py                       # latest session in the cache
    python scripts/run_report.py --asof 2026-08-13 --charts
    python scripts/run_report.py --asof 2026-09-30 --scaling 35.1

Outputs reports/<asof>/part1.csv, part2.csv, report.txt (and charts.png).
Run scripts/pull_bbg.py --refresh first to extend the data to recent dates.

Position scale: Position($mn) = Signal / Vol(3m) x L_i x S_t, with liquidity
weights L_i calibrated exactly and the portfolio scale S_t interpolated between
the calibration reports (flat beyond them) unless --scaling is given.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cta import conventions as cv  # noqa: E402
from cta import model  # noqa: E402
from cta.universe import UNIVERSE  # noqa: E402

PART1_HDR = {"sig_t": "Signal (t)", "sig_t2w": "Signal (t-2w)", "exp_sig": "Exp. Signal (t+2w)",
             "vol_t": "Vol (t)", "vol_t2w": "Vol (t-2w)", "exp_vol": "Exp. Vol",
             "pos_t": "Position (t) $mn", "pos_t2w": "Position (t-2w) $mn", "exp_pos": "Exp. Position $mn"}
PART2_HDR = {"pos_adv_t": "Pos %ADV (t)", "pos_adv_t2w": "Pos %ADV (t-2w)", "exp_pos_adv": "Exp. Pos %ADV",
             "recent_flow_adv": "Recent flows %ADV", "exp_flow_adv": "Exp. flows %ADV",
             "exp_flow_sig": "of which signal", "exp_flow_vol": "of which vol", "adv_bn": "ADV $bn"}
ROUND = {"sig_t": 2, "sig_t2w": 2, "exp_sig": 2, "vol_t": 3, "vol_t2w": 3, "exp_vol": 3,
         "pos_t": 0, "pos_t2w": 0, "exp_pos": 0, "adv_bn": 2}


def latest_session() -> pd.Timestamp:
    return min(cv.returns(i.name).index[-1] for i in UNIVERSE)


def sector_totals(snap: pd.DataFrame) -> pd.DataFrame:
    cols = ["pos_t", "pos_t2w", "exp_pos"]
    t = snap.groupby("sector")[cols].sum()
    t.loc["Total"] = t.sum()
    t["recent_flow"] = t["pos_t"] - t["pos_t2w"]
    t["exp_flow"] = t["exp_pos"] - t["pos_t"]
    return t.round(0)


def charts(snap: pd.DataFrame, path: Path, asof):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = snap.sort_values("pos_t")
    fig, ax = plt.subplots(1, 2, figsize=(14, 9), sharey=True)
    y = np.arange(len(s))
    ax[0].barh(y - 0.2, s["pos_t"], 0.4, label="Position (t)")
    ax[0].barh(y + 0.2, s["exp_pos"], 0.4, label="Exp. Position (t+2w)", alpha=0.7)
    ax[0].set_yticks(y, s.index)
    ax[0].set_xlabel("$mn")
    ax[0].legend()
    ax[0].set_title("Positions")
    ax[1].barh(y, s["exp_flow_sig"], 0.6, label="signal")
    ax[1].barh(y, s["exp_flow_vol"], 0.6, left=s["exp_flow_sig"].where(
        np.sign(s["exp_flow_sig"]) == np.sign(s["exp_flow_vol"]), 0), label="vol")
    ax[1].axvline(0, color="k", lw=0.5)
    ax[1].set_xlabel("% ADV")
    ax[1].legend()
    ax[1].set_title("Expected flows next 2 weeks")
    fig.suptitle(f"CTA commodity model, as of {asof}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", help="as-of date (default: latest common session)")
    ap.add_argument("--scaling", type=float, help="portfolio scale S_t ($mn per unit)")
    ap.add_argument("--paths", type=int, default=None, help="Monte Carlo paths")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--charts", action="store_true")
    args = ap.parse_args()

    asof = pd.Timestamp(args.asof) if args.asof else latest_session()
    snap = model.snapshot(asof, scaling=args.scaling, n_paths=args.paths)
    out = Path(args.out) / asof.strftime("%Y-%m-%d")
    out.mkdir(parents=True, exist_ok=True)

    p1 = snap[["sector", *PART1_HDR]].round(ROUND).rename(columns=PART1_HDR)
    p2 = snap[["sector", *PART2_HDR]].round(ROUND).round(1).rename(columns=PART2_HDR)
    p1.to_csv(out / "part1.csv")
    p2.to_csv(out / "part2.csv")
    crude_max = model.max_abs_position_10y("Crude", asof, args.scaling)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        text = "\n\n".join([
            f"CTA commodity model as of {asof.date()}   (S_t = {snap.attrs['scaling']:.2f} $mn per unit)",
            "Part 1: signals, vols and positions\n" + p1.to_string(),
            "Part 2: positions and flows in % of ADV\n" + p2.to_string(),
            "Sector totals ($mn)\n" + sector_totals(snap).to_string(),
            f"Crude: max |position| over 10y at today's scale ~ {crude_max:,.0f} $mn (approximate)",
        ])
    (out / "report.txt").write_text(text)
    print(text)
    if args.charts:
        charts(snap, out / "charts.png", asof.date())
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
