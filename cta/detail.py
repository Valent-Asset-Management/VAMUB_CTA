"""Per inst detail for report: price history, position ladder and forward scenarios.

Scenarios run over model's 2-week horizon (H sessions). With daily sd
sigma_d = Exp.Vol / sqrt(260) and the H-day move sigma_H = sigma_d x sqrt(H):

    up2     price ends +2 sigma_H from today
    down2   price ends -2 sigma_H
    trend   price continues at the mean daily log return of the last TREND_WINDOW 
    side2x  price ends unchanged, daily sd doubled
    mc_top  top 25% of the UBS-standard MC paths (model.expected_signal) by price at t+H
    mc_bot  bottom 25% of the same paths

The first four scenarios simulate n antithetic Brownian bridges: random daily returns
pinned to the scenario's end point, so realized vol stays realistic along the path.
The MC quartiles draw 4n antithetic paths like model.expected_signal
(daily sd = vol_mult x Exp.Vol / sqrt(260), drift -sd^2/2) and keep the n paths in the
top / bottom quartile of the terminal price. On every path the signal and Vol(3m) are
recomputed each session and the position is Signal / Vol x L_i x S_t (today's L_i,
S_t and ADV). 

Prices are the roll-adjusted series rebased to today's close of the held contract,
so the history has no roll gaps and joins the forward paths at today's price.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from . import conventions as cv
from . import model
from .signal import load_spec, signal_along_path
from .universe import seed_name

SCENARIOS = {"up2": "Up 2\u03c3", "down2": "Down 2\u03c3", "trend": "Trend continuation",
             "side2x": "Sideways, 2x vol", "mc_top": "MC top 25%", "mc_bot": "MC bottom 25%"}
TREND_WINDOW = 21
HISTORY_1Y = 260
HISTORY_LEAD = 60
LADDER_K = np.round(np.arange(-3, 3.01, 0.1), 1)
N_PATHS = 400


def _adjusted_price(name: str, pos: int) -> pd.Series:
    """Roll-adjusted price up to session"""
    d = cv.rolled(name).iloc[: pos + 1]
    lvl = np.exp(d["ret"].cumsum())
    return d["px"].iat[-1] * lvl / lvl.iat[-1]


def _vol_along(r_hist: np.ndarray, lr: np.ndarray, window: int, ann: float) -> np.ndarray:
    """Vol(window) at each simulated session: trailing real returns plus the path's returns."""
    n, H = lr.shape
    out = np.empty((n, H))
    for j in range(H):
        win = np.concatenate([np.repeat(r_hist[None, len(r_hist) - window + j + 1:], n, 0),
                              lr[:, : j + 1]], axis=1)
        out[:, j] = win.std(axis=1, ddof=1) * np.sqrt(ann)
    return out


def scenarios(name: str, pos: int, exp_vol: float, K: float, n_paths: int = N_PATHS,
              seed: int = 0) -> dict:
    """Price index (today = 1) and position $mn along each scenario's  path.

    The MC quartile scenarios each use
    their own representative (closest to the quartile average). `pos_mean` is the n-path
    average, 
    """
    c = cv.conventions()
    H, ann, W = c["flow_horizon"], c["annualization"], c["vol_window"]
    r = cv.returns(name)
    r_hist = r.values[: pos + 1]
    sd = exp_vol / np.sqrt(ann)
    rng = np.random.default_rng(seed + zlib.crc32(seed_name(name).encode()))
    eps = rng.standard_normal((n_paths // 2, H))
    eps = np.concatenate([eps, -eps]) * sd  # antithetic
    walk = np.cumsum(eps, axis=1)
    frac = np.arange(1, H + 1) / H
    bridge = walk - frac * walk[:, -1:]  # zero at both ends
    move = 2 * sd * np.sqrt(H)
    trend = r_hist[-TREND_WINDOW:].mean() * H
    targets = {"up2": (move, 1.0), "down2": (-move, 1.0), "trend": (trend, 1.0), "side2x": (0.0, 2.0)}
    paths, dist = {}, np.zeros(n_paths)
    for key, (target, vol_mult) in targets.items():
        X = vol_mult * bridge + frac * target  # cumulative log return
        lr = np.diff(np.hstack([np.zeros((n_paths, 1)), X]), axis=1)
        sig = signal_along_path(r, pos, lr, load_spec())
        vol = _vol_along(r_hist, lr, W, ann)
        p = sig / vol * K
        dist += (((p - p.mean(axis=0)) / (p.std(axis=0) + 1e-12)) ** 2).sum(axis=1)
        paths[key] = (X, p, target, float(sig[:, -1].mean()), float(vol[:, -1].mean()))
    i = int(np.argmin(dist))  # one noise draw for every bridge scenario, closest to the average positions
    out = {key: {"px": np.exp(X[i]), "pos": p[i], "pos_mean": p.mean(axis=0),
                 "sig": sig_m, "vol": vol_m, "move": float(np.expm1(target))}
           for key, (X, p, target, sig_m, vol_m) in paths.items()}
    # UBS-standard MC (as model.expected_signal), top / bottom quartile by terminal price
    sd_mc = model.mc_params()["vol_mult"] * sd
    eps_mc = rng.standard_normal((2 * n_paths, H))
    lr_mc = -0.5 * sd_mc * sd_mc + sd_mc * np.concatenate([eps_mc, -eps_mc])  # antithetic, 4n paths
    X_mc = np.cumsum(lr_mc, axis=1)
    order = np.argsort(X_mc[:, -1])
    for key, idx in {"mc_top": order[-n_paths:], "mc_bot": order[:n_paths]}.items():
        lr, X = lr_mc[idx], X_mc[idx]
        sig = signal_along_path(r, pos, lr, load_spec())
        vol = _vol_along(r_hist, lr, W, ann)
        p = sig / vol * K
        j = int(np.argmin((((p - p.mean(axis=0)) / (p.std(axis=0) + 1e-12)) ** 2).sum(axis=1)))
        out[key] = {"px": np.exp(X[j]), "pos": p[j], "pos_mean": p.mean(axis=0),
                    "sig": float(sig[:, -1].mean()), "vol": float(vol[:, -1].mean()),
                    "move": float(np.expm1(X[:, -1].mean()))}
    return out


def ladder(name: str, pos: int, exp_vol: float, K: float) -> pd.DataFrame:
    """Position if tomorrow's close is today's price x exp(k x daily sd), k in LADDER_K."""
    c = cv.conventions()
    sd = exp_vol / np.sqrt(c["annualization"])
    r = cv.returns(name)
    lr = (LADDER_K * sd)[:, None]
    sig = signal_along_path(r, pos, lr, load_spec())[:, 0]
    vol = _vol_along(r.values[: pos + 1], lr, c["vol_window"], c["annualization"])[:, 0]
    return pd.DataFrame({"k": LADDER_K, "px_rel": np.exp(lr[:, 0]), "pos": sig / vol * K})


def market_detail(name: str, asof, row: pd.Series, scaling: float) -> dict:
    """

    `row` is the market's model.snapshot() row (signal, vols, positions, ADV).
    """
    c = cv.conventions()
    r = cv.returns(name)
    pos = cv.asof_position(r.index, asof)
    K = model.liquidity()[name] * scaling
    px = _adjusted_price(name, pos)
    sig = model._signals(name)["signal"].iloc[: pos + 1]
    vol3m = model._vols(name)["vol3m"].iloc[: pos + 1]
    hist_pos = (sig / vol3m * K)
    px_now = float(px.iat[-1])
    rolled = cv.rolled(name)
    contract = str(rolled["contract"].iat[pos]) if "contract" in rolled else "LME 1st monthly prompt"
    exp_vol = float(row["exp_vol"])
    fwd_dates = pd.bdate_range(r.index[pos] + pd.offsets.BDay(1), periods=c["flow_horizon"])
    sc = scenarios(name, pos, exp_vol, K)
    lad = ladder(name, pos, exp_vol, K)
    fmt = lambda idx: [d.strftime("%Y-%m-%d") for d in idx]  # noqa: E731
    rnd = lambda a, n=4: [round(float(v), n) for v in a]  # noqa: E731
    lead = slice(-HISTORY_LEAD - 1, None)
    return {
        "adv_mn": float(row["adv_bn"]) * 1000,
        "now_px": round(px_now, 4), "now_pos": round(float(row["pos_t"]), 2),
        "exp_vol": exp_vol, "contract": contract,
        "y1": {"d": fmt(px.index[-HISTORY_1Y:]), "px": rnd(px.iloc[-HISTORY_1Y:]),
               "sig": rnd(sig.iloc[-HISTORY_1Y:], 3)},
        "lead": {"d": fmt(px.index[lead]), "px": rnd(px.iloc[lead]), "pos": rnd(hist_pos.iloc[lead], 2)},
        "fwd_d": fmt(fwd_dates),
        "scen": {k: {"px": rnd(v["px"] * px_now), "pos": rnd(v["pos"], 2), "pos_mean": rnd(v["pos_mean"], 2),
                     "sig": round(v["sig"], 4), "vol": round(v["vol"], 4), "move": round(v["move"], 4)}
                 for k, v in sc.items()},
        "lad": {"px": rnd(lad["px_rel"] * px_now), "pos": rnd(lad["pos"], 2)},
    }
