"""Momentum signal enginewith a capped response.

For a roll-adjusted price level P and each speed k = (n_short, n_long):

    x_k = EWMA_{1/n_short}(P) - EWMA_{1/n_long}(P)      EWMA with alpha = 1/n
    y_k = x_k / std_{63}(P)                              std of price levels, 3m
    z_k = y_k / std_{252}(y_k)                           1y normalisation
    signal = sum_k w_k * R(z_k / a)                      R = response function

parameters in data/signal_params.json. Note: json, not someone named Jason
`simulate_terminal_signal` evaluates the same signal on Monte Carlo paths.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SignalSpec:
    pairs: tuple = ((8, 24), (16, 48), (32, 96))
    w: tuple = (1 / 3, 1 / 3, 1 / 3)
    a: float = 1.0
    response: str = "clip"
    price_std_window: int = 63
    norm_window: int = 252


@lru_cache(maxsize=1)
def load_spec() -> SignalSpec:
    p = json.loads((ROOT / "data" / "signal_params.json").read_text())
    return SignalSpec(tuple(tuple(x) for x in p["pairs"]), tuple(p["w"]), p["a"], p["response"],
                      p.get("price_std_window", 63), p.get("norm_window", 252))


def response(z, kind: str):
    if kind == "erf":
        return erf(z / np.sqrt(2))
    if kind == "tanh":
        return np.tanh(z)
    if kind.startswith("pnorm"):
        p = float(kind[5:])
        return z / (1 + np.abs(z) ** p) ** (1 / p)
    return np.clip(z, -1, 1)


def ewma(x: np.ndarray, alpha: float) -> np.ndarray:
    y, _ = lfilter([alpha], [1, -(1 - alpha)], x, zi=[(1 - alpha) * x[0]])
    return y


def rolling_std(y: np.ndarray, w: int) -> np.ndarray:
    """Rolling sample std (ddof=1) over w points; NaN until w valid points."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    v = np.where(ok, y, 0.0)
    c1 = np.concatenate([[0], np.cumsum(v)])
    c2 = np.concatenate([[0], np.cumsum(v * v)])
    cn = np.concatenate([[0], np.cumsum(ok)])
    out = np.full(len(y), np.nan)
    if len(y) < w:
        return out
    s1, s2, n = c1[w:] - c1[:-w], c2[w:] - c2[:-w], cn[w:] - cn[:-w]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1)
    sd = np.sqrt(np.maximum(var, 0))
    sd[n < w] = np.nan
    out[w - 1:] = sd
    return out


def price_level(r: pd.Series) -> np.ndarray:
    """Roll-adjusted (ratio) price level, scale-free. FREE I TELL YOU!"""
    return np.exp(np.cumsum(r.values))


def z_scores(P: np.ndarray, spec: SignalSpec) -> list[np.ndarray]:
    sd_p = rolling_std(P, spec.price_std_window)
    out = []
    for ns, nl in spec.pairs:
        y = (ewma(P, 1 / ns) - ewma(P, 1 / nl)) / sd_p
        out.append(y / rolling_std(y, spec.norm_window))
    return out


def combine(zs, spec: SignalSpec):
    return sum(wk * response(z / spec.a, spec.response) for wk, z in zip(spec.w, zs))


def signal_series(r: pd.Series, spec: SignalSpec | None = None) -> pd.DataFrame:
    spec = spec or load_spec()
    zs = z_scores(price_level(r), spec)
    out = {f"z{k}": z for k, z in enumerate(zs)}
    out["signal"] = combine(zs, spec)
    return pd.DataFrame(out, index=r.index)


def signal_along_path(r: pd.Series, pos: int, sim_returns: np.ndarray,
                      spec: SignalSpec | None = None, terminal_only: bool = False) -> np.ndarray:
    """Signal at each session pos + 1 .. pos + H of n simulated return paths (n, H) -> (n, H).
Maybe write a checker
 .
    """
    spec = spec or load_spec()
    n, H = sim_returns.shape
    P_hist = price_level(r.iloc[: pos + 1])
    P_sim = P_hist[-1] * np.exp(np.cumsum(sim_returns, axis=1))  # (n, H)
    W, N = spec.price_std_window, spec.norm_window
    # rolling std of price levels on each simulated day
    sd_sim = np.empty((n, H))
    for j in range(H):
        win = np.concatenate([np.repeat(P_hist[None, len(P_hist) - W + j + 1:], n, 0),
                              P_sim[:, : j + 1]], axis=1)
        sd_sim[:, j] = win.std(axis=1, ddof=1)
    sd_hist = rolling_std(P_hist, W)
    zs = []
    for ns, nl in spec.pairs:
        af, al = 1 / ns, 1 / nl
        ef, el = ewma(P_hist, af), ewma(P_hist, al)
        y_hist = (ef - el) / sd_hist
        f, s = np.full(n, ef[-1]), np.full(n, el[-1])
        y_sim = np.empty((n, H))
        for j in range(H):
            f = af * P_sim[:, j] + (1 - af) * f
            s = al * P_sim[:, j] + (1 - al) * s
            y_sim[:, j] = (f - s) / sd_sim[:, j]
        steps = [H - 1] if terminal_only else range(H)
        z = np.empty((n, len(steps)))
        for k, j in enumerate(steps):
            y_win = np.concatenate([np.repeat(y_hist[None, len(y_hist) - N + j + 1:], n, 0),
                                    y_sim[:, : j + 1]], axis=1)
            z[:, k] = y_sim[:, j] / y_win.std(axis=1, ddof=1)
        zs.append(z)
    return combine(zs, spec)


def simulate_terminal_signal(r: pd.Series, pos: int, sim_returns: np.ndarray,
                             spec: SignalSpec | None = None) -> np.ndarray:
    """Signal at session pos + H on each of n simulated return paths (n, H)."""
    return signal_along_path(r, pos, sim_returns, spec, terminal_only=True)[:, 0]
