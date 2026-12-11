"""Daily interactive HTML report of the CTA commodity model.

Follows the Valent HTML report standard
(F:\\GIT\\VALENT_KNOWLEGE_REFERENCES\\VALENT_HTML_REPORT_SPEC.md): navy header bar
with slate accent and white logo, Aptos font stack, Plotly loaded once in
<head>, 40px content margins, standard footer.

Sections (figure numbers refer to the UBS biweekly):
  1. Quick refresher for a reference market               (Fig 55)
  2. Signals today vs forecast, all commodities           (Fig 1, commodities)
  3. Positions and expected flows %ADV, all commodities   (Fig 2, commodities)
  4. Signal today vs expected change                      (Fig 5, commodities)
  5-8. Ranked signals, positions/flows, flow decomposition, positions %ADV (Figs 56-59)
  9-10. Model detailed output Part 1 / Part 2              (Figs 60, 61)

    python scripts\\daily_report.py [--asof YYYY-MM-DD] [--scaling S] [--out FOLDER]

Writes reports/daily/cta_commodities_YYYY-MM-DD.html and latest.html.
"""

import argparse
import base64
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs, get_plotlyjs_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cta import config, detail, store  # noqa: E402
from cta import conventions as cv  # noqa: E402
from cta import model  # noqa: E402
from cta.universe import DERIVED_NAMES, UNIVERSE  # noqa: E402

NAVY, SLATE, META, GRID, BG = "#082850", "#608098", "#b0c4d8", "#d6dee8", "#fafafa"
SHORT = "#b5463e"  # shorts / negative values
FONT = "Aptos, Segoe UI, Helvetica, Arial, sans-serif"
SECTOR_COLORS = {"Energy": NAVY, "Precious": "#c9a227", "Industrials": SLATE,
                 "Ags": "#5b8c5a", "Livestock": SHORT}
LOGO = ROOT / "assets" / "Valent_Logo_White.png"
REFERENCE_MARKET = "Crude"
# report labels where they differ from the model's market names (which match the UBS labels)
DISPLAY_NAMES = {"HeardRedWheat": "HR Wheat", "LowSulphurGasoil": "Gasoil",
                 "SoybeanMeal": "Soy Meal", "CattleFeeder": "Feeder Cattle"}
REPORT_TITLE = "CTA Positioning &amp; Flows"
IDENTIFIER = "Commodities"
PLOTLY_CONFIG = {"displaylogo": False, "responsive": True}
# plotly.js "basic" bundle (bar, scatter, pie): ~1.1 MB vs ~4.8 MB for the full bundle,
# which keeps the report small enough to email as plain HTML. Must match the plotly.js
# version of the installed plotly package; otherwise the full bundle is embedded.
PLOTLY_BASIC = ROOT / "assets" / f"plotly-basic-{get_plotlyjs_version()}.min.js"


def plotly_js() -> str:
    return PLOTLY_BASIC.read_text(encoding="utf-8") if PLOTLY_BASIC.exists() else get_plotlyjs()


# ---------------------------------------------------------------- charts ----
def _layout(fig, height, **kw):
    kw.setdefault("margin", dict(l=10, r=20, t=40, b=10))
    fig.update_layout(
        height=height, template="plotly_white", font=dict(family=FONT, color=NAVY, size=12),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="center", x=0.5),
        hoverlabel=dict(font_family=FONT), **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=SLATE, zerolinewidth=1)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=SLATE, zerolinewidth=1)
    return fig


def _html(fig) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_CONFIG)


def _robust_limit(values):
    """Axis limit of ~1.35x the 90th percentile, or None if nothing would be clipped."""
    v = np.abs(np.asarray(values, float))
    v = v[np.isfinite(v)]
    lim = max(1.35 * np.percentile(v, 90), 1.0)
    return lim if v.max() > lim * 1.05 else None


def _clip_note_anns(cats, vals, lim, horizontal=True) -> list[dict]:
    """Annotations labelling bars that run past the axis limit with their true value."""
    anns = []
    for c, v in zip(cats, vals):
        if np.isfinite(v) and abs(v) > lim:
            pos = dict(x=np.sign(v) * lim, y=c) if horizontal else dict(x=c, y=np.sign(v) * lim)
            anns.append(dict(**pos, text=f"<b>{v:,.0f}</b>", showarrow=False,
                             xanchor=("right" if v > 0 else "left") if horizontal else "center",
                             bgcolor="rgba(255,255,255,0.85)", font=dict(size=10, color=NAVY)))
    return anns


def _clip_notes(fig, cats, vals, lim, horizontal=True):
    """Label bars that run past the axis limit with their true value."""
    for a in _clip_note_anns(cats, vals, lim, horizontal):
        fig.add_annotation(**a)


def _axis_notes_layout(cats, note_series, all_vals, horizontal=True) -> dict:
    """Per-scenario relayout: axis range for this scenario's values plus its clip notes."""
    lim = _robust_limit(all_vals)
    if lim:
        anns = [a for v in note_series for a in _clip_note_anns(cats, v, lim, horizontal)]
        return {("xaxis.range" if horizontal else "yaxis.range"): [-lim, lim], "annotations": anns}
    return {("xaxis.autorange" if horizontal else "yaxis.autorange"): True, "annotations": []}


def chart_signals_vs_forecast(s, scen=None):
    """Fig 1 (commodities): current vs expected signal."""
    fig = go.Figure([
        go.Bar(x=s.index, y=s["sig_t"], name="Signal (t)", marker_color=NAVY,
               hovertemplate="%{x}<br>Signal (t): %{y:.2f}<extra></extra>"),
        go.Bar(x=s.index, y=s["exp_sig"], name="Exp. Signal (t+2w)", marker_color=META,
               hovertemplate=("%{x}<br>%{data.name}: %{y:.2f}<extra></extra>" if scen else
                              "%{x}<br>Exp. Signal: %{y:.2f}<extra></extra>")),
    ])
    _layout(fig, 420, barmode="group", bargap=0.25)
    fig.update_yaxes(range=[-1.05, 1.05], title="Signal value [-1, +1]")
    fig.update_xaxes(tickangle=-50)
    if scen:
        opts = {MC_LABEL: {"y": [list(s["exp_sig"].round(3))], "name": ["Exp. Signal (t+2w)"]}}
        opts.update({lbl: {"y": [list(f["exp_sig"])], "name": [f"Exp. Signal ({lbl})"]}
                     for lbl, f in scen.items()})
        _scen_menu(fig, opts, [1])
    return _html(fig)


def chart_pos_flows(s, scen=None):
    """Fig 2 (commodities): position and expected flows, % of ADV."""
    fig = go.Figure([
        go.Bar(x=s.index, y=s["pos_adv_t"], name="Position (t, %ADV)", marker_color=NAVY,
               hovertemplate="%{x}<br>Position: %{y:.1f}% ADV<extra></extra>"),
        go.Bar(x=s.index, y=s["exp_flow_adv"], name="Expected flows (t, t+2w, %ADV)", marker_color=SLATE,
               hovertemplate=("%{x}<br>%{data.name}: %{y:.1f}% ADV<extra></extra>" if scen else
                              "%{x}<br>Expected flows: %{y:.1f}% ADV<extra></extra>")),
    ])
    _layout(fig, 420, barmode="group", bargap=0.25)
    fig.update_yaxes(title="% of ADV")
    fig.update_xaxes(tickangle=-50)
    if scen:
        flows = {MC_LABEL: s["exp_flow_adv"]} | {lbl: f["exp_flow_adv"] for lbl, f in scen.items()}
        names = {MC_LABEL: "Expected flows (t, t+2w, %ADV)"} | \
            {lbl: f"Expected flows ({lbl}, %ADV)" for lbl in scen}
        opts = {lbl: {"y": [list(np.round(fl, 2))], "name": [names[lbl]]} for lbl, fl in flows.items()}
        extra = {lbl: _axis_notes_layout(s.index, [s["pos_adv_t"], fl], np.r_[s["pos_adv_t"], fl],
                                         horizontal=False) for lbl, fl in flows.items()}
        _scen_menu(fig, opts, [1], extra)
    lim = _robust_limit(np.r_[s["pos_adv_t"], s["exp_flow_adv"]])
    if lim:
        fig.update_yaxes(range=[-lim, lim])
        _clip_notes(fig, s.index, s["pos_adv_t"], lim, horizontal=False)
        _clip_notes(fig, s.index, s["exp_flow_adv"], lim, horizontal=False)
    return _html(fig)


SC_W, SC_H = 1040, 640              # fixed size so label positions (in pixels) stay valid
SC_M = dict(l=70, r=30, t=50, b=60)  # explicit margins -> known plot area
LABEL_PX, LABEL_H, MARKER_R = 5.9, 14, 7  # approx. text width per char / height, marker radius


def place_labels(pts, labels, w, h, obstacles=()):
    """Choose a non-overlapping label box for every point (pixel coordinates, y down).

    Greedy: most crowded points first; each label tries 8 directions at growing
    distances and takes the first box that overlaps no placed label, no marker,
    no obstacle and stays inside the plot. Returns [(dx, dy, ok)] per point,
    where (dx, dy) is the label-centre offset from the point.
    """
    n = len(pts)
    pts = np.asarray(pts, float)
    sizes = [(LABEL_PX * len(t) + 6, LABEL_H) for t in labels]
    near = [(np.hypot(*(pts - p).T) < 60).sum() for p in pts]
    order = sorted(range(n), key=lambda i: -near[i])
    angles = [np.deg2rad(a) for a in (30, 150, -30, -150, 90, -90, 0, 180)]  # up-right first
    boxes, res = [], [None] * n

    def box(cx, cy, wd, ht):
        return (cx - wd / 2, cy - ht / 2, cx + wd / 2, cy + ht / 2)

    def hit(b, o, pad=2):
        return not (b[2] + pad < o[0] or o[2] + pad < b[0] or b[3] + pad < o[1] or o[3] + pad < b[1])

    markers = [box(x, y, 2 * MARKER_R, 2 * MARKER_R) for x, y in pts]
    for i in order:
        wd, ht = sizes[i]
        best = None
        for dist in (4, 14, 26, 40, 56, 76, 100, 130):
            for a in angles:
                # push the box centre out so its near edge sits `dist` from the point
                cx = pts[i][0] + np.cos(a) * (dist + wd / 2 * abs(np.cos(a)) + MARKER_R)
                cy = pts[i][1] - np.sin(a) * (dist + ht / 2 * abs(np.sin(a)) + MARKER_R)
                b = box(cx, cy, wd, ht)
                if b[0] < 0 or b[2] > w or b[1] < 0 or b[3] > h:
                    continue
                clash = sum(hit(b, o) for o in boxes) + sum(hit(b, m, 0) for j, m in enumerate(markers) if j != i) \
                    + sum(hit(b, o) for o in obstacles) + hit(b, markers[i], 0)
                if clash == 0:
                    best = (cx - pts[i][0], cy - pts[i][1], True, b)
                    break
            if best is not None:
                break
        if best is None:  # nothing free: fall back to the right of the point
            cx, cy = pts[i][0] + MARKER_R + wd / 2 + 2, pts[i][1]
            best = (cx - pts[i][0], cy - pts[i][1], False, box(cx, cy, wd, ht))
        boxes.append(best[3])
        res[i] = best[:3]
    return res


def _scatter_state(s, exp):
    """Everything about the scatter that depends on the expected signal `exp`.

    Returns (y per sector trace, customdata per trace, annotations, shapes, y range).
    """
    x0, x1 = -1.08, 1.08
    dx = exp - s["sig_t"]
    top = max(0.35, dx.abs().max() * 1.15)  # symmetric y axis: max = |min|
    bot = -top
    ys = [exp.loc[g.index] - g["sig_t"] for _, g in s.groupby("sector")]
    cds = [exp.loc[g.index] for _, g in s.groupby("sector")]
    shapes = [dict(type="rect", x0=0, x1=x1, y0=0, y1=top, fillcolor=NAVY, opacity=0.05, line_width=0),
              dict(type="rect", x0=x0, x1=0, y0=bot, y1=0, fillcolor=SHORT, opacity=0.06, line_width=0)]
    anns = [dict(x=x1 - 0.02, y=top, text="<b>Buy</b>", showarrow=False,
                 xanchor="right", yanchor="top", font=dict(color=NAVY)),
            dict(x=x0 + 0.02, y=bot, text="<b>Sell</b>", showarrow=False,
                 xanchor="left", yanchor="bottom", font=dict(color=SHORT))]
    # non-overlapping data labels, positioned in pixel space
    w, h = SC_W - SC_M["l"] - SC_M["r"], SC_H - SC_M["t"] - SC_M["b"]
    px = (s["sig_t"].values - x0) / (x1 - x0) * w
    py = (top - dx.values) / (top - bot) * h
    corner = [(w - 40, 0, w, 20), (0, h - 20, 40, h)]  # the Buy / Sell captions
    placed = place_labels(np.c_[px, py], list(s.index), w, h, corner)
    for name, x, y, (ox, oy, ok) in zip(s.index, s["sig_t"], dx, placed):
        far = np.hypot(ox, oy) > 24  # leader line only when the label sits away from its point
        kw = dict(ax=ox, ay=oy, axref="pixel", ayref="pixel", showarrow=True, arrowhead=0,
                  arrowwidth=0.8, arrowcolor=SLATE, standoff=MARKER_R) if far else \
            dict(showarrow=False, xshift=ox, yshift=-oy)
        anns.append(dict(x=x, y=y, text=name, xanchor="center", yanchor="middle",
                         font=dict(size=10, color=NAVY), **kw))
    return ys, cds, anns, shapes, [bot, top]


def chart_signal_scatter(s, scen=None):
    """Fig 5 (commodities): signal today vs expected change, by sector."""
    x0, x1 = -1.08, 1.08
    ys, cds, anns, shapes, rng = _scatter_state(s, s["exp_sig"])
    fig = go.Figure()
    for sh in shapes:
        fig.add_shape(**sh)
    for (sec, g), y, cd in zip(s.groupby("sector"), ys, cds):
        fig.add_trace(go.Scatter(
            x=g["sig_t"], y=y, mode="markers", name=sec, text=g.index,
            marker=dict(size=2 * MARKER_R, color=SECTOR_COLORS[sec], line=dict(color="white", width=1)),
            customdata=cd,
            hovertemplate="%{text}<br>Signal (t): %{x:.2f}<br>Exp. signal: %{customdata:.2f}"
                          "<br>Expected change: %{y:+.2f}<extra></extra>"))
    for a in anns:
        fig.add_annotation(**a)
    _layout(fig, SC_H, width=SC_W, margin=SC_M)
    fig.update_xaxes(range=[x0, x1], title="Current signal (t)")
    fig.update_yaxes(range=rng, title="Expected change in signal (t, t+2w)")
    if scen:
        idx = list(range(len(ys)))
        clean = lambda vv: [[round(float(v), 4) for v in arr] for arr in vv]  # noqa: E731
        opts = {MC_LABEL: {"y": clean(ys), "customdata": clean(cds)}}
        extra = {MC_LABEL: {"annotations": anns, "shapes": shapes, "yaxis.range": rng}}
        for lbl, f in scen.items():
            ys2, cds2, anns2, shapes2, rng2 = _scatter_state(s, f["exp_sig"].astype(float))
            opts[lbl] = {"y": clean(ys2), "customdata": clean(cds2)}
            extra[lbl] = {"annotations": anns2, "shapes": shapes2, "yaxis.range": rng2}
        _scen_menu(fig, opts, idx, extra)
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"displaylogo": False, "responsive": False})


def _ranked(fig, s, xtitle):
    _layout(fig, 26 * len(s) + 140, bargap=0.3)
    fig.update_yaxes(categoryorder="array", categoryarray=list(s.index)[::-1], showgrid=False)
    fig.update_xaxes(title=xtitle)
    return fig


def chart_signals_ranked(s, scen=None):
    """Fig 56: bar = current signal; markers = past and expected."""
    colors = [NAVY if v >= 0 else SHORT for v in s["sig_t"]]
    fig = go.Figure([
        go.Bar(y=s.index, x=s["sig_t"], orientation="h", name="Current Signal (t)", marker_color=colors,
               hovertemplate="%{y}<br>Signal (t): %{x:.2f}<extra></extra>"),
        go.Scatter(y=s.index, x=s["sig_t2w"], mode="markers", name="Past Signal (t-2w)",
                   marker=dict(symbol="circle", size=8, color=META, line=dict(color=SLATE, width=1)),
                   hovertemplate="%{y}<br>Signal (t-2w): %{x:.2f}<extra></extra>"),
        go.Scatter(y=s.index, x=s["exp_sig"], mode="markers", name="Expected Signal (t+2w)",
                   marker=dict(symbol="diamond", size=9, color="#c9a227", line=dict(color=NAVY, width=1)),
                   hovertemplate=("%{y}<br>%{data.name}: %{x:.2f}<extra></extra>" if scen else
                                  "%{y}<br>Exp. Signal: %{x:.2f}<extra></extra>")),
    ])
    _ranked(fig, s, "Signal value [-1, +1]").update_xaxes(range=[-1.05, 1.05])
    if scen:
        exps = {MC_LABEL: s["exp_sig"].round(3)} | {lbl: f["exp_sig"] for lbl, f in scen.items()}
        names = {MC_LABEL: "Expected Signal (t+2w)"} | {lbl: f"Expected Signal ({lbl})" for lbl in scen}
        opts = {lbl: {"x": [list(e)], "name": [names[lbl]]} for lbl, e in exps.items()}
        extra = {lbl: {"annotations": _move_arrows(s.index, s["sig_t2w"], e, 2.1)} for lbl, e in exps.items()}
        _scen_menu(fig, opts, [2], extra)
        for a in extra[MC_LABEL]["annotations"]:
            fig.add_annotation(**a)
        return _arrow_wrap(_html(fig))
    return _html(fig)


def chart_pos_flows_ranked(s, scen=None):
    """Fig 57: position (t) and expected flows, %ADV."""
    fig = go.Figure([
        go.Bar(y=s.index, x=s["pos_adv_t"], orientation="h", name="Position (t, %ADV)", marker_color=NAVY,
               hovertemplate="%{y}<br>Position: %{x:.1f}% ADV<extra></extra>"),
        go.Bar(y=s.index, x=s["exp_flow_adv"], orientation="h", name="Expected Flows (t, t+2w, %ADV)",
               marker_color=SLATE,
               hovertemplate=("%{y}<br>%{data.name}: %{x:.1f}% ADV<extra></extra>" if scen else
                              "%{y}<br>Expected flows: %{x:.1f}% ADV<extra></extra>")),
    ])
    _ranked(fig, s, "% of ADV").update_layout(barmode="group")
    if scen:
        flows = {MC_LABEL: s["exp_flow_adv"]} | {lbl: f["exp_flow_adv"] for lbl, f in scen.items()}
        names = {MC_LABEL: "Expected Flows (t, t+2w, %ADV)"} | \
            {lbl: f"Expected Flows ({lbl}, %ADV)" for lbl in scen}
        opts = {lbl: {"x": [list(np.round(fl, 2))], "name": [names[lbl]]} for lbl, fl in flows.items()}
        extra = {lbl: _axis_notes_layout(s.index, [s["pos_adv_t"], fl], np.r_[s["pos_adv_t"], fl])
                 for lbl, fl in flows.items()}
        _scen_menu(fig, opts, [1], extra)
    lim = _robust_limit(np.r_[s["pos_adv_t"], s["exp_flow_adv"]])
    if lim:
        fig.update_xaxes(range=[-lim, lim])
        _clip_notes(fig, s.index, s["pos_adv_t"], lim)
        _clip_notes(fig, s.index, s["exp_flow_adv"], lim)
    return _html(fig)


def chart_flow_decomp(s, scen=None):
    """Fig 58: expected flows split into signal and vol contributions."""
    fig = go.Figure([
        go.Bar(y=s.index, x=s["exp_flow_sig"], orientation="h", name="From signal change", marker_color=NAVY,
               hovertemplate="%{y}<br>From signal: %{x:.1f}% ADV<extra></extra>"),
        go.Bar(y=s.index, x=s["exp_flow_vol"], orientation="h", name="From vol change", marker_color=META,
               hovertemplate="%{y}<br>From vol: %{x:.1f}% ADV<extra></extra>"),
        go.Scatter(y=s.index, x=s["exp_flow_adv"], mode="markers", name="Total expected flows",
                   marker=dict(size=8, color=SHORT, line=dict(color="white", width=1)),
                   hovertemplate="%{y}<br>Total: %{x:.1f}% ADV<extra></extra>"),
    ])
    _ranked(fig, s, "% of ADV").update_layout(barmode="relative")
    if scen:
        parts = {MC_LABEL: (s["exp_flow_sig"], s["exp_flow_vol"], s["exp_flow_adv"])}
        parts.update({lbl: (f["exp_flow_sig"], f["exp_flow_vol"], f["exp_flow_adv"])
                      for lbl, f in scen.items()})
        opts = {lbl: {"x": [list(np.round(fs, 2)), list(np.round(fv, 2)), list(np.round(tot, 2))]}
                for lbl, (fs, fv, tot) in parts.items()}
        extra = {lbl: _axis_notes_layout(s.index, [tot], np.r_[fs, fv, tot])
                 for lbl, (fs, fv, tot) in parts.items()}
        _scen_menu(fig, opts, [0, 1, 2], extra)
    lim = _robust_limit(np.r_[s["exp_flow_sig"], s["exp_flow_vol"], s["exp_flow_adv"]])
    if lim:
        fig.update_xaxes(range=[-lim, lim])
        _clip_notes(fig, s.index, s["exp_flow_adv"], lim)
    return _html(fig)


def _asym_label(up, down) -> tuple[str, str]:
    """Ratio label and colour for buying in Up 2 sigma (`up`) vs selling in Down 2 sigma (`down`)."""
    buy, sell = up, -down
    if min(buy, sell) < 0.1:
        return "one-sided", SLATE
    r = max(buy, sell) / min(buy, sell)
    if r < 1.2:
        return "~sym", SLATE
    txt = ">10x" if r > 10 else f"{r:.1f}x"
    return (f"{txt} sell", SHORT) if sell > buy else (f"{txt} buy", NAVY)


def chart_asymmetry(s, scen):
    """Flows if price ends +2 sigma vs -2 sigma (400-path averages), most sell-skewed first."""
    up = scen[detail.SCENARIOS["up2"]]["exp_flow_adv"].astype(float)
    down = scen[detail.SCENARIOS["down2"]]["exp_flow_adv"].astype(float)
    order = list((up + down).sort_values().index)
    up, down = up[order], down[order]
    net = up + down
    labels = [_asym_label(u, d) for u, d in zip(up, down)]
    cd = np.c_[up, down, net, s.loc[order, "sig_t"], s.loc[order, "pos_adv_t"]].round(2)
    cd = [list(row) + [lbl] for row, (lbl, _) in zip(cd.tolist(), labels)]
    hover = ("%{y}<br>Up 2\u03c3: %{customdata[0]:+.1f}% ADV<br>Down 2\u03c3: %{customdata[1]:+.1f}% ADV"
             "<br>Net: %{customdata[2]:+.1f}% ADV (%{customdata[5]})"
             "<br>Signal (t): %{customdata[3]:.2f}<br>Position (t): %{customdata[4]:.1f}% ADV<extra></extra>")
    fig = go.Figure([
        go.Bar(y=order, x=up, orientation="h", name="Up 2\u03c3 flow", marker_color=NAVY,
               customdata=cd, hovertemplate=hover),
        go.Bar(y=order, x=down, orientation="h", name="Down 2\u03c3 flow", marker_color=SHORT,
               customdata=cd, hovertemplate=hover),
        go.Scatter(y=order, x=net, mode="markers", name="Net (Up + Down)",
                   marker=dict(symbol="diamond", size=9, color="#c9a227", line=dict(color=NAVY, width=1)),
                   customdata=cd, hovertemplate=hover),
    ])
    _layout(fig, 26 * len(order) + 140, barmode="group", bargap=0.3, margin=dict(l=10, r=90, t=40, b=10))
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], showgrid=False)
    fig.update_xaxes(title="% of ADV")
    for name, (lbl, color) in zip(order, labels):
        fig.add_annotation(x=1.01, xref="paper", y=name, yref="y", text=lbl, showarrow=False,
                           xanchor="left", font=dict(size=11, color=color))
    lim = _robust_limit(np.r_[up, down, net])
    if lim:
        fig.update_xaxes(range=[-lim, lim])
        _clip_notes(fig, order, up, lim)
        _clip_notes(fig, order, down, lim)
    return _html(fig)


ARROW_RIGHT, ARROW_LEFT = "#1b9e77", "#d95f02"   # moving right (green) / left (orange)


def _move_arrows(cats, start, end, span, lim=None) -> list[dict]:
    """Solid arrows from each `start` marker to its `end` marker, coloured by direction.

    GRAD_JS fades each shaft from tail to head once plotly has drawn it. Values are clipped
    to +-lim when given; `span` is the axis width in data units (moves under 2% of it get
    no arrow).
    """
    clip = (lambda v: float(np.clip(v, -lim, lim))) if lim else float
    anns = []
    for c, a, b in zip(cats, start, end):
        a, b = clip(a), clip(b)
        if not (np.isfinite(a) and np.isfinite(b)) or abs(b - a) < 0.02 * span:
            continue
        anns.append(dict(x=round(b, 3), y=c, ax=round(a, 3), ay=0, xref="x", yref="y", axref="x",
                         ayref="pixel", text="", showarrow=True, arrowhead=2, arrowsize=0.9,
                         arrowwidth=2.2, arrowcolor=ARROW_RIGHT if b > a else ARROW_LEFT,
                         standoff=6, startstandoff=5))
    return anns


def _arrow_wrap(chart_html) -> str:
    """Chart with gradient arrows (GRAD_JS) and a checkbox that shows / hides them."""
    return ("<div class='grad-arrows'><div class='arrow-bar'><label class='arrow-toggle'>"
            "<input type='checkbox' checked "
            "onchange=\"this.closest('.grad-arrows').classList.toggle('no-arrows', !this.checked)\">"
            " Show arrows</label></div>" + chart_html + "</div>")


GRAD_JS = """
(function () {
  // Plotly redraws annotations on every update, so the gradients are re-applied after each plot.
  const NS = "http://www.w3.org/2000/svg";
  let n = 0;
  function grad(gd) {
    gd.querySelectorAll(".annotation-arrow-g").forEach(g => {
      const line = g.querySelector("path");
      if (!line || line.dataset.grad) return;
      const m = (line.getAttribute("d") || "").match(/M([-\\d.e]+),([-\\d.e]+)L([-\\d.e]+),([-\\d.e]+)/);
      if (!m) return;
      const lg = document.createElementNS(NS, "linearGradient"), id = "arrowgrad" + (n++);
      lg.setAttribute("id", id);
      lg.setAttribute("gradientUnits", "userSpaceOnUse");
      ["x1", "y1", "x2", "y2"].forEach((k, i) => lg.setAttribute(k, m[i + 1]));
      [[0, 0.08], [1, 1]].forEach(([off, op]) => {
        const st = document.createElementNS(NS, "stop");
        st.setAttribute("offset", off);
        st.setAttribute("stop-color", line.style.stroke);
        st.setAttribute("stop-opacity", op);
        lg.appendChild(st);
      });
      const defs = document.createElementNS(NS, "defs");
      defs.appendChild(lg);
      g.insertBefore(defs, g.firstChild);
      line.style.stroke = "url(#" + id + ")";
      line.dataset.grad = "1";
    });
  }
  function init() {
    document.querySelectorAll(".grad-arrows .plotly-graph-div").forEach(gd => {
      if (!gd.dataset.gradHooked && gd.on) { gd.on("plotly_afterplot", () => grad(gd)); gd.dataset.gradHooked = "1"; }
      grad(gd);
    });
  }
  init();
  window.addEventListener("load", init);
})();
"""


def chart_pos_adv_ranked(s, scen=None):
    """Fig 59: positions as %ADV -- current bar, past and expected markers.

    `scen` ({label: frame}) adds a selector that swaps the diamonds between
    the MC expectation and each forward walk's position at t+2w, with faint
    arrows from each circle to its diamond.
    """
    colors = [NAVY if v >= 0 else SHORT for v in s["pos_adv_t"]]
    fig = go.Figure([
        go.Bar(y=s.index, x=s["pos_adv_t"], orientation="h", name="Position (t, %ADV)", marker_color=colors,
               hovertemplate="%{y}<br>Position (t): %{x:.1f}% ADV<extra></extra>"),
        go.Scatter(y=s.index, x=s["pos_adv_t2w"], mode="markers", name="Position (t-2w, %ADV)",
                   marker=dict(symbol="circle", size=8, color=META, line=dict(color=SLATE, width=1)),
                   hovertemplate="%{y}<br>Position (t-2w): %{x:.1f}% ADV<extra></extra>"),
        go.Scatter(y=s.index, x=s["exp_pos_adv"], mode="markers", name="Exp. Position (t+2w, %ADV)",
                   marker=dict(symbol="diamond", size=9, color="#c9a227", line=dict(color=NAVY, width=1)),
                   hovertemplate=("%{y}<br>%{data.name}: %{x:.1f}% ADV<extra></extra>" if scen else
                                  "%{y}<br>Exp. position: %{x:.1f}% ADV<extra></extra>")),
    ])
    _ranked(fig, s, "% of ADV")
    allv = np.r_[s["pos_adv_t"], s["pos_adv_t2w"], s["exp_pos_adv"]]
    lim = _robust_limit(allv)
    if scen:
        exps = {MC_LABEL: s["exp_pos_adv"]} | {lbl: f["exp_pos_adv"] for lbl, f in scen.items()}
        names = {MC_LABEL: "Exp. Position (t+2w, %ADV)"} | \
            {lbl: f"Exp. Position ({lbl}, %ADV)" for lbl in scen}
        opts = {lbl: {"x": [list(np.round(e, 2))], "name": [names[lbl]]} for lbl, e in exps.items()}
        extra = {}
        for lbl, e in exps.items():
            vals = np.r_[s["pos_adv_t"], s["pos_adv_t2w"], e]
            lm = _robust_limit(vals)
            extra[lbl] = _axis_notes_layout(s.index, [s["pos_adv_t"]], vals)
            extra[lbl]["annotations"] = _move_arrows(s.index, s["pos_adv_t2w"], e,
                                                     2 * lm if lm else float(np.ptp(vals)), lm) \
                + extra[lbl]["annotations"]
        _scen_menu(fig, opts, [2], extra)
        for a in _move_arrows(s.index, s["pos_adv_t2w"], s["exp_pos_adv"],
                              2 * lim if lim else float(np.ptp(allv)), lim):
            fig.add_annotation(**a)
    if lim:
        fig.update_xaxes(range=[-lim, lim])
        _clip_notes(fig, s.index, s["pos_adv_t"], lim)
    return _arrow_wrap(_html(fig)) if scen else _html(fig)


# ---------------------------------------------------------------- tables ----
def _td(v, dec=2, pct=False, signed=True):
    if pd.isna(v):
        return "<td>-</td>"
    txt = f"{v * 100:,.1f}%" if pct else f"{v:,.{dec}f}"
    cls = (" class='pos'" if v > 0 else " class='neg'") if signed and abs(v) > 1e-9 else ""
    return f"<td{cls}>{txt}</td>"


def refresher_table(r, max10y_mn, name):
    adv_mn = r["adv_bn"] * 1000
    items = [
        ("Signal (t)", f"{r['sig_t']:.2f}",
         "Current momentum signal. The sign gives the direction (+ = long, - = short); the magnitude gives the confidence [0 to 100%]."),
        ("Signal (t-2w)", f"{r['sig_t2w']:.2f}", "Past momentum signal, observed 2 weeks ago."),
        ("Exp. Signal (t+2w)", f"{r['exp_sig']:.2f}", "Expected momentum signal, Monte Carlo forecast with a 2-week horizon."),
        ("Volatility (t)", f"{r['vol_t'] * 100:.1f}%", "Current realized volatility, 3m rolling window."),
        ("Volatility (t-2w)", f"{r['vol_t2w'] * 100:.1f}%", "Past realized volatility, observed 2 weeks ago (3m window)."),
        ("Exp. Vol (t+2w)", f"{r['exp_vol'] * 100:.1f}%", "Expected volatility: the current 2m realized volatility is used as the forecast."),
        ("Position (t, $mln)", f"{r['pos_t']:,.2f}",
         "Current position: signal x inverse volatility x liquidity factor x asset-class weight x portfolio volatility scaling."),
        ("Position (t-2w, $mln)", f"{r['pos_t2w']:,.2f}", "Past position, observed 2 weeks ago."),
        ("Exp. Pos. (t+2w, $mln)", f"{r['exp_pos']:,.2f}", "Expected position, using the expected signal and volatility."),
        ("Max Abs Pos Last 10y", f"{max10y_mn:,.2f}", "Maximum absolute position over the last 10 years, $mln (approximate)."),
        ("Position (t, %ADV)", f"{r['pos_adv_t']:.2f}", "Current position divided by ADV."),
        ("Position (t-2w, %ADV)", f"{r['pos_adv_t2w']:.2f}", "Past position divided by ADV."),
        ("Exp. Pos (t+2w, %ADV)", f"{r['exp_pos_adv']:.2f}", "Expected position divided by ADV."),
        ("Recent Flows (t-2w, t, %ADV)", f"{r['recent_flow_adv']:.2f}",
         "Flows over the last two weeks: current minus past position, in %ADV."),
        ("Expected Flows (t, t+2w, %ADV)", f"{r['exp_flow_adv']:.2f}",
         "Expected flows for the next two weeks: expected minus current position, in %ADV."),
        ("Expected Flows, From Signal Chg", f"{r['exp_flow_sig']:.2f}", "Part of the expected flows due to the expected change in signal."),
        ("Expected Flows, From Vol Chg", f"{r['exp_flow_vol']:.2f}", "Part of the expected flows due to the expected change in volatility."),
        ("Max Abs Pos Last 10y %ADV", f"{max10y_mn / adv_mn * 100:.2f}", "Maximum absolute position over the last 10 years, in %ADV (approximate)."),
        ("ADV ($bln)", f"{r['adv_bn']:,.1f}", "Average daily traded volume."),
    ]
    rows = "".join(f"<tr><td class='metric'>{m}</td><td class='val'>{v}</td><td class='desc'>{d}</td></tr>"
                   for m, v, d in items)
    return (f"<table class='refresher'><thead><tr><th>Name</th><th>{name}</th><th>Description</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>")


def part1_table(s):
    h = ("<tr><th>Name</th><th>Sector</th><th>Signal (t)</th><th>Signal (t-2w)</th><th>Exp. Signal (t+2w)</th>"
         "<th>Vol (t)</th><th>Vol (t-2w)</th><th>Exp. Vol</th>"
         "<th>Position (t) $mn</th><th>Position (t-2w) $mn</th><th>Exp. Position $mn</th></tr>")
    rows = "".join(
        f"<tr><td class='metric'>{n}</td><td class='txt'>{r['sector']}</td>"
        + _td(r["sig_t"]) + _td(r["sig_t2w"]) + _td(r["exp_sig"])
        + _td(r["vol_t"], pct=True, signed=False) + _td(r["vol_t2w"], pct=True, signed=False)
        + _td(r["exp_vol"], pct=True, signed=False)
        + _td(r["pos_t"], 0) + _td(r["pos_t2w"], 0) + _td(r["exp_pos"], 0) + "</tr>"
        for n, r in s.iterrows())
    return f"<table class='data'><thead>{h}</thead><tbody>{rows}</tbody></table>"


def part2_table(s):
    h = ("<tr><th>Name</th><th>Position (t) %ADV</th><th>Position (t-2w) %ADV</th><th>Exp. Position %ADV</th>"
         "<th>Recent flows %ADV</th><th>Exp. flows %ADV</th><th>of which signal</th><th>of which vol</th>"
         "<th>ADV $bn</th></tr>")
    rows = "".join(
        f"<tr><td class='metric'>{n}</td>"
        + _td(r["pos_adv_t"], 1) + _td(r["pos_adv_t2w"], 1) + _td(r["exp_pos_adv"], 1)
        + _td(r["recent_flow_adv"], 1) + _td(r["exp_flow_adv"], 1)
        + _td(r["exp_flow_sig"], 1) + _td(r["exp_flow_vol"], 1)
        + _td(r["adv_bn"], 2, signed=False) + "</tr>"
        for n, r in s.iterrows())
    return f"<table class='data'><thead>{h}</thead><tbody>{rows}</tbody></table>"


# --------------------------------------------------------- market detail ----
MD_JS = """
const MD_FONT = {family: "%(font)s", color: "%(navy)s", size: 12};
const MD_CFG = {displaylogo: false, responsive: true};
const MD_COLORS = {up2: "%(navy)s", down2: "%(short)s", trend: "#c9a227", side2x: "%(slate)s",
                   mc_top: "#5b8c5a", mc_bot: "#8064a2"};
const MD_DASH = {up2: "solid", down2: "solid", trend: "solid", side2x: "dash",
                 mc_top: "dot", mc_bot: "dot"};
const mdBase = (h, extra) => Object.assign({height: h, font: MD_FONT, paper_bgcolor: "white",
  plot_bgcolor: "white", margin: {l: 70, r: 70, t: 40, b: 40}, hovermode: "x unified",
  legend: {orientation: "h", y: 1.02, yanchor: "bottom", x: 0.5, xanchor: "center"}}, extra || {});
const mdAxis = (extra) => Object.assign({gridcolor: "%(grid)s", zerolinecolor: "%(slate)s"}, extra || {});
const fmt = (v, d) => v.toLocaleString("en-US", {minimumFractionDigits: d, maximumFractionDigits: d});
const pct = v => (v >= 0 ? "+" : "") + fmt(100 * v, 1) + "%%";
const WEEKENDS = [{bounds: ["sat", "mon"]}];
const MD_LEGEND_BELOW = {orientation: "h", y: -0.2, yanchor: "top", x: 0.5, xanchor: "center"};

function mdDraw(key) {
  const m = MD[key], today = m.lead.d[m.lead.d.length - 1];
  const fx = [today].concat(m.fwd_d), keys = Object.keys(MD_LABELS);
  document.getElementById("md_meta").textContent = m.name + " \\u00b7 held contract " + m.contract +
    " \\u00b7 price " + fmt(m.now_px, 2) + " \\u00b7 position $" + fmt(m.now_pos, 0) + "mn (" +
    fmt(100 * m.now_pos / m.adv_mn, 1) + "%% ADV) \\u00b7 Exp. Vol " + fmt(100 * m.exp_vol, 1) + "%%";

  // 1. forward scenarios: price panel on top, position panel below, shared date axis
  const tr = [
    {x: m.lead.d, y: m.lead.px, name: "Price history", line: {color: "%(navy)s", width: 2},
     legendgroup: "hist", hovertemplate: "%%{y:,.2f}"},
    {x: m.lead.d, y: m.lead.pos, name: "Position history ($mn)", yaxis: "y2",
     line: {color: "#7f7f7f", width: 2}, legendgroup: "hist", hovertemplate: "$%%{y:,.0f}mn"},
    {x: m.lead.d, y: m.lead.px, name: "Price (right axis)", yaxis: "y3", showlegend: false,
     line: {color: "%(slate)s", width: 1.5, dash: "dot"}, hovertemplate: "%%{y:,.2f}"}];
  keys.forEach(k => {
    const s = m.scen[k], c = {color: MD_COLORS[k], width: 2.5, dash: MD_DASH[k]};
    tr.push({x: fx, y: [m.now_px].concat(s.px), name: MD_LABELS[k], mode: "lines", line: c,
             legendgroup: k, hovertemplate: "%%{y:,.2f}"});
    tr.push({x: fx, y: [m.now_pos].concat(s.pos), name: MD_LABELS[k], yaxis: "y2", mode: "lines", line: c,
             legendgroup: k, showlegend: false, hovertemplate: "$%%{y:,.0f}mn"});
  });
  const shade = (yref) => ({type: "rect", xref: "x", yref: yref, x0: m.lead.d[0], x1: today, y0: 0, y1: 1,
    fillcolor: "#9e9e9e", opacity: 0.12, line: {width: 0}, layer: "below"});
  const vline = (yref) => ({type: "line", xref: "x", yref: yref, x0: today, x1: today, y0: 0, y1: 1,
    line: {color: "%(slate)s", width: 1, dash: "dot"}});
  const lbl = (x, text, color) => ({x: x, xref: "x", y: 0.5, yref: "paper", text: text,
    showarrow: false, font: {size: 14, color: color}, yanchor: "middle"});
  const mid = m.lead.d[Math.floor(m.lead.d.length / 2)], fmid = m.fwd_d[Math.floor(m.fwd_d.length / 2)];
  Plotly.newPlot("md_proj", tr, mdBase(640, {
    title: {text: m.name + ": 2-week conditional projections", x: 0.02, font: {size: 14}},
    xaxis: mdAxis({anchor: "y2", rangebreaks: WEEKENDS}),
    yaxis: mdAxis({domain: [0.55, 1], title: {text: "price"}}),
    yaxis2: mdAxis({domain: [0, 0.45], title: {text: "CTA position, $mn"}}),
    yaxis3: {overlaying: "y2", side: "right", showgrid: false, tickmode: "auto", nticks: 6,
             title: {text: "price (dotted)"}, tickfont: {color: "%(slate)s"}},
    shapes: [shade("y domain"), shade("y2 domain"), vline("y domain"), vline("y2 domain")],
    annotations: [lbl(mid, "Realized", "#7f7f7f"), lbl(fmid, "Conditional expected", "%(navy)s")]}),
    MD_CFG);

  // scenario summary at t+2w
  const rows = keys.map(k => {
    const s = m.scen[k], p = s.pos[s.pos.length - 1], f = p - m.now_pos;
    const fa = s.pos_mean[s.pos_mean.length - 1] - m.now_pos;
    const cls = v => v > 0 ? "pos" : (v < 0 ? "neg" : "");
    const td = (v, txt) => "<td class='" + cls(v) + "'>" + txt + "</td>";
    return "<tr><td class='metric'>" + MD_LABELS[k] + "</td><td>" + fmt(s.px[s.px.length - 1], 2) + "</td>" +
      td(s.move, pct(s.move)) + td(p, fmt(p, 0)) + td(f, fmt(f, 0)) + td(f, fmt(100 * f / m.adv_mn, 1)) +
      td(fa, fmt(fa, 0)) + td(fa, fmt(100 * fa / m.adv_mn, 1)) + "</tr>";
  }).join("");
  document.getElementById("md_table").innerHTML = "<table class='data'><thead><tr><th>Scenario</th>" +
    "<th>Price (t+2w)</th><th>Price move</th><th>Position (t+2w) $mn</th><th>Flow $mn</th>" +
    "<th>Flow %%ADV</th><th>Flow, 400-path avg $mn</th><th>Flow, 400-path avg %%ADV</th></tr></thead><tbody>" +
    rows + "</tbody></table>";

  // 2. price and exposure, 1y
  Plotly.newPlot("md_y1", [
    {x: m.y1.d, y: m.y1.px, name: "Price (roll-adjusted)", line: {color: "%(navy)s"}, hovertemplate: "%%{y:,.2f}"},
    {x: m.y1.d, y: m.y1.sig, name: "Signal", yaxis: "y2", line: {color: "%(slate)s", width: 1},
     fill: "tozeroy", fillcolor: "rgba(96,128,152,0.25)", hovertemplate: "%%{y:.2f}"}],
    mdBase(400, {title: {text: m.name + ": price and momentum signal (1y)", x: 0.02, font: {size: 14}},
      legend: MD_LEGEND_BELOW, margin: {l: 60, r: 60, t: 40, b: 70},
      xaxis: mdAxis({rangebreaks: WEEKENDS}), yaxis: mdAxis({title: {text: "price"}}),
      yaxis2: {title: {text: "signal"}, overlaying: "y", side: "right", range: [-1.05, 1.05],
               tickmode: "array", tickvals: [-1, -0.5, 0, 0.5, 1], zeroline: true,
               zerolinecolor: "%(slate)s", showgrid: false}}), MD_CFG);

  // 3. ladder: position if tomorrow closes at...
  Plotly.newPlot("md_lad", [
    {x: m.lad.px, y: m.lad.pos, name: "CTA position $mn", line: {color: "%(navy)s", width: 3},
     hovertemplate: "close %%{x:,.2f}<br>$%%{y:,.0f}mn<extra></extra>"},
    {x: [m.now_px], y: [m.now_pos], mode: "markers", name: "today's position",
     marker: {size: 11, color: "%(short)s"}, hovertemplate: "today %%{x:,.2f}<br>$%%{y:,.0f}mn<extra></extra>"}],
    mdBase(400, {title: {text: "Expected position vs. next day close", x: 0.02, font: {size: 14}},
      legend: MD_LEGEND_BELOW, margin: {l: 60, r: 30, t: 40, b: 70},
      hovermode: "closest", xaxis: mdAxis({title: {text: "tomorrow's close"}}),
      yaxis: mdAxis({title: {text: "CTA position, $mn"}})}), MD_CFG);
}
document.getElementById("md_sel").addEventListener("change", e => mdDraw(e.target.value));
mdDraw(document.getElementById("md_sel").value);
""" % {"font": FONT, "navy": NAVY, "short": SHORT, "slate": SLATE, "meta": META, "grid": GRID}


TOC_CSS = f"""
.toc-title {{ margin-top: 24px; }}
.toc {{ columns: 2; background: white; border: 1px solid {GRID}; margin: 0; padding: 14px 18px 14px 40px;
       font-size: 13px; }}
.toc li {{ margin: 3px 0; }}
.toc a {{ color: {NAVY}; text-decoration: none; }}
.toc a:hover {{ text-decoration: underline; }}
.walk-footnote {{ background: white; border: 1px solid {GRID}; border-left: 4px solid {SLATE};
                  margin: 28px 0 0; padding: 10px 14px; font-size: 12px; color: {SLATE};
                  line-height: 1.45; }}
.walk-footnote b {{ color: {NAVY}; }}
.arrow-bar {{ text-align: right; padding: 2px 24px 4px 0; }}
.arrow-toggle {{ display: inline-block; font-size: 12px; color: {NAVY}; background: white;
                 border: 1px solid {SLATE}; border-radius: 3px; padding: 3px 8px;
                 cursor: pointer; user-select: none; }}
.arrow-toggle input {{ margin: 0 4px 0 0; vertical-align: -2px; cursor: pointer; }}
.grad-arrows.no-arrows .annotation-arrow-g {{ display: none; }}
.walk-methods {{ background: white; border: 1px solid {GRID}; margin: 0; padding: 10px 18px 10px 40px;
                 font-size: 13px; color: #33475b; line-height: 1.45; }}
.walk-methods li {{ margin: 5px 0; }}
.walk-methods b {{ color: {NAVY}; }}
.walk-methods .walk-check {{ margin: 0 7px 0 0; vertical-align: -2px; cursor: pointer; }}
.walk-methods-note {{ font-size: 12px; color: {SLATE}; margin: 6px 0 0 16px; }}
html {{ scroll-behavior: smooth; }}
"""

MD_CSS = f"""
.md-controls {{ margin: 0 0 10px; font-size: 13px; }}
.md-controls select {{ font-family: inherit; font-size: 13px; color: {NAVY}; padding: 3px 6px;
                       border: 1px solid {SLATE}; border-radius: 3px; }}
.md-meta {{ color: {SLATE}; margin-left: 14px; }}
.md-table {{ margin: 10px 0; }}
.md-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
"""


def build_md(shown, asof, S) -> dict:
    """detail.market_detail for every shown market, with display names."""
    md = {}
    for name in shown.index:
        d = detail.market_detail(name, asof, shown.loc[name], S)
        d["name"] = DISPLAY_NAMES.get(name, name) + ("*" if name in DERIVED_NAMES else "")
        md[name] = d
    return md


def scenario_frames(md, shown, order, S) -> dict:
    """Per forward walk: expected signal, position and flows at t+2w ({label: DataFrame}).

    400-path averages; markets ordered like the report tables. Flows are decomposed with
    the same midpoint formula as the model; the small cross-term between the formula
    (mean signal / mean vol) and the mean path position is allocated proportionally,
    so the parts sum exactly to the flow shown on the other charts.
    """
    out = {}
    for k, lbl in detail.SCENARIOS.items():
        rows = []
        for n in order:
            r, m = shown.loc[n], md[n]
            sc, adv, K = m["scen"][k], m["adv_mn"], r["liquidity"] * S
            pos_adv = 100 * sc["pos_mean"][-1] / adv
            flow = pos_adv - r["pos_adv_t"]
            fs = 100 * (sc["sig"] - r["sig_t"]) * 0.5 * (1 / r["vol_t"] + 1 / sc["vol"]) * K / adv
            fv = 100 * 0.5 * (r["sig_t"] + sc["sig"]) * (1 / sc["vol"] - 1 / r["vol_t"]) * K / adv
            res, w = flow - fs - fv, abs(fs) + abs(fv)
            fs += res * (abs(fs) / w if w > 1e-9 else 0.5)
            fv += res * (abs(fv) / w if w > 1e-9 else 0.5)
            rows.append({"exp_sig": round(sc["sig"], 3), "exp_pos_adv": round(pos_adv, 2),
                         "exp_flow_adv": round(flow, 2),
                         "exp_flow_sig": round(fs, 2), "exp_flow_vol": round(fv, 2)})
        out[lbl] = pd.DataFrame(rows, index=order)
    return out


MC_LABEL = "Exp. (t+2w, MC)"


def _scen_menu(fig, options, trace_idx, extra_layout=None):
    """Dropdown that restyles `trace_idx` with each option's data ({label: restyle dict})."""
    method = "update" if extra_layout else "restyle"
    buttons = []
    for lbl, data in options.items():
        args = [data] + ([extra_layout[lbl]] if extra_layout else []) + [trace_idx]
        buttons.append(dict(label=lbl, method=method, args=args))
    fig.update_layout(updatemenus=[dict(
        buttons=buttons, active=0, x=0, xanchor="left", y=1.005, yanchor="bottom",
        bgcolor="white", bordercolor=SLATE, font=dict(size=12, color=NAVY))])


def market_detail_section(md, shown) -> str:
    """Dropdown plus per-market charts; data for every shown market is embedded as JSON."""
    groups = {}
    for name in shown.index:
        groups.setdefault(shown.loc[name, "sector"], []).append(name)
    pref = ["Ags", "Livestock", "Energy"]  # dropdown order; metals (if shown) follow
    order = [sec for sec in dict.fromkeys(pref + list(SECTOR_COLORS)) if sec in groups]
    opts = "".join(
        f"<optgroup label='{sec}'>" + "".join(
            f"<option value='{n}'{' selected' if n == REFERENCE_MARKET else ''}>{md[n]['name']}</option>"
            for n in sorted(groups[sec], key=lambda n: md[n]["name"])) + "</optgroup>"
        for sec in order)
    payload = json.dumps(md, separators=(",", ":"))
    labels = json.dumps(detail.SCENARIOS, ensure_ascii=False)
    return (f"<style>{MD_CSS}</style><div class='md-controls'><label for='md_sel'>Market:</label> <select id='md_sel'>{opts}</select>"
            f" <span id='md_meta' class='md-meta'></span></div>"
            f"<div class='plot'><div id='md_proj'></div></div><div id='md_table' class='md-table'></div>"
            f"<div class='md-row'><div class='plot'><div id='md_y1'></div></div>"
            f"<div class='plot'><div id='md_lad'></div></div></div>"
            f"<script>const MD = {payload};\nconst MD_LABELS = {labels};{MD_JS}</script>")


WALK_FOOTNOTE = ("<div class='walk-footnote'><b>Forward-walk methodology.</b> Walks use the same 10-session "
                 "horizon as the model's t+2w forecast. Up 2&sigma; and Down 2&sigma; are Brownian bridges "
                 "that finish &plusmn;2 two-week standard deviations from today's price, using daily "
                 "sd = Exp. Vol / &radic;260. Trend continuation finishes at the cumulative move implied by "
                 "the last 21 sessions' average daily log return. Sideways, 2x vol finishes "
                 "unchanged, but uses twice the daily sd. MC top / bottom 25% keep the top / bottom quartile "
                 "(400 of 1,600) of UBS Standard Method paths ranked by price at t+2w. Along every simulated "
                 "path, the momentum signal and "
                 "3m realised vol are recomputed each session; liquidity factor, portfolio scaling and ADV are "
                 "held at today's values. Chart dropdowns use 400-path average terminal signal/position/flow "
                 "values. The Market detail panel shows one representative random walk path per scenario, "
                 "chosen because it is the simulation whose positions stayed closest to the 400-path average. "
                 "I couldn't think of another logical way to select it. For anyone who ever reads this report, "
                 "let me know if you think of a better idea.</div>")

def _wcb(label) -> str:
    """Checkbox that includes / excludes a walk from every chart's selector (WALK_JS)."""
    safe = label.encode("ascii", "xmlcharrefreplace").decode()  # entity-escape sigma etc.
    return (f'<input type="checkbox" class="walk-check" data-walk="{safe}" checked '
            'title="Include in the chart selectors">')


_SC = detail.SCENARIOS
WALK_METHODS = (
    "<h2 class='toc-title'>Forward walk methods</h2><ul class='walk-methods'>"
    f"<li>{_wcb(MC_LABEL)}<b>{MC_LABEL}:</b> UBS Standard Method. 2,000 paths of 10 daily log returns, daily sd "
    "1.55 &times; Exp. Vol / &radic;260, drift &minus;&sigma;<sup>2</sup>/2; no trend is assumed.</li>"
    f"<li>{_wcb(_SC['up2'])}<b>Up 2&sigma;:</b> Brownian bridge that finishes +2 two-week standard deviations above today "
    "(+2 &times; Exp. Vol &times; &radic;(10/260)), daily sd Exp. Vol / &radic;260.</li>"
    f"<li>{_wcb(_SC['down2'])}<b>Down 2&sigma;:</b> the same bridge, finishing &minus;2 two-week standard deviations below "
    "today.</li>"
    f"<li>{_wcb(_SC['trend'])}<b>Trend continuation:</b> bridge that finishes where the last {detail.TREND_WINDOW} sessions' "
    "average daily log return, carried forward 10 sessions, would result; daily sd "
    "Exp. Vol / &radic;260.</li>"
    f"<li>{_wcb(_SC['side2x'])}<b>Sideways, 2x vol:</b> bridge that finishes unchanged from today, with the daily sd doubled "
    "(2 &times; Exp. Vol / &radic;260).</li>"
    f"<li>{_wcb(_SC['mc_top'])}<b>MC top 25%:</b> UBS Standard Method paths ({4 * detail.N_PATHS} of them), keeping only the top "
    "25% by price at t+2w.</li>"
    f"<li>{_wcb(_SC['mc_bot'])}<b>MC bottom 25%:</b> the same paths, keeping only the bottom 25%.</li></ul>"
    f"<div class='walk-methods-note'>Each forward walk simulates {detail.N_PATHS} antithetic paths; the "
    "bridge walks adjust random daily returns to end target, the MC quartiles keep the matching quarter of "
    "the UBS Standard Method paths. On every "
    "path the signal and 3m vol are recomputed each session; liquidity factor, portfolio scaling and ADV are "
    "held at today's values. Use the checkboxes to choose which walks appear in the chart selectors.</div>")


WALK_JS = """
(function () {
  // Checkboxes in "Forward walk methods" filter the buttons of every scenario dropdown.
  const boxes = () => [...document.querySelectorAll(".walk-check")];
  function graphs() {
    return [...document.querySelectorAll(".plotly-graph-div")].filter(
      gd => gd.layout && (gd.layout.updatemenus || []).length);
  }
  function init() {
    graphs().forEach(gd => { if (!gd._walkButtons) gd._walkButtons = gd.layout.updatemenus[0].buttons.slice(); });
  }
  function apply() {
    const on = new Set(boxes().filter(c => c.checked).map(c => c.dataset.walk));
    graphs().forEach(gd => {
      const menu = gd.layout.updatemenus[0];
      const cur = (menu.buttons[menu.active || 0] || menu.buttons[0]).label;
      const btns = gd._walkButtons.filter(b => on.has(b.label));
      let act = btns.findIndex(b => b.label === cur);
      const switched = act < 0;
      if (switched) act = 0;
      Plotly.relayout(gd, {"updatemenus[0].buttons": btns, "updatemenus[0].active": act});
      if (switched) {
        const b = btns[0];
        if (b.method === "update") Plotly.update(gd, b.args[0], b.args[1], b.args[2]);
        else Plotly.restyle(gd, b.args[0], b.args[1]);
      }
    });
  }
  boxes().forEach(cb => cb.addEventListener("change", () => {
    if (!boxes().some(c => c.checked)) { cb.checked = true; return; }  // keep at least one
    init();
    apply();
  }));
  window.addEventListener("load", init);
})();
"""


# ----------------------------------------------------------------- shell ----
CSS = f"""
body {{ font-family: 'Aptos', 'Segoe UI', Helvetica, Arial, sans-serif; margin: 0; padding: 0;
       background: {BG}; color: {NAVY}; }}
.header-bar {{ background: {NAVY}; color: white; padding: 18px 40px 14px; border-top: 4px solid {SLATE};
              display: flex; align-items: center; justify-content: space-between; gap: 24px; }}
.header-bar .header-text {{ flex: 1 1 auto; min-width: 0; }}
.header-bar h1 {{ margin: 0 0 4px; font-size: 22px; font-weight: 400; letter-spacing: 0.5px; }}
.header-bar .meta {{ color: {META}; font-size: 13px; margin: 0; }}
.header-bar .header-logo {{ height: 53.13px; width: auto; flex: 0 0 auto; }}
.content {{ margin: 0 40px 40px; }}
h2 {{ color: {NAVY}; margin-top: 40px; border-left: 4px solid {SLATE}; padding-left: 12px; font-weight: 400; }}
.note {{ font-size: 12px; color: {SLATE}; margin: -6px 0 10px 16px; }}
.footer {{ border-top: 1px solid #ddd; color: #999; font-size: 11px; padding: 10px 40px; margin-top: 40px; }}
table {{ border-collapse: collapse; font-size: 12px; width: 100%; background: white; }}
th {{ background: {NAVY}; color: white; padding: 6px 8px; font-weight: 500; text-align: right; }}
th:first-child {{ text-align: left; }}
td {{ padding: 4px 8px; border-bottom: 1px solid {GRID}; text-align: right; white-space: nowrap; }}
tr:nth-child(even) td {{ background: #f3f6f9; }}
td.metric {{ text-align: left; font-weight: 600; }}
td.txt {{ text-align: left; color: {SLATE}; }}
td.val {{ font-weight: 700; }}
td.desc {{ text-align: left; white-space: normal; color: #33475b; }}
table.refresher th:nth-child(3) {{ text-align: left; }}
td.pos {{ color: {NAVY}; }}
td.neg {{ color: {SHORT}; }}
.plot {{ background: white; border: 1px solid {GRID}; padding: 6px; }}
.plot > div {{ margin-left: auto; margin-right: auto; }}
"""


def _logo_tag() -> str:
    if not LOGO.exists():
        return ""
    b64 = base64.b64encode(LOGO.read_bytes()).decode()
    return f'<img class="header-logo" src="data:image/png;base64,{b64}" alt="Valent" />'


def build_html(snap, asof) -> str:
    """Report for a model.snapshot(); metals are hidden unless config include_metals is true.

    With config UBS_BASIC_CTA false the report also gets the Market detail section.
    """
    S = snap.attrs["scaling"]
    cfg = config.load()
    shown = snap if cfg["include_metals"] else snap.drop(index=list(config.METALS))
    s = shown.sort_values("sig_t", ascending=False)  # ranked by current signal, longs first
    md = None if cfg["UBS_BASIC_CTA"] else build_md(shown, asof, S)
    rename = lambda n: DISPLAY_NAMES.get(n, n) + ("*" if n in DERIVED_NAMES else "")  # noqa: E731
    scen = None
    if md is not None:
        scen = scenario_frames(md, shown, list(s.index), S)
        scen = {lbl: f.rename(index=rename) for lbl, f in scen.items()}
    s = s.rename(index=rename)
    derived_note = ("* Not covered by the UBS reports: roll timing, ADV and liquidity factor are derived."
                    if s.index.str.endswith("*").any() else "")
    scen_note = ("" if scen is None else
                 " Selector: switch the expected values between the Monte Carlo forecast and each forward"
                 " walk.")
    max10y = model.max_abs_position_10y(REFERENCE_MARKET, asof, S)
    date_str = pd.Timestamp(asof).strftime("%B %d, %Y")
    if date.today() > pd.Timestamp(asof).date():  # built on a later day: say so next to the as-of date
        date_str += f" &middot; run {date.today():%B %d, %Y}"
    chart = lambda html: f"<div class='plot'>{html}</div>"  # noqa: E731
    sections = [
        ("CTA momentum signals: today vs forecast",
         ("Current signal and its 2-week Monte Carlo forecast, all commodity markets." if scen is None else
          "Current signal and 2-week forecast.") + f" {derived_note}{scen_note}",
         chart(chart_signals_vs_forecast(s, scen))),
        ("Current positions and expected flows (% of ADV)",
         f"Current position and expected flows over the next 2 weeks, as % of average daily volume.{scen_note}",
         chart(chart_pos_flows(s, scen))),
    ]
    if scen is not None:
        sections.append((
            "Asymmetric setups: flows if price moves +2&sigma; vs &minus;2&sigma; (% of ADV)",
            "400-path average flows over the next 2 weeks for the Up 2&sigma; and Down 2&sigma; walks. "
            "Symmetric setups have equal bars.", chart(chart_asymmetry(s, scen))))
    sections += [
        ("Momentum signals: today vs expected change",
         ("Top-right: buy on momentum. Bottom-left: sell." if scen is None else "") + scen_note.rstrip(),
         chart(chart_signal_scatter(s, scen))),
        ("Momentum signals - ranked by current momentum signal",
         f"Bar: current signal. Circle: 2 weeks ago. Diamond: expected in 2 weeks.{scen_note}",
         chart(chart_signals_ranked(s, scen))),
        ("Current positions and expected flows (% of ADV) - ranked by current momentum signal",
         scen_note.strip(), chart(chart_pos_flows_ranked(s, scen))),
        ("Expected flows decomposition (% of ADV) - ranked by current momentum signal",
         "Expected flows split into the contributions of the expected signal change and the expected volatility"
         f" change.{scen_note}", chart(chart_flow_decomp(s, scen))),
        ("Positions as % of ADV - ranked by current momentum signal",
         f"Bar: current. Circle: 2 weeks ago. Diamond: expected in 2 weeks.{scen_note}",
         chart(chart_pos_adv_ranked(s, scen))),
        ("Model detailed output - Part 1 - ranked by current momentum signal", "", part1_table(s)),
        ("Model detailed output - Part 2 - ranked by current momentum signal", derived_note, part2_table(s)),
    ]
    definitions = ("Definitions", ("" if md is None else "Definition table directly from UBS reports. ")
                   + f"Reference market: {REFERENCE_MARKET}.",
                   refresher_table(s.loc[REFERENCE_MARKET], max10y, REFERENCE_MARKET))
    if md is None:  # basic report: definitions first, no table of contents
        sections.insert(0, definitions)
        body = "".join(
            f"<h2>{title}</h2>" + (f"<div class='note'>{note}</div>" if note else "") + content
            for title, note, content in sections)
    else:  # extended report: table of contents, Market detail first, definitions last
        sections.insert(0, ("Market detail", "", market_detail_section(md, shown)))
        sections.append(definitions)
        toc = "<style>" + TOC_CSS + "</style><h2 class='toc-title'>Table of Contents</h2><ol class='toc'>" + "".join(
            f"<li><a href='#sec{i}'>{t.replace(' - ranked by current momentum signal', ' (ranked)')}</a></li>"
            for i, (t, _, _) in enumerate(sections)) + "</ol>" + WALK_METHODS
        body = toc + "".join(
            f"<h2 id='sec{i}'>{title}</h2>" + (f"<div class='note'>{note}</div>" if note else "") + content
            for i, (title, note, content) in enumerate(sections)) + WALK_FOOTNOTE + \
            f"<script>{GRAD_JS}{WALK_JS}</script>"
    js = plotly_js()  # embedded so the file works offline
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{REPORT_TITLE}</title>
<script>{js}</script>
<style>{CSS}</style>
</head>
<body>
<div class="header-bar">
  <div class="header-text">
    <h1>{REPORT_TITLE}</h1>
    <p class="meta">{date_str} &middot; portfolio scaling S<sub>t</sub> = {S:.2f}</p>
  </div>
  {_logo_tag()}
</div>
<div class="content">
{body}
</div>
<div class="footer">Confidential - Internal Use Only</div>
</body>
</html>"""


def restate(asof) -> None:
    """Recalculate the stored dates that no longer match the model (store.dates_to_restate).

    Never raises: the day's report does not depend on it.
    """
    try:
        for d in store.dates_to_restate(asof):
            store.save_snapshot(model.snapshot(d), d)
            print(f"restated {d}")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: stored metrics not restated ({type(exc).__name__}: {exc})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", help="as-of date (default: latest common session)")
    ap.add_argument("--scaling", type=float, help="portfolio scale override")
    ap.add_argument("--out", default=str(ROOT / "reports" / "daily"))
    args = ap.parse_args()
    asof = pd.Timestamp(args.asof) if args.asof else min(cv.returns(i.name).index[-1] for i in UNIVERSE)
    snap = model.snapshot(asof, scaling=args.scaling)
    store.save_snapshot(snap, asof)  # every market, metals included
    html = build_html(snap, asof)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"cta_commodities_{asof:%Y-%m-%d}.html"
    f.write_text(html, encoding="utf-8")
    (out / "latest.html").write_text(html, encoding="utf-8")
    print(f"written {f}")
    if not args.asof and args.scaling is None:  # the daily run keeps the stored history current
        restate(asof)


if __name__ == "__main__":
    main()
