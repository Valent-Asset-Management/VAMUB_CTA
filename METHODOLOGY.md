# Methodology

Calculation methodology of the VAMUB_CTA model. The model replicates the commodity section of UBS's "CTAs' Positioning and Flows" (Q-Series). Everything was reverse-engineered from the published reports; no UBS code or data was used. This copy holds the calibrated parameters and runs from them; the calibration itself is not part of it.

Notation: `t` is the as-of session, `t−2w` is exactly 10 sessions earlier,
`t+2w` is 10 sessions ahead. All windows count trading sessions of the market
itself, not calendar days.

## 1. Universe and data

36 commodity futures markets in 5 sectors (energy 6, precious 4, industrial
metals 7 incl. 6 LME, ags 16, livestock 3), defined in `cta/universe.py`.
31 are the UBS-published markets; 5 are additions UBS does not cover (orange
juice JO, London cocoa QC, oats O, rough rice RR, white sugar QW), marked
`published=False` and shown with `*` in the report (see section 9).

Per market, Bloomberg supplies (`scripts/pull_bbg.py`): front and 2nd generic
prices, front-generic volume and open interest, the full contract chain with
last-trade and first-notice dates, daily prices of every delivery month the
model can hold, contract value per point and currency, the exchange holiday
calendar, and GBPUSD (for London cocoa's ADV). LME metals use the 3M forward
plus the 1st–3rd monthly generics.

## 2. Rolled returns

The model holds one futures contract at a time from the market's roll cycle
(`ROLL_CYCLE` in `cta/universe.py`, e.g. corn H/K/N/U/Z) and switches to the
next one `roll_days` sessions before that contract's **roll reference**:

```
roll reference = min(first notice date, last trade date)
switch session = roll reference − roll_days          (data/conventions.json)
r_t            = ln(F_t / F_{t−1})  of the contract held over (t−1, t]
```

Returns are always measured within one contract, so roll gaps never enter the
series. `roll_days` (0–30) was calibrated per market by matching UBS's
published 3m and 2m vols (median error ~0.1 vol point). LME metals hold the
1st monthly prompt and switch to the 2nd around the 3rd Wednesday.

A roll reference or LME switch day that lies after the last session is placed
by counting the sessions up to it: weekdays less the market's exchange holidays
(Bloomberg settlement calendar, `data/raw/holidays.csv`). A live run therefore
rolls on the session that a later recalculation shows. A contract's prices are
refreshed until they run through its roll reference, because with `roll_days`
0 it is held through that session.

The roll-adjusted price level used by the signal is `P_t = exp(Σ r)`, i.e. a
continuous, scale-free price index.

## 3. Momentum signal — Signal (t), Signal (t−2w)

Baz et al. (2015) structure, calibrated to 1,674 published signals
(`data/signal_params.json`). For three speed
pairs k = (8, 24), (16, 48), (32, 96):

```
x_k = EWMA(P, α = 1/n_fast) − EWMA(P, α = 1/n_slow)     trend at speed k
y_k = x_k / std_63(P)                                    scaled by 3m std of the price level
z_k = y_k / std_252(y_k)                                 normalised over 1y
s_k = R(z_k / 0.965),   R(z) = z / (1 + |z|^8)^(1/8)     smooth cap to [−1, +1]
Signal = (s_1 + s_2 + s_3) / 3
```

+1 = maximally long, −1 = maximally short. Freely fitted speed weights came out
equal. Signal (t−2w) is the same series 10 sessions earlier.

## 4. Volatility — Vol (t), Vol (t−2w), Exp. Vol (t+2w)

```
Vol(t)      = std(r over last 75 sessions) × √260        "3m" realized vol
Vol(t−2w)   = Vol 10 sessions earlier
Exp.Vol     = std(r over last 50 sessions) × √260        "2m" realized vol, used as the forecast
```

## 5. Positions — Position (t), (t−2w), Exp. Pos. (t+2w), $mn

```
K_i(t)        = L_i × S_t
Position(t)   = Signal(t)   / Vol(t)    × K_i
Position(t−2w)= Signal(t−2w)/ Vol(t−2w) × K_i
Exp.Pos(t+2w) = Exp.Signal  / Exp.Vol   × K_i
```

- `L_i`, liquidity factor: a power of 2 per market, from 1 (LME tin, lead,
  nickel) to 16 (crude, Brent, gold) → `data/liquidity.csv`.
- `S_t`, portfolio scaling: one common number per UBS report (~26 in 2024 to
  ~45 in late 2025) → `data/portfolio_scaling.csv`. Between reports it is
  interpolated linearly (only reports from 2024 on, the 2022 report used an
  older book size); after the latest report it is held flat.

Both were backed out of the published positions as
`K = Position × Vol / Signal`; the
L × S decomposition fits with a 0.25% median residual. All three positions
use today's `K`, so position changes reflect signal and vol only.

**Max Abs Pos Last 10y** = max over the last 10 years of |Signal / Vol(3m)|,
scaled at today's `K_i` (approximate: UBS's position history starts earlier).

## 6. ADV and %ADV

ADV ($bn) is a static, dated table (`data/adv.csv`), recovered exactly from
published Position / Position%ADV; each value applies from its report date
until the next update.

```
Position %ADV = 100 × Position($mn) / (ADV × 1000)
```

(same for t−2w and expected positions, all against the current ADV).

From the 9 Dec 2026 report UBS no longer prints the ADV column; the table
keeps its last values.

## 7. Flows, % of ADV

```
Recent flows (t−2w, t)    = Pos%ADV(t)       − Pos%ADV(t−2w)
Expected flows (t, t+2w)  = Exp.Pos%ADV(t+2w) − Pos%ADV(t)
```

Expected flows are split into a signal part and a vol part with a midpoint
decomposition, so the two parts add up exactly:

```
from signal change = (Exp.Signal − Signal) × ½(1/Vol + 1/Exp.Vol) × K / ADV × 100
from vol change    = ½(Signal + Exp.Signal) × (1/Exp.Vol − 1/Vol) × K / ADV × 100
```

## 8. Monte Carlo expected signal — Exp. Signal (t+2w)

The two-week signal forecast simulates future prices and re-runs the signal on
each path (`cta/model.py: expected_signal`, `cta/signal.py:
simulate_terminal_signal`):

1. **Paths.** 2,000 paths of 10 daily log returns (1,000 normal draws plus
   their mirror images, which cancels sampling noise in the mean).
2. **Size of moves.** daily sd `σ = 1.55 × Exp.Vol / √260`. The 1.55
   multiplier is calibrated: UBS's forecasts pull
   toward zero faster than a plain 2-week simulation at the 2m vol. Variants
   tested: 3m vs 2m vol, multipliers, horizons, fat-tailed (t4) shocks and
   bootstrapped historical returns; normal shocks at 1.55 × 2m vol fit best.
3. **Drift.** each daily log return has mean `−σ²/2`. This is not estimated:
   it makes the expected *price* equal today's price (E[e^r] = 1), because a
   futures price is already the market's expectation of the future price. The
   forecast therefore assumes no trend continuation or reversal; for a 50%-vol
   market the drift is ~−0.6% over the two weeks.
4. **Terminal signal.** each path is appended to the real price history and
   the full signal (section 3) is recomputed at t+2w — EWMAs, the 3m price std
   and the 1y normalisation all roll forward with the simulated prices.
5. **Exp. Signal** = mean of the 2,000 terminal signals.

The simulation's only inputs are the market's price history and Exp. Vol.
Its output feeds Exp. Pos. (section 5) and the expected flows (section 7).
Fit vs the published forecasts: mean abs error 0.038 (level), 0.034 (change).

## 9. Markets UBS does not publish

The five added markets use the same returns, signal, vol and Monte Carlo
engine. The three inputs UBS would otherwise reveal are derived:

- **ADV** = 1-year mean of front-month daily traded notional in USD (volume ×
  price × contract value per point, London cocoa converted with GBPUSD),
  evaluated at the same table dates as UBS's updates (Sep 2022, Jan 2025) →
  `data/adv_derived.csv`. On the 31 UBS markets this recipe matches the
  UBS-implied ADV with a median ratio of 1.00 (typical error ~20%).
  White sugar is scaled ×3.2, the median UBS / recipe ratio of raw Sugar and
  Robusta, which UBS consistently puts at ~3× their front-month volume.
- **Liquidity factor.** UBS's factors follow
  `log2(L) = 1.42 + 0.55 × log2(ADV_2022 $bn)` (roughly L ∝ √ADV; exact tier
  for 87% of UBS markets), rounded to a power of 2. Because √ADV oversizes very
  thin markets, L is capped (rounded down to a power of 2) so that
  `L / ADV_bn` stays within UBS's largest ratio among markets above the L
  floor (soybean oil, ~4.9). Result: London cocoa 1, white sugar 2, orange
  juice 1/4, rough rice 1/16, oats 1/32 → `data/liquidity_derived.csv`. Their
  typical positions are 22–39% of ADV, in line with UBS's markets.
- **Roll days** = median of analogous calibrated markets (London cocoa like
  Cocoa, white sugar like Sugar, orange juice like the US softs, oats and
  rough rice like the CBOT grains). A volume-crossover alternative was tested
  on the UBS markets and was no more accurate (3.0 vs 2.8 sessions error).

Their signals and vols are as reliable as the published markets'; their $mn
positions and %ADV cannot be validated against UBS.

## 10. As-of dates

Each UBS report's as-of date is its last close 1–2 sessions before
publication (`data/asof_dates.csv`, pinned by matching the three published
vol columns). The daily run
uses the latest session that every market has closed. For that session a
contract's published settlement replaces its last trade (Brent and gasoil
trade on after they settle). Each daily run also recalculates the stored
metrics of the previous as-of date, whose closes are final by then, and of any
date in the last 120 days whose `S_t` has changed.

## 11. Market detail and forward scenarios (`UBS_BASIC_CTA = false`)

An extension beyond the UBS framework (`cta/detail.py`), not calibrated to UBS.
Per market it shows six forward price scenarios over the 2-week horizon and
the CTA position along each:

```
σ_d        = Exp.Vol / √260                       daily sd
Up 2σ      price ends +2 σ_d √10 from today
Down 2σ    price ends −2 σ_d √10
Trend      price continues at the mean daily log return of the last 21 sessions
Sideways   price ends unchanged, daily sd 2 σ_d
MC top     top 25% of the UBS-standard MC paths by price at t+2w
MC bottom  bottom 25% of the same paths
```

The first four scenarios simulate 400 antithetic Brownian bridges: random
daily returns at the scenario's sd, pinned so every path ends exactly at its
target. The noise keeps realised vol realistic; a straight-line path would
have no daily variance and shrink Vol(3m), inflating positions. The MC
quartile scenarios instead draw 1,600 paths exactly like the Monte Carlo
forecast (section 8: 1.55 × vol, drift −σ²/2) and keep the 400 in the top or
bottom quartile of terminal price. On every path, every session, the signal
(section 3) and Vol(3m) are recomputed with the path's returns appended, and
Position = Signal / Vol × K with today's `K` and ADV.

The chart shows one representative path per scenario: the bridge scenarios
share the same random draw (so they differ only by their target and vol),
chosen as the draw whose positions stay closest to the 400-path average
across those scenarios; each MC quartile uses its own draw closest to the
quartile average. The table gives that path's flows and the 400-path average
flows. (The 400-path average price path of a bridge scenario would be a
straight line in log price, because the antithetic noise cancels exactly.)

The section also has a 1-year price and signal chart and a ladder: the position
if tomorrow's close is today's price × exp(k σ_d) for k from −3 to +3. Prices
are the roll-adjusted series rebased to today's close of the held contract.

The same six walks (plus the Monte Carlo forecast) drive the selectors on the
signal, flow and position charts. The report lists each method under the table
of contents (`WALK_METHODS` in `scripts/daily_report.py`) and ends with a
methodology footnote (`WALK_FOOTNOTE`).

## 12. Portfolio scale after the last report

`S_t` comes from the UBS reports. This copy does not ingest them, so `S_t`
stays at the value of the 9 Dec 2026 report (37.85, as-of 7 Dec 2026) on every
later date. Signals, vols and the Monte Carlo forecast do not depend on it;
$mn positions, %ADV and flows scale with it. To change it, add a
row to `data/portfolio_scaling.csv` and its as-of date to
`data/asof_dates.csv`; the next daily run recalculates the stored metrics of
the dates it moves.
