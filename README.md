# VAMUB_CTA

UBS-like CTA positioning model for 36 commodity futures markets. Runs from the calibrated parameters in `data/`; everything it reads and writes stays in this folder.

## Scripts

`scripts/daily_run.ps1` (Bloomberg refresh, report), using the `vamub_cta_venv` venv in this folder. If the Bloomberg refresh fails, the report is built from cached data.

| Script | Purpose |
|---|---|
| `scripts/daily_run.ps1` | Daily run: `pull_bbg.py --refresh`, `daily_report.py` |
| `run_model.bat` | Same run on demand, then opens the report; `--cached` (no refresh), `--no-open` |
| `scripts/pull_bbg.py` | Refreshes the Bloomberg cache in `data/raw/`; `--refresh`; `--names A B` for selected markets |
| `scripts/pull_full_contracts.py` | Full-life contract histories; called by `pull_bbg.py` |
| `scripts/daily_report.py` | Builds the HTML report and stores the run in `data/metrics.db`; `--asof D`, `--scaling S`, `--out FOLDER` |
| `scripts/backfill_metrics.py` | Re-runs the model for past sessions (`--days N`) |
| `scripts/run_report.py` | CSV/text version of the Part 1/2 tables for a date (`--asof D`) |

`cta/`: `universe.py` (markets), `bbg.py` (Bloomberg wrapper), `data.py` (rolled series, ADV), `conventions.py` (calibrated conventions), `signal.py` (signal and Monte Carlo), `model.py` (`snapshot(asof)`), `detail.py` (market detail scenarios and ladder), `store.py` (metrics store), `db.py` (CSV tables), `config.py` (settings).

## Inputs

- Bloomberg (blpapi): generic prices, volume and open interest, contract chains, delivery-month prices, expiry dates, holiday calendars, FX; cached in `data/raw/` and updated by each run
- Model tables: `data/liquidity.csv`, `data/liquidity_derived.csv`, `data/adv.csv`, `data/adv_derived.csv`, `data/portfolio_scaling.csv`, `data/asof_dates.csv`
- Parameters: `data/conventions.json`, `data/signal_params.json`, `data/mc_params.json`

## Method

Rolled returns per market, a three-speed momentum signal, 3m and 2m realized vols, positions sized by liquidity factor and portfolio scaling, ADV-based flow, and a Monte Carlo forecast of the signal two weeks ahead. Full methodology: [METHODOLOGY.md](METHODOLOGY.md).

## Output

- HTML report: `reports/daily/cta_commodities_<yyyy-mm-dd>.html` and `reports/daily/latest.html`
- Run metrics: `data/metrics.db` (SQLite; tables `metrics` and `runs`, one set of rows per as-of date)
- Rolled series cache: `data/cache/`
- Logs: `logs/daily_<yyyy-mm-dd>.log`

## Config

| Setting | Value | Meaning |
|---|---|---|
| `include_metals` (`config.json`) | `false` | `false` hides LME metals, COMEX copper and precious metals in the report; their metrics are still stored |
| `UBS_BASIC_CTA` (`config.json`) | `false` | `true`: basic UBS replication report. `false`: adds the table of contents, forward-walk methods and selectors, the market detail section and the walk methodology footnote (METHODOLOGY.md section 11) |

## Running

```powershell
.\run_model.bat
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\daily_run.ps1
.\vamub_cta_venv\Scripts\python.exe .\scripts\daily_report.py --asof 2026-12-10
```

To schedule it, point a Windows Task Scheduler task at `scripts\daily_run.ps1` after the markets settle (17:00 New York or later).

## Dependencies

```powershell
python -m venv vamub_cta_venv
.\vamub_cta_venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

- Python 3.11
- Packages: `requirements.txt`
- Bloomberg Terminal, running and logged in (blpapi)

## Version

1.0.0
