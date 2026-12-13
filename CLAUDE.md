# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Python 3.11 (`C:\Program Files\Python311`). Packages live in the user site-packages, so never run `python -I`. `.venv\Scripts\python.exe` (also 3.11) works too.

- Minute model: `python psx_minute.py` (no arguments; the user wants no CLI args). It asks for a folder or .csv (Enter = `data/kse100_1min_all.csv`), then a menu: 1) Train (saves `models/psx_minute.joblib`, writes the Power BI CSVs to `data/dashboard/`), 2) Predict, 3) Model info, 4) Change data, 0) Exit. Training on the full year takes several minutes and ~4-5 GB RAM.
- Retrain non-interactively: `printf '\n1\n\n0\n' | python psx_minute.py`
- Live / replay for one share: `python psx_live.py` (no arguments; asks for a symbol, Live mode if the market is open, otherwise offers Replay of a past day).
- Self-checks (no pytest): `python test_psx_minute.py` (8 tests) and `python test_psx_live.py` (4 tests), all on fake data. One test: `python -c "import test_psx_live as t; t.test_read_bot_files()"`
- Notebook: `PSX_Minute_Predictor.ipynb` is written in the style of the user's course notebooks (Lectures 1-7: "# Import Statements", "**Challenge**:" cells, inline pandas/matplotlib/seaborn/plotly, `LinearRegression` with `X = pd.DataFrame(df, columns=[...])`). It is self-contained (does not import `psx_minute.py`) and reads `data/kse100_1min_all.csv`. Run it: `python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 PSX_Minute_Predictor.ipynb`. Do not use `python -m jupyter nbconvert`; it picks Python 3.12 and the kernel dies. The kernel is `psx-py311`. It uses the same index-weighted market features as the script and gives the same metrics.
- No lint or format config exists.

## Architecture

The old daily model (`psx_daily.py`) has been removed. `psx_minute.py` is the pipeline; `psx_live.py` runs it on one share minute by minute.

**`psx_minute.py`**: `load_minute` → `clean` → `make_features` → `train` → `predict_next`.
- Input: `data/kse100_1min/` (one `<SYMBOL>_1m.csv` per share, ~1 year from 2025-10-20, columns `symbol,datetime,open,high,low,close,volume`, times with `+05:00`) or `data/kse100_1min_all.csv` (the same rows in one file; keep it outside the folder or a folder load counts it twice). `data/_kse100_members.csv` (index members, company names, `weight_pct`) is read by `load_weights()` and by `psx_live.py` at startup.
- `clean` keeps regular sessions only, using the dated PSX timetable in `sessions_for()` (Ramadan 2026, Friday change on 2026-07-01) and fills every market minute from a share's first trade of the session with the last price and volume 0 (`traded` = False). For a day still trading it fills only up to the latest minute in the data.
- Features: `FEATURES` list. `mkt_ret_1` / `mkt_ret_5` are the index-weighted mean of all shares' `ret_1` / `ret_5` (weights = `weight_pct`, renormalised over the shares present that minute; `weighted_market()`). Fake test symbols are not in the members file, so they get equal weights. `make_features(df, market=...)` takes them from an index price series instead (used by live).
- Target: return to the next clock minute's close, blank at a session end. Moves over 5% (`MAX_MIN_MOVE`) are not used as targets. `test_no_lookahead` enforces no look-ahead; any feature change must keep it passing.
- Split: the last 20% of trading days (`TEST_FRAC`) are the test, never shuffled. Models: Naive (zero return), LinearRegression, HistGradientBoosting; best MAE is refit on all data and saved to `models/psx_minute.joblib` (dict with `model`, `name`, `features`, `metrics`, periods, `source`). `models/psx_minute_simplemean.joblib` is the earlier model with simple-mean market features.
- Power BI: `minute_metrics.csv`, `minute_metrics_by_day.csv`, `minute_test_predictions.csv` (last test day only), `next_minute.csv` in `data/dashboard/` (section 6 of `docs/POWERBI_DAILY_GUIDE.md`).

**`psx_live.py`** (reads files only, no network code):
- Live: reads `data/live/<SYMBOL>_1m.csv` and `data/live/KSE100_1m.csv`, written by the user's own bot (Node.js + Playwright, in `bot/`; do not edit it unless asked). Same format as the training files; one row per completed minute; a last line without a newline is ignored; KSE-100 volume may be 0.
- `build_features()` is the one shared feature builder for Live and Replay: cleans share + index together and calls `make_features(..., market=index)`.
- `Tracker.step()` handles one minute: waiting for bot data / warming up (first 30 minutes of today) / stale (index missing one of the last 5 minutes, or no share bar for 10 minutes) / predict. It scores each prediction when the next minute arrives (model MAE vs naive, direction hit rate on moved minutes) and appends to `data/predictions/live_<SYMBOL>_<YYYY-MM-DD>.csv`.
- Replay: a past day of the share from `data/kse100_1min_all.csv` (`load_symbol`), with the index rebuilt from all shares (`rebuild_index`), played at the speed the user picks (`ask_speed`, default 1 second per minute) using only bars up to each minute. The chart overlays the predicted price line on the actual price.
- Chart: matplotlib, three panels (price with predictions, KSE-100, volume).

## Results (test set: last 56 days, 2026-09-23 to 2026-12-11)

| Model | MAE % | RMSE % | Direction |
|---|---|---|---|
| Naive | 0.0643 | 0.1915 | n/a |
| Linear Regression | 0.0716 | 0.1900 | 57.7% |
| Gradient Boosting (saved) | 0.0688 | 0.1890 | 62.5% |

Weighted market features changed almost nothing versus the simple mean (0.0687 / 0.1891 / 62.6% for Gradient Boosting). Naive wins on MAE; direction accuracy is mostly bid-ask bounce. Report these as findings, not bugs.

## Files and housekeeping

- `bot/` is the user's own KSE-100 candle bot (moved here from Downloads on 2026-12-14): `kse100_bot.js`, `package.json`, `node_modules/`, `browser-profile/` (psxterminal sign-in), `output/` (its CSVs and `log.txt`), `run_daily.bat`. All its paths are relative to `bot/`. Run: `cd bot` then `npm start`. It does not yet write `data/live/`.

- `docs/` holds the user's reports (`Long Report.*`, `Short Report.*`) and the Power BI guide. The reports describe the old daily model and are out of date; do not edit them unless asked.
- Ask before deleting anything, and use the Recycle Bin. The user chose (2026-12-14) to keep `.venv/`, the empty `data/clean/`, and the old `data/raw/minute/` bot export. The user deleted the per-share `data/kse100_1min/` folder (2026-12-14); nothing needs it.

## Constraints

- The user supplies the price data. Do not write PSX or psxterminal.com scrapers or any network code in the Python code; the PSX terms forbid robots. The bot in `bot/` is the user's own.
- This is a university course project. Do not give investment advice. Show "Course project, not trading advice." where predictions are shown.
- The user is short on time: plain code, nothing extra they didn't ask for. Show a short plan before large code changes.
