# PSX Next-Minute Stock Predictor (KSE-100)

University Data Science course project (7th semester). It predicts the **next minute's** price move for the
100 shares of the KSE-100 index (Pakistan Stock Exchange) from 1-minute price bars.

**Course project, not trading advice.** The results are reported honestly: the naive guess "no change" still
has the lowest average error (see Results).

## What's in the repo

| File / folder | What it is |
|---|---|
| `psx_minute.py` | Main pipeline: clean the data, build features, train, test, predict, Power BI exports |
| `psx_live.py` | Runs the saved model on one share minute by minute (Live) or plays back a past day (Replay), with a matplotlib chart |
| `PSX_Minute_Predictor.ipynb` | The same analysis as a notebook, with charts |
| `models/psx_minute.joblib` | The trained model (Gradient Boosting) |
| `bot/` | Node.js bot that collects 1-minute candles (see `bot/README.md`) |
| `requirements.txt` | Python packages |

The data (`data/`), reports (`docs/`) and test files are not in the repo.

## Setup

1. Install **Python 3.11**.
2. In the project folder, install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Create a `data/` folder and put these files in it (not included in the repo):
   - `data/kse100_1min_all.csv`: 1-minute bars for all shares, columns
     `symbol,datetime,open,high,low,close,volume`, times like `2026-12-11T09:31:00+05:00`.
     Needed for training, Predict, Replay and the notebook.
   - `data/_kse100_members.csv`: the index members, with columns `symbol`, `company` and `weight_pct`
     (index weight). Needed by everything, including Live mode.

Run every command from the project folder: the scripts use paths like `data/...` relative to it.

## Train and predict: `psx_minute.py`

```
python psx_minute.py
```

It asks for the data file (press Enter for `data/kse100_1min_all.csv`), then shows a menu:

- **1 Train**: cleans the data, trains on the first 80% of trading days, tests on the last 20%, saves
  `models/psx_minute.joblib` and writes the Power BI CSVs to `data/dashboard/`. About 1.5 minutes and 4-5 GB RAM
  on a full year of data.
- **2 Predict**: the next minute's price for every share, saved to `data/predictions/` and
  `data/dashboard/next_minute.csv`.
- **3 Model info**: what the saved model is and how it scored.
- **4 Change the data file**, **0 Exit**.

## One share, minute by minute: `psx_live.py`

```
python psx_live.py
```

It asks for a share symbol (for example `HBL`) and checks it against the members file.

- **Market open → Live mode.** It reads two files that must be kept up to date in `data/live/`:
  `<SYMBOL>_1m.csv` (for example `HBL_1m.csv`) and `KSE100_1m.csv`, in the same format as
  `kse100_1min_all.csv`, one row per completed minute, from the market open. The Python code does no
  downloading itself. Note: the bot in `bot/` currently writes to `bot/output/` in its own format, not to
  `data/live/`.
- **Market closed → Replay mode.** Pick a past date and a speed (seconds per market minute: Enter = 1,
  `0.1` = fast, `0` = as fast as possible). It replays that day from `data/kse100_1min_all.csv`, using only
  the bars up to each minute.

Both modes print one line per minute, e.g.
`14:32  HBL 287.41 -> 287.46 (+0.017%) UP | naive: no change`,
and show a chart: the actual price with the predicted price drawn over it, the KSE-100, and volume.
The first 30 minutes of a session are a warm-up with no prediction. Every prediction and its actual result
is saved to `data/predictions/live_<SYMBOL>_<date>.csv`. Stop with Ctrl+C or by closing the chart window.

## Notebook

Open `PSX_Minute_Predictor.ipynb` in Jupyter, or run it from the command line (takes several minutes):

```
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 PSX_Minute_Predictor.ipynb
```

## The bot: `bot/`

Needs Node.js 18 or newer. First time: `cd bot` then `npm run setup`. Run: `npm start`.
See `bot/README.md` for the options.

## Results

Test set: the last 56 trading days (2026-09-23 to 2026-12-11), 1.8 million share-minutes.

| Model | MAE % | RMSE % | Direction (moved minutes) |
|---|---|---|---|
| Naive (no change) | **0.0643** | 0.1915 | n/a |
| Linear Regression | 0.0716 | 0.1900 | 57.7% |
| Gradient Boosting (saved) | 0.0688 | **0.1890** | **62.5%** |

- Only 36% of test minutes had any price change, so "no change" is hard to beat on average error.
- The models do better on RMSE and on direction, but most of the direction edge comes from the
  **bid-ask bounce** (after a tick up, the next trade is often a tick down). It is not real foresight and is
  smaller than trading costs.
