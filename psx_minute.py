"""PSX next-minute price predictor (KSE-100 shares).

Input: one 1-minute CSV with all shares (default: data/kse100_1min_all.csv, used when you just press Enter)
or a folder of CSVs (one per share, e.g. data/kse100_1min/ABL_1m.csv), with
columns symbol, datetime, close, volume (open/high/low optional; "ticker" / "datetime_pkt" also accepted).
Times may carry the +05:00 offset; they are converted to Pakistan time.
Pipeline: raw bars -> clean (market hours, fill minutes with no trade) -> features -> model
-> next minute's price for every share.

Usage:
    python psx_minute.py
It asks for the path of the folder (or .csv file), then shows a menu:
    1) Train      clean, train on the first 80% of days, test on the last 20%, save the model
    2) Predict    next minute's price from the latest minute in the file
    3) Model info what the saved model is, how it scored, what it looks at
    4) Change the data
    0) Exit

For a live scraper (written and run by the user, not part of this project):
    live = LivePredictor()            # loads models/psx_minute.joblib
    live.add_bars(new_rows)           # rows in the same format as the CSV, once a minute
    preds = live.predict()            # next-minute forecast for every share, also appended to a log
"""
import glob
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

NAIVE = "Naive (no change)"

OUT_DIR = "data/predictions"
DASH_DIR = "data/dashboard"   # minute_*.csv here, see POWERBI_DAILY_GUIDE.md
MODEL_PATH = "models/psx_minute.joblib"
LIVE_LOG = "data/predictions/live_minute_log.csv"

MAX_MIN_MOVE = 0.05  # a >5% move in one minute is a bad tick or an unpredictable jump: not used as a target
TEST_FRAC = 0.2      # last 20% of trading days = test (at least 1 day)
MIN_DAYS = 2         # need at least one day to train and one to test
DATA_DIR = "data/kse100_1min_all.csv"   # default: all shares in one file (a folder of CSVs also works)
MEMBERS = "data/_kse100_members.csv"   # KSE-100 shares with weight_pct (index weight)
MINUTE = pd.Timedelta(minutes=1)

# Regular PSX continuous trading (PKT), as published by PSX in advance (so using it is not look-ahead).
# Pre-open, Friday prayer break and post-close rows are dropped. Checked against the 2025-26 data.
RAMADAN = [("2026-02-19", "2026-03-19")]
FRIDAY_LATE_FROM = "2026-07-01"   # Friday timetable changed in July 2026


def sessions_for(day):
    """[(start, end)] trading sessions for a date, as 'HH:MM' strings, end exclusive."""
    day = pd.Timestamp(day)
    fri = day.dayofweek == 4
    if any(pd.Timestamp(a) <= day <= pd.Timestamp(b) for a, b in RAMADAN):
        return [("09:30", "12:30")] if fri else [("09:30", "13:30")]
    if not fri:
        return [("09:30", "15:30")]
    if day >= pd.Timestamp(FRIDAY_LATE_FROM):
        return [("09:15", "12:00"), ("14:30", "16:30")]
    return [("09:30", "12:00"), ("14:30", "15:30")]


ALIASES = {"ticker": "symbol", "datetime_pkt": "datetime", "timestamp": "datetime", "time": "datetime"}
REQUIRED = ["symbol", "datetime", "close", "volume"]
FEATURES = ["ret_1", "ret_5", "ret_15", "ret_30", "volat_30", "hl_range", "vol_ratio",
            "no_trade_30", "vwap_gap", "mkt_ret_1", "mkt_ret_5", "mins_open"]


# ---------- load + clean ----------

def segments(dates):
    """Session segments for each trading date: DataFrame(date, seg, seg_start, seg_end), end exclusive."""
    rows = []
    for d in pd.DatetimeIndex(dates).normalize().unique():
        if d.dayofweek > 4:
            continue
        for i, (a, b) in enumerate(sessions_for(d)):
            rows.append({"date": d, "seg": i, "seg_start": d + pd.Timedelta(a + ":00"),
                         "seg_end": d + pd.Timedelta(b + ":00")})
    return pd.DataFrame(rows, columns=["date", "seg", "seg_start", "seg_end"])


def load_minute(path=DATA_DIR):
    """Read one CSV, or every CSV in a folder (files starting with '_' are skipped)."""
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, "*.csv")) if not os.path.basename(f).startswith("_"))
        if not files:
            raise FileNotFoundError(f"No CSV files in {path}")
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return pd.read_csv(path)


def parse_times(col):
    """Text times -> Pakistan time without a time zone. Handles '2026-12-11 16:29' and '...T16:29:00+05:00'."""
    text = col.astype(str).str.strip()
    if text.str.contains(r"(?:[+-]\d\d:?\d\d|Z)$").any():
        t = pd.to_datetime(text, errors="coerce", utc=True, format="ISO8601")
        return t.dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    return pd.to_datetime(text, errors="coerce")


def clean(raw):
    """Return (clean minute grid, report).
    Each share gets one row per market minute, from its first trade of the session to the session end
    (or to the latest minute in the data, for a day still trading). A minute with no trade keeps the
    last traded price with volume 0, so 'next minute' really is the next clock minute."""
    report = []

    def log(step, before, after):
        report.append({"step": step, "rows_before": before, "rows_after": after, "removed": before - after})

    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(columns={k: v for k, v in ALIASES.items() if k in df.columns and v not in df.columns})
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Minute data missing columns: {sorted(missing)}")
    for c in ["open", "high", "low"]:
        if c not in df.columns:
            df[c] = df["close"]
    df = df[["symbol", "datetime", "open", "high", "low", "close", "volume"]]

    n = len(df)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip(), errors="coerce")
    df["volume"] = df["volume"].fillna(0)
    df["datetime"] = parse_times(df["datetime"]).dt.floor("min")
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df = df.dropna(subset=["datetime", "close"])
    df = df[df["close"] > 0]
    for c in ["open", "high", "low"]:
        df[c] = df[c].where(df[c] > 0, df["close"])
    log("parse types, drop unreadable or zero-price rows", n, len(df))

    n = len(df)
    df = df.drop_duplicates(["symbol", "datetime"], keep="last")
    log("drop duplicate (symbol, minute), keep latest", n, len(df))

    n = len(df)
    df["date"] = df["datetime"].dt.normalize()
    df = df.merge(segments(df["date"]), on="date")
    df = df[(df["datetime"] >= df["seg_start"]) & (df["datetime"] < df["seg_end"])]
    log("drop rows outside regular trading (pre-open, break, post-close, weekend)", n, len(df))

    # fill minutes with no trade
    n = len(df)
    now = df["datetime"].max()
    first = df.groupby(["symbol", "date", "seg"]).agg(start=("datetime", "min"), end=("seg_end", "first")).reset_index()
    first["end"] = first["end"].clip(upper=now + MINUTE)
    first["n"] = ((first["end"] - first["start"]) // MINUTE).astype(int)
    rep = first.loc[first.index.repeat(first["n"])]
    offset = rep.groupby(level=0).cumcount().to_numpy() * MINUTE
    grid = pd.DataFrame({"symbol": rep["symbol"].to_numpy(), "datetime": rep["start"].to_numpy() + offset})
    df = grid.merge(df, on=["symbol", "datetime"], how="left")
    df = df.sort_values(["symbol", "datetime"], kind="stable")
    df["traded"] = df["close"].notna()
    df["close"] = df.groupby("symbol")["close"].ffill()   # each segment starts with a real trade
    for c in ["open", "high", "low"]:
        df[c] = df[c].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0)
    df["date"] = df["datetime"].dt.normalize()
    df = df.drop(columns=["seg", "seg_start", "seg_end"]).merge(segments(df["date"]), on="date")
    df = df[(df["datetime"] >= df["seg_start"]) & (df["datetime"] < df["seg_end"])]
    log("add minutes with no trade (last price, volume 0)", n, len(df))

    cols = ["symbol", "datetime", "date", "seg", "seg_start", "open", "high", "low", "close", "volume", "traded"]
    return df[cols].sort_values(["symbol", "datetime"]).reset_index(drop=True), pd.DataFrame(report)


# ---------- features ----------

_WEIGHTS = None


def load_weights(path=MEMBERS):
    """{symbol: weight_pct} from the KSE-100 members file (empty if the file is missing)."""
    global _WEIGHTS
    if _WEIGHTS is None:
        _WEIGHTS = pd.read_csv(path).set_index("symbol")["weight_pct"].to_dict() if os.path.exists(path) else {}
    return _WEIGHTS


def weighted_market(f, col, weights):
    """Index-weighted mean of f[col] per minute, renormalised over the shares that have a value that minute.
    Shares not in the weight list count 0; if none is in the list (fake test data), all count equally."""
    w = f["symbol"].map(weights)
    w = pd.Series(1.0, index=f.index) if w.isna().all() else w.fillna(0.0)
    w = w.where(f[col].notna())
    num = (f[col] * w).groupby(f["datetime"]).transform("sum")
    den = w.groupby(f["datetime"]).transform("sum")
    return num / den.where(den > 0)


def make_features(df, market=None, weights=None):
    """Features at minute t use only data up to t's close. Target = return to the next minute's close,
    blank at the end of a session (the next row is a different session or day).
    market: optional clean bars of the index (datetime, close). If given, mkt_ret_1/5 are its returns;
    otherwise they are the index-weighted mean of all shares' ret_1/ret_5 (training)."""
    f = df.sort_values(["symbol", "datetime"]).copy()
    g = f.groupby("symbol")
    roll = lambda col, w, fn: g[col].transform(lambda s: getattr(s.rolling(w, min_periods=10), fn)())

    for k in [1, 5, 15, 30]:
        f[f"ret_{k}"] = f["close"] / g["close"].shift(k) - 1
    f["hl_range"] = (f["high"] - f["low"]) / f["close"]
    f["log_vol"] = np.log1p(f["volume"])
    f["vol_ratio"] = f["log_vol"] - roll("log_vol", 30, "mean")
    f["no_trade"] = (~f["traded"]).astype(float)
    f["no_trade_30"] = roll("no_trade", 30, "mean")
    pv = (f["close"] * f["volume"]).groupby([f["symbol"], f["date"]]).cumsum()
    cv = f.groupby(["symbol", "date"])["volume"].cumsum()
    f["vwap_gap"] = (f["close"] / (pv / cv) - 1).where(cv > 0, 0.0)
    f["mins_open"] = (f["datetime"] - f["seg_start"]) / MINUTE

    g = f.groupby("symbol")   # regroup to see the new columns
    f["volat_30"] = roll("ret_1", 30, "std")
    if market is None:   # whole market this minute, weighted like the index
        weights = load_weights() if weights is None else weights
        f["mkt_ret_1"] = weighted_market(f, "ret_1", weights)
        f["mkt_ret_5"] = weighted_market(f, "ret_5", weights)
    else:
        m = market.sort_values("datetime").set_index("datetime")["close"]
        for k in [1, 5]:
            f[f"mkt_ret_{k}"] = f["datetime"].map(m / m.shift(k) - 1)

    f["next_time"] = f["datetime"] + MINUTE
    on_next_min = g["datetime"].shift(-1) == f["next_time"]
    f["next_close"] = g["close"].shift(-1).where(on_next_min)
    f["target"] = f["next_close"] / f["close"] - 1
    f["jump"] = f["target"].abs() > MAX_MIN_MOVE
    f[FEATURES] = f[FEATURES].replace([np.inf, -np.inf], np.nan)
    return f.drop(columns=["log_vol", "no_trade"])


# ---------- model ----------

def score(actual, pred, naive=False):
    """MAE and RMSE of the predicted move in %, and direction accuracy on minutes that moved."""
    actual, pred = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    err = pred - actual
    moved = actual != 0
    direction = np.nan if naive or not moved.any() else (np.sign(pred[moved]) == np.sign(actual[moved])).mean()
    return {"MAE_pct": np.abs(err).mean() * 100, "RMSE_pct": np.sqrt((err ** 2).mean()) * 100,
            "direction_acc": direction, "n": len(actual)}


def train(df, model_path=MODEL_PATH, test_frac=TEST_FRAC, source=None):
    """Train on earlier days, test on the last test_frac of days, refit the best model on everything.
    Returns (metrics, test predictions, bundle). Saves the bundle if model_path is given."""
    f = make_features(df)
    keep = f[FEATURES + ["target"]].notna().all(axis=1) & (f["target"].abs() <= MAX_MIN_MOVE)
    cols = ["datetime", "date", "symbol", "close", "traded", "next_time", "next_close", "target"] + FEATURES
    data = f.loc[keep, cols]
    del f   # a year of minutes is ~9M rows: free memory before fitting
    data[FEATURES] = data[FEATURES].astype("float32")
    dates = np.sort(data["date"].unique())
    if len(dates) < MIN_DAYS:
        raise ValueError(f"Need at least {MIN_DAYS} trading days to train and test; have {len(dates)}.")
    cutoff = dates[-max(1, int(len(dates) * test_frac))]
    tr = data[data["date"] < cutoff]   # targets never cross into the next day, so no overlap
    te = data[data["date"] >= cutoff]

    models = {"Linear Regression": LinearRegression(),
              "Gradient Boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                                                 min_samples_leaf=200, random_state=42)}
    preds = {NAIVE: np.zeros(len(te))}
    for name, mdl in models.items():
        preds[name] = mdl.fit(tr[FEATURES], tr["target"]).predict(te[FEATURES])

    metrics = pd.DataFrame({n: score(te["target"], p, naive=(n == NAIVE)) for n, p in preds.items()}).T.astype(float)
    best = metrics.drop(index=NAIVE)["MAE_pct"].idxmin()
    test_pred = te[["datetime", "symbol", "close", "traded", "next_time", "next_close", "target"]].assign(**preds)

    span = lambda x: (f"{x['datetime'].min():%Y-%m-%d %H:%M} to {x['datetime'].max():%Y-%m-%d %H:%M} "
                      f"({x['date'].nunique()} days, {len(x):,} share-minutes)")
    bundle = {"model": clone(models[best]).fit(data[FEATURES], data["target"]), "name": best,
              "features": FEATURES, "metrics": metrics, "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
              "train_period": span(tr), "test_period": span(te), "source": source,
              "moved_share_test": float((te["target"] != 0).mean())}
    if model_path:
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        joblib.dump(bundle, model_path)
    return metrics, test_pred, bundle


def predict_next(df, bundle):
    """Forecast the next minute's price for every share that has a row at the latest minute in the data."""
    f = make_features(df)
    last = f[f["datetime"] == f["datetime"].max()]
    last = last.dropna(subset=bundle["features"])
    out = last[["datetime", "symbol", "close"]].rename(columns={"datetime": "as_of"})
    out["pred_return"] = bundle["model"].predict(last[bundle["features"]]) if len(last) else []
    out["pred_close"] = out["close"] * (1 + out["pred_return"])
    out["pred_direction"] = np.where(out["pred_return"] > 0, "up", "down")
    out["model"] = bundle["name"]
    return out.reset_index(drop=True)


class LivePredictor:
    """Hook for a live scraper. Feed it bars once a minute; it keeps the last keep_days days of bars,
    re-cleans them and predicts the next minute for every share. Each prediction is appended to log_path."""

    def __init__(self, bundle=None, model_path=MODEL_PATH, keep_days=2, log_path=LIVE_LOG):
        self.bundle = bundle if bundle is not None else joblib.load(model_path)
        self.keep_days, self.log_path = keep_days, log_path
        self.raw = pd.DataFrame()

    def add_bars(self, bars):
        """bars: DataFrame or list of dicts with symbol, datetime(_pkt), close, volume (open/high/low optional)."""
        self.raw = pd.concat([self.raw, pd.DataFrame(bars)], ignore_index=True)
        col = "datetime_pkt" if "datetime_pkt" in self.raw.columns else "datetime"
        dates = parse_times(self.raw[col]).dt.normalize()
        keep = np.sort(dates.dropna().unique())[-self.keep_days:]
        self.raw = self.raw[dates.isin(keep)].reset_index(drop=True)

    def predict(self):
        df, _ = clean(self.raw)
        out = predict_next(df, self.bundle)
        if self.log_path and len(out):
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            out.to_csv(self.log_path, mode="a", index=False, header=not os.path.exists(self.log_path),
                       date_format="%Y-%m-%d %H:%M")
        return out


# ---------- Power BI export ----------

def export_dashboard(metrics, test_pred, out_dir=DASH_DIR):
    """Write minute_metrics.csv, minute_metrics_by_day.csv (every test day) and minute_test_predictions.csv
    (the last test day only, to keep the file small). Returns the file names written."""
    models = list(metrics.index)
    day = test_pred["datetime"].dt.normalize()
    by_day = []
    for d, part in test_pred.groupby(day):
        for m in models:
            by_day.append({"date": d, "model": m, **score(part["target"], part[m], naive=(m == NAIVE))})
    by_day = pd.DataFrame(by_day)
    test_pred = test_pred[day == day.max()]
    preds = test_pred.melt(id_vars=["datetime", "symbol", "close", "traded", "next_time", "next_close", "target"],
                           value_vars=models, var_name="model", value_name="pred_return")
    preds = preds.rename(columns={"next_close": "actual_next_close", "target": "actual_return"})
    preds["predicted_next_close"] = preds["close"] * (1 + preds["pred_return"])
    moved = (preds["actual_return"] != 0) & (preds["model"] != NAIVE)
    preds["direction_correct"] = (np.sign(preds["pred_return"]) == np.sign(preds["actual_return"])).astype(float).where(moved)

    files = {"minute_test_predictions.csv": preds, "minute_metrics.csv": metrics.rename_axis("model").reset_index(),
             "minute_metrics_by_day.csv": by_day}
    os.makedirs(out_dir, exist_ok=True)
    for name, d in files.items():
        d.to_csv(os.path.join(out_dir, name), index=False, date_format="%Y-%m-%d %H:%M")
    return list(files)


# ---------- fake data: tests only ----------

def synthetic_minute(days=5, n_symbols=8, seed=0):
    """FAKE 1-minute bars in the bot's CSV format, with deliberate dirt. Tests only."""
    rng = np.random.default_rng(seed)
    segs = segments(pd.bdate_range("2025-01-06", periods=days))   # Mon..Fri, so a Friday is included
    times = np.concatenate([pd.date_range(s, e - MINUTE, freq="min") for s, e in zip(segs["seg_start"], segs["seg_end"])])
    parts = []
    for s in range(n_symbols):
        close = np.round(rng.uniform(20, 500) * np.cumprod(1 + rng.normal(0, 0.001, len(times))), 2)
        d = pd.DataFrame({"symbol": f"SYM{s:02d}", "interval": "1m",
                          "datetime_pkt": pd.DatetimeIndex(times).strftime("%Y-%m-%d %H:%M"),
                          "open": close, "high": close * 1.001, "low": close * 0.999, "close": close,
                          "volume": rng.integers(1, 5000, len(times)).astype(float)})
        parts.append(d[rng.random(len(d)) < rng.uniform(0.3, 0.9)])   # thin shares skip many minutes
    df = pd.concat(parts, ignore_index=True)
    df = pd.concat([df, df.sample(20, random_state=seed)], ignore_index=True)               # duplicates
    extra = df.iloc[:3].copy()
    extra["datetime_pkt"] = ["2025-01-06 09:10", "2025-01-06 15:45", "2025-01-10 13:00"]    # pre-open, post-close, Fri break
    df = pd.concat([df, extra], ignore_index=True)
    df.loc[5, "volume"] = np.nan                                                             # blank volume
    return df.iloc[::-1].reset_index(drop=True)                                              # newest first, like the bot


# ---------- menu ----------

FEATURE_INFO = {
    "ret_1": "move in the last minute", "ret_5": "move over the last 5 minutes",
    "ret_15": "move over the last 15 minutes", "ret_30": "move over the last 30 minutes",
    "volat_30": "how jumpy the share was over 30 minutes", "hl_range": "high-low range of this minute",
    "vol_ratio": "this minute's volume vs its 30-minute normal", "no_trade_30": "share of the last 30 minutes with no trade",
    "vwap_gap": "price above/below today's average traded price (VWAP)",
    "mkt_ret_1": "index-weighted move of all shares this minute",
    "mkt_ret_5": "index-weighted move of all shares over 5 minutes",
    "mins_open": "minutes since the session opened"}

MENU = """
------------------------------------------------
 1) Train       learn from the data, test on the last 20% of days, save the model
 2) Predict     next minute's price for every share
 3) Model info  what the saved model is and how well it scored
 4) Change the data (folder or .csv)
 0) Exit
------------------------------------------------"""


def ask_csv():
    """Ask until the user gives a usable folder or CSV. Returns (path, clean rows, cleaning report)."""
    while True:
        path = input(f"\nPaste the path of the 1-minute data folder or .csv file (Enter = {DATA_DIR}): ")
        path = path.strip().strip('"').strip("'") or DATA_DIR
        if not os.path.exists(path):
            print(f"  Not found: {path}")
            continue
        if os.path.isfile(path) and not path.lower().endswith(".csv"):
            print("  That is not a .csv file or a folder.")
            continue
        try:
            print("  Reading and cleaning, please wait...")
            df, report = clean(load_minute(path))
        except Exception as e:  # unreadable file or missing columns: ask again instead of crashing
            print(f"  Could not use this file: {e}")
            continue
        if df.empty:
            print("  No usable rows left after cleaning.")
            continue
        print(f"  Loaded {len(df):,} share-minutes: {df['symbol'].nunique()} shares, {df['date'].nunique()} trading days "
              f"({df['datetime'].min():%Y-%m-%d %H:%M} to {df['datetime'].max():%Y-%m-%d %H:%M}), "
              f"{df['traded'].sum():,} with a real trade.")
        return path, df, report


def print_metrics(metrics, best, moved_share=None):
    print("\n  Test results on the last 20% of days (minutes the model never saw):")
    print("  MAE / RMSE = average error of the next-minute move, in %. Lower is better.")
    print("  direction_acc = how often it got up/down right, on minutes that moved (50% = coin flip).\n")
    print("  " + metrics.round(4).to_string().replace("\n", "\n  "))
    if moved_share is not None:
        print(f"\n  Only {moved_share:.0%} of test minutes had any price change; the rest stayed flat.")
    gap = metrics.loc[best, "MAE_pct"] - metrics.loc[NAIVE, "MAE_pct"]
    if gap < 0:
        print(f"  {best} beats the naive guess (no change) by {-gap:.4f}% MAE.")
    else:
        print(f"  {best} does NOT beat the naive guess (no change); it is {gap:.4f}% worse.")
        print("  This is normal: most minutes do not move, so 'no change' is very hard to beat.")


def do_train(path, df, report):
    print("\nCleaning steps (negative 'removed' = rows added):")
    print("  " + report.to_string(index=False).replace("\n", "\n  "))
    print("\nTraining Linear Regression and Gradient Boosting, please wait...")
    metrics, test_pred, b = train(df, MODEL_PATH, source=path)
    print(f"\n  Train: {b['train_period']}\n  Test:  {b['test_period']}")
    print_metrics(metrics, b["name"], b["moved_share_test"])
    print(f"\n  Saved the best model ({b['name']}), retrained on all days, to {MODEL_PATH}")
    files = export_dashboard(metrics, test_pred)
    print(f"  Power BI files written to {DASH_DIR}/: {', '.join(files)}")


def load_model():
    if not os.path.exists(MODEL_PATH):
        print("\n  No trained model yet. Choose 1) Train first.")
        return None
    return joblib.load(MODEL_PATH)


def do_predict(df):
    b = load_model()
    if b is None:
        return
    pred = predict_next(df, b)
    if pred.empty:
        print("\n  No share has enough history at the latest minute to predict.")
        return
    as_of = pred["as_of"].iloc[0]
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"next_minute_{as_of:%Y-%m-%d_%H%M}.csv")
    pred.to_csv(out, index=False, date_format="%Y-%m-%d %H:%M")
    os.makedirs(DASH_DIR, exist_ok=True)
    pred.to_csv(os.path.join(DASH_DIR, "next_minute.csv"), index=False, date_format="%Y-%m-%d %H:%M")

    top = pred.sort_values("pred_return")
    row = lambda x: f"    {x.symbol:<9}{x.close:>10.2f} -> {x.pred_close:>10.2f}  ({x.pred_return:+.3%})"
    print(f"\n  {b['name']} forecast for the minute after {as_of:%Y-%m-%d %H:%M} ({len(pred)} shares).")
    print("    share        price ->  predicted")
    print("  Biggest predicted rises:")
    print("\n".join(row(x) for x in top.tail(5)[::-1].itertuples()))
    print("  Biggest predicted falls:")
    print("\n".join(row(x) for x in top.head(5).itertuples()))
    print(f"\n  All {len(pred)} shares saved to {out} (and {DASH_DIR}/next_minute.csv for Power BI)")
    print("  Note: if that minute is the session close, the next price is at the next session's open.")
    print("  Course project, not investment advice.")


def do_info():
    b = load_model()
    if b is None:
        return
    print(f"\n  Model:        {b['name']} (one model for all shares)")
    print(f"  Trained at:   {b['trained_at']}")
    print(f"  Trained on:   {b.get('source') or 'unknown file'}")
    print(f"  Train:        {b['train_period']}\n  Test:         {b['test_period']}")
    print("  It predicts the next minute's % move, then: predicted price = price x (1 + move).")
    print(f"  Minutes moving more than {MAX_MIN_MOVE:.0%} (bad ticks) are not used as targets.")
    print_metrics(b["metrics"], b["name"], b.get("moved_share_test"))
    print("\n  What the model looks at (all known at the end of the current minute):")
    for f in b["features"]:
        print(f"    {f:<12}{FEATURE_INFO.get(f, '')}")


def main():
    print("PSX next-minute price predictor (KSE-100 shares)")
    print("Predicts each share's price one minute ahead from 1-minute bars.")
    print("The data needs the columns: symbol, datetime, close, volume (open/high/low optional).")
    try:
        path, df, report = ask_csv()
        while True:
            print(f"\nFile: {path}")
            print(MENU)
            choice = input("Choose 0-4: ").strip()
            if choice == "1":
                try:
                    do_train(path, df, report)
                except ValueError as e:  # e.g. not enough days
                    print(f"\n  Could not train: {e}")
            elif choice == "2":
                do_predict(df)
            elif choice == "3":
                do_info()
            elif choice == "4":
                path, df, report = ask_csv()
            elif choice == "0":
                break
            else:
                print("  Please type 0, 1, 2, 3 or 4.")
            input("\nPress Enter to go back to the menu...")
            os.system("cls" if os.name == "nt" else "clear")
    except (KeyboardInterrupt, EOFError):
        print()
    print("Bye.")


if __name__ == "__main__":
    main()
