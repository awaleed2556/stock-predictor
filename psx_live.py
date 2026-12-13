"""PSX live next-minute predictor for one KSE-100 share. Course project, not trading advice.

It only READS files: no network code. The user's own bot keeps two files up to date in data/live/:
    <SYMBOL>_1m.csv   (for example HBL_1m.csv)  and  KSE100_1m.csv
in the same format as the training file data/kse100_1min_all.csv:
    symbol,datetime,open,high,low,close,volume
    HBL,2026-12-14T09:31:00+05:00,306.0,306.0,306.0,306.0,500
One row per completed minute. A last line that is still being written (no newline yet) is ignored.
The KSE-100 volume may be 0: the index is used only for its returns (mkt_ret_1, mkt_ret_5).

Usage:
    python psx_live.py
It asks for a share. Market open: Live mode. Market closed: it offers Replay mode (a past day from
data/kse100_1min_all.csv, played back at a speed you choose (default 1 second per minute), with the index rebuilt from all shares).
"""
import difflib
import glob
import io
import os
import time

import joblib
import numpy as np
import pandas as pd

import psx_minute as M

LIVE_DIR = "data/live"
PRED_DIR = "data/predictions"
INDEX = "KSE100"
WARMUP = 30        # minutes of today's bars before predicting: then every 30-minute window is inside today
READ_DELAY = 10    # seconds after a minute closes before reading the files
POLL = 5           # seconds between reads while waiting for the bot
STALE_MIN = 10     # no real bar for the share for this many minutes = stale
CHECK_MIN = 5      # the index must have a real bar for each of the last 5 minutes (mkt_ret_5 needs them)
DISCLAIMER = "Course project, not trading advice."


class WindowClosed(Exception):
    pass


# ---------- reading the bot files ----------

def read_bars(path):
    """Bars from a bot CSV. None if the file is missing (or locked for a moment).
    A last line without a newline is still being written by the bot, so it is dropped."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    data = data[: data.rfind(b"\n") + 1]
    if not data.strip():
        return pd.DataFrame()
    try:
        return pd.read_csv(io.BytesIO(data), on_bad_lines="skip")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        return pd.DataFrame()


def upto(raw, minute):
    """Only the bars of minutes up to and including `minute` (drops a minute still in progress)."""
    if raw is None or raw.empty or "datetime" not in raw.columns:
        return pd.DataFrame()
    t = M.parse_times(raw["datetime"]).dt.floor("min")
    return raw[t <= minute]


def build_features(share_raw, index_raw):
    """The one shared feature builder for Live and Replay. Cleans the share and index bars together (so the
    share's minute grid runs up to the index's latest minute, as in training) and calls make_features with
    mkt_ret_1/5 taken from the index. Returns (share features, clean index bars)."""
    df, _ = M.clean(pd.concat([share_raw, index_raw.assign(symbol=INDEX)], ignore_index=True))
    market = df[df["symbol"] == INDEX]
    return M.make_features(df[df["symbol"] != INDEX], market=market), market


# ---------- timetable ----------

def session_times(day):
    """[(start, end)] Timestamps of today's sessions; none at the weekend."""
    day = pd.Timestamp(day).normalize()
    if day.dayofweek > 4:
        return []
    return [(day + pd.Timedelta(a + ":00"), day + pd.Timedelta(b + ":00")) for a, b in M.sessions_for(day)]


def now_pkt():
    return pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)


def is_open(now):
    return any(s <= now < e for s, e in session_times(now))


def next_open(now):
    for k in range(10):
        for s, _ in session_times(now.normalize() + pd.Timedelta(days=k)):
            if s > now:
                return s
    return None


# ---------- predict, score, log ----------

class Tracker:
    """One share: each minute decides the status, predicts the next minute, scores past predictions and logs.
    Live and Replay both feed it bars with step()."""

    def __init__(self, symbol, bundle, log_path, mode="live"):
        self.symbol, self.bundle, self.log_path, self.mode = symbol, bundle, log_path, mode
        self.feats = bundle["features"]
        self.pending, self.done = {}, []
        self.f = self.market = None
        self.last_minute = self.noted = None
        self.status = "waiting for bot data"

    def _note(self, minute, status, why=""):
        """Set a no-prediction status; return a line only once per minute."""
        self.status = status
        if self.noted == minute:
            return None
        self.noted = minute
        return f"{minute + M.MINUTE:%H:%M}  {self.symbol} {status}" + (f" ({why})" if why else "")

    def step(self, share_raw, index_raw, minute):
        """minute = the latest minute that should be complete now. Returns a line to print, or None."""
        if share_raw is None or index_raw is None:
            return self._note(minute, "waiting for bot data")
        share_raw, index_raw = upto(share_raw, minute), upto(index_raw, minute)
        if index_raw.empty:
            return self._note(minute, "waiting for bot data")
        if share_raw.empty:
            return self._note(minute, "warming up", "no trade yet")
        try:
            self.f, self.market = build_features(share_raw, index_raw)
        except ValueError as e:   # wrong columns in a file
            return self._note(minute, "waiting for bot data", str(e))
        self._resolve()
        if minute == self.last_minute:
            return None
        why = self._stale(minute)
        if why:
            return self._note(minute, "stale data", why + ", skipped")

        f = self.f
        i = f.index[f["datetime"] == minute][0]
        close = f.at[i, "close"]
        head = f"{minute + M.MINUTE:%H:%M}  {self.symbol} {close:.2f}"
        n_today = int((f["date"] == minute.normalize()).sum())
        if n_today <= WARMUP or f.loc[i, self.feats].isna().any():
            self.status = "warming up"
            if self.noted == minute:
                return None
            self.noted = minute
            return f"{head}  warming up ({min(n_today - 1, WARMUP)}/{WARMUP} min)"
        self.last_minute = minute
        self.status = "live" if self.mode == "live" else "replay"
        if not any(s <= minute + M.MINUTE < e for s, e in session_times(minute)):
            return f"{head}  last minute of the session, no prediction"
        r = float(self.bundle["model"].predict(f.loc[[i], self.feats].astype("float32"))[0])
        pred = close * (1 + r)
        self.pending[minute] = {"mode": self.mode, "as_of": minute, "symbol": self.symbol, "close": close,
                                "pred_return": r, "pred_close": pred,
                                "direction": "UP" if r > 0 else "DOWN" if r < 0 else "FLAT"}
        return f"{head} -> {pred:.2f} ({r:+.3%}) {self.pending[minute]['direction']} | naive: no change"

    def _stale(self, minute):
        """Why the data cannot be trusted for this minute, or '' if it is fine."""
        start = max(s for s, e in session_times(minute) if s <= minute)
        need = pd.date_range(max(minute - CHECK_MIN * M.MINUTE, start), minute, freq="min")
        real = set(self.market.loc[self.market["traded"], "datetime"])
        if not all(t in real for t in need):
            return "index file is missing a recent minute"
        last = self.f.loc[self.f["traded"], "datetime"].max()
        if not (self.f["datetime"] == minute).any() or minute - last > STALE_MIN * M.MINUTE:
            return f"no bar for {self.symbol} since {last:%H:%M}"
        return ""

    def _resolve(self):
        """Score each pending prediction once its next minute has arrived."""
        f = self.f.set_index("datetime")
        real = set(self.market.loc[self.market["traded"], "datetime"])
        latest = self.market["datetime"].max()
        for t in sorted(self.pending):
            if t not in f.index or t + M.MINUTE > latest:
                continue   # next minute not here yet
            p = self.pending.pop(t)
            actual = f.at[t, "target"]
            if t + M.MINUTE not in real or pd.isna(actual):   # the bot missed that minute: cannot score
                self._log(p)
                continue
            p.update(actual_close=f.at[t, "next_close"], actual_return=actual,
                     model_abs_err=abs(p["pred_return"] - actual), naive_abs_err=abs(actual),
                     hit=float(np.sign(p["pred_return"]) == np.sign(actual)) if actual != 0 else np.nan)
            self.done.append(p)
            self._log(p)

    def _log(self, p):
        if not self.log_path:
            return
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        cols = ["mode", "as_of", "symbol", "close", "pred_return", "pred_close", "direction", "actual_close",
                "actual_return", "model_abs_err", "naive_abs_err", "hit"]
        pd.DataFrame([p]).reindex(columns=cols).to_csv(self.log_path, mode="a", index=False,
                                                        header=not os.path.exists(self.log_path),
                                                        date_format="%Y-%m-%d %H:%M")

    def finish(self):
        """Log predictions that never got their actual minute."""
        for t in sorted(self.pending):
            self._log(self.pending.pop(t))

    def scores(self):
        d = pd.DataFrame(self.done)
        if d.empty:
            return "no scored predictions yet"
        moved = d["hit"].notna().sum()
        hit = f"{d['hit'].mean():.0%} of {moved} moved" if moved else "n/a"
        return (f"{len(d)} scored | MAE model {d['model_abs_err'].mean() * 100:.4f}% "
                f"vs naive {d['naive_abs_err'].mean() * 100:.4f}% | direction hit {hit}")

    def summary(self):
        return f"\nSummary for {self.symbol}: {self.scores()}\nLog: {self.log_path}\n{DISCLAIMER}"


# ---------- chart ----------

class Chart:
    COLORS = {1.0: "green", 0.0: "red"}

    def __init__(self, symbol, company):
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        self.plt, self.mdates = plt, mdates
        plt.ion()
        self.fig, self.ax = plt.subplots(3, 1, sharex=True, figsize=(11, 8), gridspec_kw={"height_ratios": [3, 2, 1]})
        self.name = f"{symbol} ({company})"
        self.fig.text(0.01, 0.005, DISCLAIMER, fontsize=8, color="grey")
        plt.show(block=False)

    def alive(self):
        return self.plt.fignum_exists(self.fig.number)

    def wait(self, seconds):
        end = time.time() + seconds
        while True:
            if not self.alive():
                raise WindowClosed
            left = end - time.time()
            if left <= 0:
                return
            self.fig.canvas.start_event_loop(min(0.2, left))

    def draw(self, tr):
        if not self.alive():
            raise WindowClosed
        top, mid, low = self.ax
        for a in self.ax:
            a.clear()
        if tr.f is not None and len(tr.f):
            day = tr.f["date"].max()
            sh, mk = tr.f[tr.f["date"] == day], tr.market[tr.market["date"] == day]
            top.plot(sh["datetime"], sh["close"], color="black", lw=1, label="actual price")
            # predicted price line: each prediction drawn at the minute it is for, over the actual line
            preds = pd.DataFrame(tr.done + list(tr.pending.values()))
            if not preds.empty:
                preds = preds[preds["as_of"].dt.normalize() == day].sort_values("as_of")
                preds["t"] = preds["as_of"] + M.MINUTE
                run = (preds["t"].diff() != M.MINUTE).cumsum()   # break the line at gaps (session breaks)
                for k, (_, r) in enumerate(preds.groupby(run)):
                    top.plot(r["t"], r["pred_close"], color="tab:orange", lw=1,
                             label="predicted price" if k == 0 else None)
                if "hit" in preds:
                    for h, c in self.COLORS.items():
                        r = preds[preds["hit"] == h]
                        top.scatter(r["t"], r["pred_close"], s=8, color=c, zorder=3)
            for p in tr.pending.values():   # newest prediction: from the last price to the next minute
                x = [p["as_of"], p["as_of"] + M.MINUTE]
                top.plot(x, [p["close"], p["pred_close"]], ls="--", lw=1, color="blue")
                top.scatter(x[1:], [p["pred_close"]], s=30, color="blue", zorder=4)
            top.legend(loc="upper left", fontsize=8)
            mid.plot(mk["datetime"], mk["close"], color="tab:blue", lw=1)
            low.bar(sh["datetime"], sh["volume"], width=0.8 / 1440, color="grey")
        top.set_ylabel("price")
        mid.set_ylabel(INDEX if tr.mode == "live" else "KSE-100 (rebuilt)")
        low.set_ylabel("volume")
        low.xaxis.set_major_formatter(self.mdates.DateFormatter("%H:%M"))
        top.set_title(f"{self.name}  [{tr.status}]\n{tr.scores()}\n"
                      "orange = predicted price, blue = next minute, dots: green hit / red miss (direction)", fontsize=9)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def no_chart_wait(seconds):
    time.sleep(seconds)


# ---------- live and replay loops ----------

def run_live(tr, chart, share_path, index_path):
    print(f"Reading {share_path} and {index_path} a few seconds after each minute. Ctrl+C to stop.")
    wait = chart.wait if chart else no_chart_wait
    closed_note = None
    while True:
        now = now_pkt()
        minute = (now - pd.Timedelta(seconds=READ_DELAY)).floor("min") - M.MINUTE
        today = session_times(now)
        if any(s <= minute < e for s, e in today):
            if share_path and not (os.path.exists(share_path) and os.path.exists(index_path)):
                line = tr._note(minute, "waiting for bot data")
            else:
                line = tr.step(read_bars(share_path), read_bars(index_path), minute)
            if line:
                print(line)
                if chart:
                    chart.draw(tr)
            nxt = minute + 2 * M.MINUTE + pd.Timedelta(seconds=READ_DELAY)   # next minute's read time
            pause = (nxt - now).total_seconds() if tr.last_minute == minute else POLL
            wait(max(1, min(pause, 60)))
        elif any(minute < s for s, _ in today):   # before the open, or the Friday break
            opens = min(s for s, _ in today if s > minute)
            tr.status = "closed"
            if closed_note != opens:
                closed_note = opens
                print(f"Market closed, paused until {opens:%H:%M}.")
                if chart:
                    chart.draw(tr)
            wait(30)
        else:
            tr.status = "closed"
            print("Session ended for today.")
            if chart:
                chart.draw(tr)
            return


def run_replay(tr, share_day, index_day, day, chart=None, delay=1.0):
    """Play one past day back, one minute at a time. Only bars up to the minute reached are passed on."""
    ts, ti = M.parse_times(share_day["datetime"]), M.parse_times(index_day["datetime"])
    for s, e in session_times(day):
        for t in pd.date_range(s, e - M.MINUTE, freq="min"):
            line = tr.step(share_day[ts <= t], index_day[ti <= t], t)
            if line:
                print(line)
            if chart:
                chart.draw(tr)
                chart.wait(delay)
            elif delay:
                time.sleep(delay)
    tr.status = "closed"
    if chart:
        chart.draw(tr)


def load_day(path, day):
    """All rows of one date from a bot-format CSV, or from every CSV in a folder (read in chunks: big file)."""
    key = f"{pd.Timestamp(day):%Y-%m-%d}"
    files = [path] if os.path.isfile(path) else sorted(
        f for f in glob.glob(os.path.join(path, "*.csv")) if not os.path.basename(f).startswith("_"))
    parts = [c[c["datetime"].astype(str).str.startswith(key)]
             for f in files for c in pd.read_csv(f, chunksize=1_000_000)]
    return pd.concat(parts, ignore_index=True)


def rebuild_index(all_raw):
    """KSE-100 stand-in from all shares' bars: an index level whose 1-minute return is the training mkt_ret_1
    (index-weighted mean of the shares' 1-minute returns). The value at each minute uses only data up to it."""
    f = M.make_features(M.clean(all_raw)[0])
    r = f.groupby("datetime")["mkt_ret_1"].first().fillna(0.0)
    level = 10000 * (1 + r).cumprod()
    return pd.DataFrame({"symbol": INDEX, "datetime": level.index.strftime("%Y-%m-%dT%H:%M:00+05:00"),
                         "open": level.values, "high": level.values, "low": level.values,
                         "close": level.values, "volume": 0})


# ---------- console ----------

def ask_symbol(members):
    while True:
        s = input("\nShare symbol (for example HBL): ").strip().upper()
        if s in members.index:
            print(f"  {s}: {members.at[s, 'company']} (index weight {members.at[s, 'weight_pct']:.2f}%)")
            return s
        near = difflib.get_close_matches(s, list(members.index), n=5, cutoff=0.4)
        print(f"  {s or '(blank)'} is not a KSE-100 share." + (f" Did you mean: {', '.join(near)}?" if near else ""))


def load_symbol(path, symbol):
    """All rows of one share from the merged CSV (read in chunks: big file)."""
    parts = [c[c["symbol"] == symbol] for c in pd.read_csv(path, chunksize=1_000_000)]
    return pd.concat(parts, ignore_index=True)


def ask_speed():
    while True:
        text = input("Seconds per market minute (Enter = 1, 0.1 = fast, 0 = as fast as possible): ").strip()
        try:
            v = float(text) if text else 1.0
        except ValueError:
            v = -1
        if v >= 0:
            return v
        print("  Please type a number like 1, 0.1 or 0.")


def ask_day(symbol):
    path = M.DATA_DIR
    if not os.path.exists(path):
        print(f"  No history file {path}.")
        return None, None
    print(f"  Reading {symbol}'s history from {path}, please wait...")
    share = load_symbol(path, symbol)
    if share.empty:
        print(f"  No {symbol} rows in {path}.")
        return None, None
    days = M.parse_times(share["datetime"]).dt.normalize()
    avail = [d for d in sorted(days.dropna().unique()) if d < now_pkt().normalize()]
    if not avail:
        print("  No past days in the history file.")
        return None, None
    print(f"  {len(avail)} days from {avail[0]:%Y-%m-%d} to {avail[-1]:%Y-%m-%d}. "
          f"Latest: {', '.join(f'{d:%Y-%m-%d}' for d in avail[-5:])}")
    while True:
        text = input(f"Date to replay (YYYY-MM-DD, Enter = {avail[-1]:%Y-%m-%d}): ").strip()
        try:
            d = pd.Timestamp(text).normalize() if text else avail[-1]
        except ValueError:
            print("  Please type a date like 2026-12-11.")
            continue
        if d in avail:
            return d, share[days == d]
        print(f"  No {symbol} bars on {d:%Y-%m-%d}.")


def main():
    print("PSX live next-minute predictor (one KSE-100 share)")
    print(DISCLAIMER)
    if not os.path.exists(M.MODEL_PATH):
        print(f"No model at {M.MODEL_PATH}. Train one first with: python psx_minute.py (option 1).")
        return
    bundle = joblib.load(M.MODEL_PATH)
    print(f"Model: {bundle['name']}, trained {bundle['trained_at']}")
    members = pd.read_csv(M.MEMBERS).set_index("symbol")
    tr = chart = None
    try:
        symbol = ask_symbol(members)
        now = now_pkt()
        replay = False
        if is_open(now):
            print(f"  Market is open ({now:%a %H:%M} PKT). Live mode.")
        else:
            nxt = next_open(now)
            print(f"  Market is closed ({now:%a %H:%M} PKT). Next open by the timetable: {nxt:%a %Y-%m-%d %H:%M} "
                  "(public holidays are not known).")
            replay = input("Replay a past day instead? [Y/n]: ").strip().lower() in ("", "y", "yes")
            if not replay and nxt.normalize() != now.normalize():
                print("  Live mode only waits for an open later today.")
                return
        company = members.at[symbol, "company"]
        if replay:
            day, share_day = ask_day(symbol)
            if day is None:
                return
            print("  Rebuilding the weighted index from all shares for that day, please wait...")
            index_day = rebuild_index(load_day(M.DATA_DIR, day))
            tr = Tracker(symbol, bundle, os.path.join(PRED_DIR, f"live_{symbol}_{day:%Y-%m-%d}.csv"), mode="replay")
            chart = Chart(symbol, company)
            delay = ask_speed()
            print(f"  Replaying {day:%Y-%m-%d} at {delay:g} s per minute. Ctrl+C to stop.")
            run_replay(tr, share_day, index_day, day, chart, delay=delay)
        else:
            tr = Tracker(symbol, bundle, os.path.join(PRED_DIR, f"live_{symbol}_{now:%Y-%m-%d}.csv"))
            chart = Chart(symbol, company)
            run_live(tr, chart, os.path.join(LIVE_DIR, f"{symbol}_1m.csv"), os.path.join(LIVE_DIR, f"{INDEX}_1m.csv"))
    except (KeyboardInterrupt, EOFError, WindowClosed):
        print()
    if tr is not None:
        tr.finish()
        print(tr.summary())
    if chart is not None and chart.alive():
        print("Close the chart window to exit.")
        chart.plt.ioff()
        try:
            chart.plt.show()
        except KeyboardInterrupt:
            pass
    print("Bye.")


if __name__ == "__main__":
    main()
