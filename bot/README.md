# KSE-100 OHLCV bot

Opens a browser, visits every KSE-100 stock on psxterminal.com, switches each chart to **1-minute candles**, collects every candle the site sends for it, and saves them all into one CSV file.

## Setup (first time only)

You need Node.js 18 or newer. Open a terminal in this folder and run:

```
npm run setup
```

This installs Playwright and the Chromium browser it drives.

You don't need to sign in to psxterminal.com: the site sends the same history either way. (`npm run login` still exists if you want the bot's browser signed in for some other reason. Don't share the `browser-profile` folder; it holds that sign-in.)

## Run

```
npm start
```

A Chromium window opens and goes through the stocks one by one. The terminal shows progress like:

```
[1/1] OGDC: 2420 candles (2026-12-02 15:37 to 2026-12-11 16:49) [websocket 2420 + chart 300]
```

When it finishes, you get two files:

- **`output/kse100_ohlcv_1m_<date>.csv`**: only this run.
- **`output/kse100_ohlcv_1m_history.csv`**: every run so far combined, with no duplicates. **This is the file to use.**

Both look like this:

```
symbol,interval,datetime_pkt,unix,open,high,low,close,volume
OGDC,1m,2026-12-11 16:49,1796989740,...
```

## Options

```
npm start -- --only=HBL,OGDC     test with just a few stocks
npm start -- --headless          don't show the browser window
npm start -- --delay=4000        wait longer between stocks (default 2000 ms)
npm start -- --fresh             throw away earlier progress and start over
npm start -- --interval=15m      other candle sizes: 1m (default), 5m, 15m, 30m, 1h, 1d, 1w
npm run login                    sign the bot's browser in (optional, not needed for the data)
```

## If it stops halfway

Run `npm start` again the same day. Every finished stock is saved in `output/progress_1m_<date>.json` (one per day and candle size), so the bot skips those stocks and carries on. Any stock that fails 3 times is listed in `output/failed_symbols_1m_<date>.txt`, and the next run retries it.

## Good to know

- The KSE-100 list is read live from https://psxterminal.com/symbol/KSE100, so it stays up to date when the index changes.
- The site sends each chart's whole history in **one go** when the page opens, over a WebSocket. The chart then keeps only the newest ~300 candles and never asks for more, so scrolling back doesn't help. The bot reads the server's full answer instead (and merges in the chart's copy, which has the latest live candle). Each line of progress says where the candles came from: `[websocket N + chart M]`, or `[chart only]` if the WebSocket answer was missed.
- That one load is about 7 trading days of 1-minute candles (2,420 for OGDC, 2 Dec to 11 Dec). Quiet stocks cover more days, because a minute with no trades gets no candle.
- A few candles (often the one just after the market closes) have no volume; that cell is left empty in the CSV.
- The bot reads the site's WebSocket messages and the chart's internal data. If the site changes either and the bot starts failing (or says `[chart only]` everywhere), that is the likely cause.

## Getting more days: run it every trading day

The site only ever sends the **latest stretch of candles** per stock (about 7 trading days of 1-minute candles). Older ones can't be fetched from the page.

So the way to build a long history is to **run the bot once every trading day after the market closes**. Each run is added to `kse100_ohlcv_1m_history.csv`, which keeps growing: 1 week of runs gives about 1 week of 1-minute data, 1 month gives a month, and so on.

**If you miss days** (computer off), you can catch up as long as you run it again before those days drop out of what the site sends (about a week).

### Make Windows do it automatically

1. Make sure `npm start -- --only=OGDC` works by hand and its line says `[websocket ...]`.
2. Open **Command Prompt** and run this, replacing the path with where your folder is:

```
schtasks /create /tn "KSE100 OHLCV bot" /tr "\"C:\path\to\kse100-ohlcv-bot\run_daily.bat\"" /sc weekly /d MON,TUE,WED,THU,FRI /st 17:30
```

That runs `run_daily.bat` every weekday at 5:30 pm (after the PSX close), with no browser window. Its messages go into `output/log.txt`. The computer must be on (not asleep) at that time.

- To run it right now as a test: `schtasks /run /tn "KSE100 OHLCV bot"`
- To remove it: `schtasks /delete /tn "KSE100 OHLCV bot" /f`
