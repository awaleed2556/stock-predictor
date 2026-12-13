/*
 * KSE-100 OHLCV bot  (psxterminal.com)
 * ------------------------------------
 * What it does, step by step:
 *   1. Opens a Chrome window (you can watch it).
 *   2. Visits https://psxterminal.com/symbol/KSE100 and reads the list of 100 companies.
 *   3. Visits each company's page, waits for the chart, switches it to 1-minute
 *      candles (or the --interval you pick), and runs grabAll()
 *      (takes every candle the chart has loaded: time, open, high, low, close, volume).
 *   4. Writes this run into ONE file:   output/kse100_ohlcv_1m_<date>.csv
 *   5. Adds it to the growing history:  output/kse100_ohlcv_1m_history.csv
 *      (no duplicates). The site only sends the latest stretch of candles per
 *      stock (about 7 trading days of 1-minute candles), so run the bot every
 *      trading day after the market closes and the history file keeps getting longer.
 *
 * Run:
 *   npm run setup      (first time only: installs Playwright + its Chromium)
 *   npm start
 *
 * Where the candles come from: the chart asks the server for candles over a
 * WebSocket. The server sends the full stretch (e.g. ~2400 one-minute candles),
 * but the chart only keeps the newest ~300. The bot reads the server's answer
 * directly and merges it with what the chart has. Signing in makes no difference.
 *
 * Options (add after "npm start --"):
 *   --headless          don't show the browser window
 *   --only=HBL,OGDC     only do these symbols (handy for testing)
 *   --delay=2000        pause between stocks in ms (default 2000, be polite to the site)
 *   --fresh             ignore earlier progress and start over
 *   --interval=1m       candle size: 1m (default), 5m, 15m, 30m, 1h, 1d, 1w
 *   --login             open the browser so you can sign in to psxterminal.com once
 *
 * If it stops halfway (internet drops, you close it), just run it again:
 * stocks already done are kept and skipped.
 */
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const BASE = 'https://psxterminal.com';
// ---------- read command-line options ----------
const args = process.argv.slice(2);
const opt = name => { const a = args.find(x => x.startsWith(`--${name}`)); return a ? (a.split('=')[1] ?? true) : undefined; };
const HEADLESS = !!opt('headless');
const ONLY = opt('only') ? String(opt('only')).split(',').map(s => s.trim().toUpperCase()) : null;
const DELAY = Number(opt('delay') || 2000);
const FRESH = !!opt('fresh');
const RETRIES = 2;
const LOGIN_MODE = !!opt('login');
const PROFILE_DIR = path.join(__dirname, 'browser-profile');   // keeps your psxterminal sign-in

// "5m" -> "5", "1h" -> "60", "1d" -> "1D"  (the names TradingView uses inside)
function toResolution(txt) {
  const t = String(txt).trim().toLowerCase();
  const m = t.match(/^(\d+)\s*(m|min|h|d|w)?$/);
  if (!m) throw new Error(`Bad --interval "${txt}". Use 1m, 5m, 15m, 30m, 1h, 1d or 1w.`);
  const n = Number(m[1]), unit = m[2] || 'm';
  if (unit === 'm' || unit === 'min') return String(n);
  if (unit === 'h') return String(n * 60);
  return n + unit.toUpperCase();                                    // 1D, 1W
}
const INTERVAL_TXT = String(opt('interval') || '1m').toLowerCase();
const RESOLUTION = toResolution(INTERVAL_TXT);

// today's date in Pakistan, e.g. 2026-12-14 (each day's run gets its own files)
const RUN_DATE = new Date().toLocaleDateString('en-CA', { timeZone: 'Asia/Karachi' });

const OUT_DIR = path.join(__dirname, 'output');
const PROGRESS_FILE = path.join(OUT_DIR, `progress_${INTERVAL_TXT}_${RUN_DATE}.json`);   // saved as we go
const FINAL_CSV = path.join(OUT_DIR, `kse100_ohlcv_${INTERVAL_TXT}_${RUN_DATE}.csv`);      // this run only
const HISTORY_CSV = path.join(OUT_DIR, `kse100_ohlcv_${INTERVAL_TXT}_history.csv`);       // all runs combined
const FAILED_FILE = path.join(OUT_DIR, `failed_symbols_${INTERVAL_TXT}_${RUN_DATE}.txt`);
const CSV_HEADER = 'symbol,interval,datetime_pkt,unix,open,high,low,close,volume';

const sleep = ms => new Promise(r => setTimeout(r, ms));
const log = (...m) => console.log(new Date().toLocaleTimeString(), ...m);

// ---------- reading the site's WebSocket ----------
// The chart asks the server for candles over a WebSocket ({"op":"candles",...}).
// The server answers with the full stretch it has (e.g. ~2400 one-minute candles),
// but the chart only keeps the newest ~300. So we read the answer ourselves.
// Answers are MessagePack (a compact binary form of JSON); this decodes it.
function unpackMsgpack(buf) {
  let p = 0;
  const u8 = () => buf[p++];
  const u16 = () => { const v = buf.readUInt16BE(p); p += 2; return v; };
  const u32 = () => { const v = buf.readUInt32BE(p); p += 4; return v; };
  const str = n => { const s = buf.toString('utf8', p, p + n); p += n; return s; };
  const arr = n => { const a = []; for (let i = 0; i < n; i++) a.push(rd()); return a; };
  const map = n => { const o = {}; for (let i = 0; i < n; i++) { const k = rd(); o[k] = rd(); } return o; };
  function rd() {
    const b = u8();
    if (b <= 0x7f) return b;
    if (b <= 0x8f) return map(b & 0x0f);
    if (b <= 0x9f) return arr(b & 0x0f);
    if (b <= 0xbf) return str(b & 0x1f);
    if (b >= 0xe0) return b - 256;
    switch (b) {
      case 0xc0: return null; case 0xc2: return false; case 0xc3: return true;
      case 0xca: { const v = buf.readFloatBE(p); p += 4; return v; }
      case 0xcb: { const v = buf.readDoubleBE(p); p += 8; return v; }
      case 0xcc: return u8(); case 0xcd: return u16(); case 0xce: return u32();
      case 0xcf: { const v = Number(buf.readBigUInt64BE(p)); p += 8; return v; }
      case 0xd0: { const v = buf.readInt8(p); p += 1; return v; }
      case 0xd1: { const v = buf.readInt16BE(p); p += 2; return v; }
      case 0xd2: { const v = buf.readInt32BE(p); p += 4; return v; }
      case 0xd3: { const v = Number(buf.readBigInt64BE(p)); p += 8; return v; }
      case 0xd9: return str(u8()); case 0xda: return str(u16()); case 0xdb: return str(u32());
      case 0xc4: { const n = u8(); p += n; return null; }
      case 0xc5: { const n = u16(); p += n; return null; }
      case 0xc6: { const n = u32(); p += n; return null; }
      case 0xdc: return arr(u16()); case 0xdd: return arr(u32());
      case 0xde: return map(u16()); case 0xdf: return map(u32());
      default: throw new Error(`MessagePack: unknown byte 0x${b.toString(16)}`);
    }
  }
  return rd();
}

// Candle answers seen on the page, keyed "SYMBOL|resolution" -> [[unix, o, h, l, c, v], ...]
const wsCandles = new Map();

function watchWebSocket(page) {
  page.on('websocket', ws => {
    const asked = new Map();                         // request id -> { symbol, resolution }
    ws.on('framesent', f => {
      try {
        const j = JSON.parse(String(f.payload));
        if (j.op !== 'candles') return;
        let res; try { res = toResolution(j.timeframe); } catch { res = String(j.timeframe); }
        asked.set(j.id, { symbol: String(j.symbol).toUpperCase(), resolution: res });
      } catch { /* not JSON, ignore */ }
    });
    ws.on('framereceived', f => {
      if (typeof f.payload === 'string' || !asked.size) return;
      let m; try { m = unpackMsgpack(f.payload); } catch { return; }
      if (!m || m.type !== 'reply' || !asked.has(m.id) || !Array.isArray(m.data)) return;
      const { symbol, resolution } = asked.get(m.id);
      asked.delete(m.id);
      const bars = m.data
        .filter(c => Array.isArray(c) && c.length >= 5)
        .map(([t, o, h, l, c, v]) => [t > 1e12 ? Math.round(t / 1000) : t, o, h, l, c, v ?? null]);
      wsCandles.set(`${symbol}|${resolution}`, bars);
    });
  });
}

// WebSocket candles + chart candles in one list (by time). The chart's copy wins,
// because it also has live updates to the newest candle.
function mergeBars(wsBars, chartBars) {
  const byTime = new Map();
  for (const b of wsBars || []) byTime.set(b[0], b);
  for (const b of chartBars || []) byTime.set(b[0], b);
  return [...byTime.values()].sort((a, b) => a[0] - b[0]);
}

// ---------- 1. get the KSE-100 list from the index page ----------
async function getKse100Symbols(page) {
  await page.goto(`${BASE}/symbol/KSE100`, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(() =>
    [...document.querySelectorAll('h2,h3')].some(h => /Companies in the KSE-100/i.test(h.textContent)),
    null, { timeout: 60000 });

  return page.evaluate(() => {
    // find the "Companies in the KSE-100 Index" heading, then the box around it with the links
    const heading = [...document.querySelectorAll('h2,h3')].find(h => /Companies in the KSE-100/i.test(h.textContent));
    let box = heading;
    for (let i = 0; i < 6 && box && box.querySelectorAll('a[href^="/symbol/"]').length < 50; i++) box = box.parentElement;
    const syms = [...box.querySelectorAll('a[href^="/symbol/"]')]
      .map(a => a.getAttribute('href').split('/').pop().toUpperCase());
    return [...new Set(syms)];
  });
}

// ---------- 2. this runs INSIDE the web page: same idea as psxBot.grabAll() ----------
// Returns { symbol, resolution, bars: [[unix, o, h, l, c, v], ...] } or null if chart not ready.
function grabAllInPage() {
  const frame = document.querySelector('iframe[id^="tradingview_"]');
  if (!frame || !frame.contentWindow || !frame.contentWindow.tradingViewApi) return null;
  try {
    const chart = frame.contentWindow.tradingViewApi.activeChart();
    const bars = chart._chartWidget.model().mainSeries().bars();
    if (!bars || bars.size() === 0) return null;
    const out = [];
    for (let i = bars.firstIndex(); i <= bars.lastIndex(); i++) {
      const b = bars.valueAt(i);
      if (b) out.push([b[0], b[1], b[2], b[3], b[4], b[5]]);
    }
    return { symbol: chart.symbol(), resolution: chart.resolution(), bars: out };
  } catch (e) {
    return null;
  }
}

// runs INSIDE the page: ask the chart to switch candle size (e.g. "5" = 5 minutes)
function setResolutionInPage(res) {
  const frame = document.querySelector('iframe[id^="tradingview_"]');
  frame.contentWindow.tradingViewApi.activeChart().setResolution(res);
  return true;
}

// ---------- 3. visit one stock and grab its candles ----------
async function scrapeSymbol(page, sym) {
  wsCandles.delete(`${sym}|${RESOLUTION}`);
  await page.goto(`${BASE}/symbol/${encodeURIComponent(sym)}`, { waitUntil: 'domcontentloaded', timeout: 60000 });

  // The chart only loads when it's on screen, so keep nudging the page down to it.
  const deadline = Date.now() + 45000;
  let result = null, lastCount = -1, stableSince = 0, switchAskedAt = 0;
  while (Date.now() < deadline) {
    await page.evaluate(() => {
      const h = [...document.querySelectorAll('h2,h3')].find(e => /Candlestick Chart/i.test(e.textContent));
      if (h) h.scrollIntoView({ block: 'start' }); else window.scrollTo(0, 300);
    }).catch(() => {});

    result = await page.evaluate(grabAllInPage).catch(() => null);

    // wait until the candle count stops changing for ~1.5 s (data fully loaded)
    if (result && result.symbol && result.symbol.toUpperCase().split(":").pop() === sym) {
      // chart is up but still on 1 day -> switch it (ask again every 5 s if it didn't take)
      if (result.resolution !== RESOLUTION) {
        if (Date.now() - switchAskedAt > 5000) {
          await page.evaluate(setResolutionInPage, RESOLUTION).catch(() => {});
          switchAskedAt = Date.now();
        }
        lastCount = -1;
        await sleep(500);
        continue;
      }
      if (result.bars.length === lastCount) {
        if (Date.now() - stableSince > 1500) {
          const wsBars = wsCandles.get(`${sym}|${RESOLUTION}`);
          result.source = wsBars ? `websocket ${wsBars.length} + chart ${result.bars.length}` : 'chart only';
          result.bars = mergeBars(wsBars, result.bars);
          return result;
        }
      } else {
        lastCount = result.bars.length;
        stableSince = Date.now();
      }
    }
    await sleep(500);
  }
  throw new Error('chart did not load in time');
}

// ---------- helpers for the CSV ----------
function pkt(unix) {   // Pakistan date-time, e.g. 2026-12-11 09:15
  return new Date(unix * 1000)
    .toLocaleString('en-CA', { timeZone: 'Asia/Karachi', hour12: false })
    .replace(',', '').slice(0, 16);
}

function writeFinalCsv(symbols, progress) {
  const lines = [CSV_HEADER];
  let total = 0;
  for (const sym of symbols) {
    const data = progress[sym];
    if (!data) continue;
    const sorted = [...data.bars].sort((a, b) => b[0] - a[0]);          // newest first
    for (const [t, o, h, l, c, v] of sorted) {
      lines.push([sym, INTERVAL_TXT, pkt(t), t, o, h, l, c, v ?? ''].join(','));   // no volume -> empty cell
      total++;
    }
  }
  fs.writeFileSync(FINAL_CSV, lines.join('\n') + '\n');
  return total;
}

// Add this run's rows to the history file. Same stock + same candle time = one row
// (the newer copy wins, in case the old one was a candle that was still forming).
function mergeIntoHistory(historyCsv = HISTORY_CSV, runCsv = FINAL_CSV) {
  const rows = new Map();
  const add = file => {
    if (!fs.existsSync(file)) return;
    const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/).slice(1);
    for (const line of lines) {
      if (!line.trim()) continue;
      const cols = line.split(',');
      rows.set(`${cols[0]}|${cols[3]}`, { sym: cols[0], unix: Number(cols[3]), line });
    }
  };
  add(historyCsv);
  const oldCount = rows.size;
  add(runCsv);
  const sorted = [...rows.values()].sort((a, b) => a.sym.localeCompare(b.sym) || b.unix - a.unix);
  const tmp = historyCsv + '.tmp';
  fs.writeFileSync(tmp, [CSV_HEADER, ...sorted.map(r => r.line)].join('\n') + '\n');
  fs.renameSync(tmp, historyCsv);                     // replace in one step, so it never ends up half-written
  return { total: sorted.length, added: sorted.length - oldCount };
}

// --login: open the site in the bot's own browser and wait for you to sign in and close it
async function loginMode() {
  const context = await chromium.launchPersistentContext(PROFILE_DIR, { headless: false, viewport: null });
  const page = context.pages()[0] || await context.newPage();
  await page.goto(BASE, { waitUntil: 'domcontentloaded' }).catch(() => {});
  log('A browser window is open. Sign in to psxterminal.com there (click "Log In").');
  log('When you are signed in, just CLOSE that browser window. Your sign-in will be remembered.');
  await new Promise(resolve => context.on('close', resolve));
  log('Saved. Now run: npm start');
}

// ---------- main ----------
module.exports = { mergeIntoHistory, toResolution };
if (require.main === module) (async () => {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  let progress = {};
  if (!FRESH && fs.existsSync(PROGRESS_FILE)) {
    progress = JSON.parse(fs.readFileSync(PROGRESS_FILE, 'utf8'));
    log(`Resuming: ${Object.keys(progress).length} stocks already done.`);
  }

  if (LOGIN_MODE) { await loginMode(); return; }

  // same browser profile as --login, so your sign-in is used
  const context = await chromium.launchPersistentContext(PROFILE_DIR, {
    headless: HEADLESS, viewport: { width: 1280, height: 900 }
  });
  const browser = context;                                  // closed at the end
  const page = context.pages()[0] || await context.newPage();
  watchWebSocket(page);

  try {
    let symbols = ONLY || await getKse100Symbols(page);
    log(`Found ${symbols.length} stocks. Candle size: ${INTERVAL_TXT}`);
    if (!symbols.length) throw new Error('No symbols found on the KSE100 page.');

    const failed = [];
    for (let i = 0; i < symbols.length; i++) {
      const sym = symbols[i];
      const tag = `[${i + 1}/${symbols.length}] ${sym}`;
      if (progress[sym]) { log(`${tag}: already done, skipping`); continue; }

      let ok = false;
      for (let attempt = 1; attempt <= RETRIES + 1 && !ok; attempt++) {
        try {
          const r = await scrapeSymbol(page, sym);
          progress[sym] = { resolution: r.resolution, bars: r.bars };
          fs.writeFileSync(PROGRESS_FILE, JSON.stringify(progress));   // save after every stock
          const first = pkt(r.bars[0][0]), last = pkt(r.bars[r.bars.length - 1][0]);
          log(`${tag}: ${r.bars.length} candles (${first} to ${last}) [${r.source}]`);
          ok = true;
        } catch (e) {
          log(`${tag}: attempt ${attempt} failed (${e.message})`);
          await sleep(3000);
        }
      }
      if (!ok) failed.push(sym);
      await sleep(DELAY);
    }

    const total = writeFinalCsv(symbols, progress);
    log(`Done. ${total} rows from ${symbols.filter(s => progress[s]).length} stocks -> ${FINAL_CSV}`);
    const h = mergeIntoHistory();
    log(`History: ${h.added} new rows added, ${h.total} rows in total -> ${HISTORY_CSV}`);
    if (failed.length) {
      fs.writeFileSync(FAILED_FILE, failed.join('\n') + '\n');
      log(`Failed: ${failed.join(', ')}  (saved to ${FAILED_FILE}). Run again to retry them.`);
    } else if (fs.existsSync(FAILED_FILE)) {
      fs.unlinkSync(FAILED_FILE);
    }
  } catch (e) {
    console.error('Bot stopped:', e.message);
    process.exitCode = 1;
  } finally {
    await browser.close();
  }
})();
