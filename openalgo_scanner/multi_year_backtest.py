#!/usr/bin/env python3
"""
BTST Momentum+BB — Multi-Year Backtest
=======================================
Runs the verified Mode B (Close Confirmed) strategy across multiple periods:
  - 1 year:  Jan 2026 – Oct 2026 (already verified)
  - 2 years: Jan 2025 – Oct 2026
  - 3 years: Jan 2024 – Oct 2026
  - Full:    Jul 2023 – Oct 2026 (~3.3 years, after 6-month momentum warmup)

Uses DuckDB direct + numpy BB (ddof=0) — same verified engine.
"""

import time, sys
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import duckdb

DB_PATH = "/Users/ANKUMAR2503/openalgo/db/historify.duckdb"

# Strategy constants (exact copy from verified backtest)
INIT_CASH = 100_000
NORMAL_SIZE = 20_000
HIGH_CONV_SIZE = 60_000
MAX_POSITIONS = 5
SL_PCT = -5.0
HOLD_DAYS = 5
MOM_LOOKBACK = 126
TOP_N = 30
TOP_N_HIGH = 10
MIN_AVG_VOL = 200_000
MIN_PRICE = 10
MIN_VOLUME = 100_000
BB_PERIOD = 20
BB_STD = 1.5
FEES_PCT = 0.00111
FIXED_FEES = 20
END = "2026-10-16"


def load_data():
    conn = duckdb.connect(DB_PATH, read_only=True)
    raw = conn.execute("""
        SELECT symbol, timestamp, open, high, low, close, volume
        FROM market_data WHERE exchange='NSE' AND interval='D'
        ORDER BY symbol, timestamp
    """).fetchdf()
    raw['date'] = pd.to_datetime(raw['timestamp'], unit='s')

    daily = {}
    for sym, grp in raw.groupby('symbol'):
        if sym[0].isdigit() or '-' in sym:
            continue
        df = grp.set_index('date')[['open', 'high', 'low', 'close', 'volume']].sort_index()
        for c in ['open', 'high', 'low', 'close']:
            df[c] = df[c].astype(float)
        df['volume'] = df['volume'].astype(int)
        if len(df) >= MOM_LOOKBACK + 30:
            daily[sym] = df
    del raw

    wraw = conn.execute("""
        SELECT symbol, timestamp, close
        FROM market_data WHERE exchange='NSE' AND interval='W'
        ORDER BY symbol, timestamp
    """).fetchdf()
    wraw['date'] = pd.to_datetime(wraw['timestamp'], unit='s')

    weekly = {}
    for sym, grp in wraw.groupby('symbol'):
        df = grp.set_index('date')[['close']].sort_index()
        df['close'] = df['close'].astype(float)
        if len(df) >= BB_PERIOD + 2:
            weekly[sym] = df
    del wraw
    conn.close()
    return daily, weekly


def precompute_bb(daily, weekly):
    daily_bb, weekly_bb = {}, {}
    for sym, df in daily.items():
        ma = df['close'].rolling(BB_PERIOD).mean()
        std = df['close'].rolling(BB_PERIOD).std(ddof=0)
        daily_bb[sym] = ma + BB_STD * std
    for sym, df in weekly.items():
        ma = df['close'].rolling(BB_PERIOD).mean()
        std = df['close'].rolling(BB_PERIOD).std(ddof=0)
        weekly_bb[sym] = ma + BB_STD * std
    return daily_bb, weekly_bb


def run_backtest(daily, weekly, daily_bb, weekly_bb, start_date):
    ref = daily.get("RELIANCE", list(daily.values())[0])
    dates = ref.index[(ref.index >= start_date) & (ref.index <= END)]

    capital = INIT_CASH
    positions = []
    trades = []
    skipped = 0
    last_month = None
    top30 = set()
    top10 = set()
    top30_sorted = []  # sorted by momentum (highest first) for deterministic iteration

    for date in dates:
        ds = date.strftime("%Y-%m-%d")
        month = ds[:7]

        if month != last_month:
            last_month = month
            scores = []
            for sym, df in daily.items():
                if date not in df.index:
                    continue
                loc = df.index.get_loc(date)
                if loc < MOM_LOOKBACK:
                    continue
                p = float(df['close'].iloc[loc])
                pp = float(df['close'].iloc[loc - MOM_LOOKBACK])
                av = df['volume'].iloc[max(0, loc - 20):loc].mean()
                if pp > 0 and p >= MIN_PRICE and av >= MIN_AVG_VOL:
                    scores.append((sym, (p / pp - 1) * 100))
            scores.sort(key=lambda x: -x[1])
            top30 = set(s for s, _ in scores[:TOP_N])
            top10 = set(s for s, _ in scores[:TOP_N_HIGH])
            top30_sorted = [s for s, _ in scores[:TOP_N]]  # ordered by momentum

        for pos in positions[:]:
            df = daily[pos['sym']]
            if date not in df.index:
                continue
            loc = df.index.get_loc(date)
            td = loc - pos['iloc']
            sl = pos['entry'] * (1 + SL_PCT / 100)

            exited = False
            if float(df['low'].iloc[loc]) <= sl:
                ep = sl; reason = "SL_HIT"; exited = True
            elif td >= HOLD_DAYS:
                ep = float(df['close'].iloc[loc]); reason = "TIME_EXIT"; exited = True

            if exited:
                ec = pos['entry'] * FEES_PCT + FIXED_FEES
                xc = ep * FEES_PCT + FIXED_FEES
                pnl = pos['qty'] * (ep - pos['entry']) - ec - xc
                trades.append({
                    'entry_date': pos['edate'], 'exit_date': ds,
                    'symbol': pos['sym'], 'entry_price': pos['entry'],
                    'exit_price': round(ep, 2), 'qty': pos['qty'],
                    'invested': pos['invested'], 'tier': pos['tier'],
                    'pnl_pct': round((ep - pos['entry']) / pos['entry'] * 100, 2),
                    'pnl_rs': round(pnl), 'days_held': td,
                    'exit_reason': reason, 'fees': round(ec + xc, 2),
                })
                capital += pos['qty'] * ep - xc
                positions.remove(pos)

        if len(positions) >= MAX_POSITIONS:
            continue
        held = {p['sym'] for p in positions}

        for sym in top30_sorted:
            if sym in held or len(positions) >= MAX_POSITIONS:
                continue
            df = daily.get(sym)
            if df is None or date not in df.index:
                continue
            loc = df.index.get_loc(date)
            if loc < BB_PERIOD + 2:
                continue

            bb_series = daily_bb.get(sym)
            if bb_series is None:
                continue
            bb_today = float(bb_series.iloc[loc])
            bb_prev = float(bb_series.iloc[loc - 1])
            if np.isnan(bb_today) or np.isnan(bb_prev):
                continue

            cl_today = float(df['close'].iloc[loc])
            cl_prev = float(df['close'].iloc[loc - 1])
            vol = int(df['volume'].iloc[loc])

            if vol < MIN_VOLUME:
                continue
            if cl_prev > bb_prev:
                continue
            if cl_today <= bb_today:
                continue

            is_top10 = sym in top10
            wk = False
            if is_top10:
                wbb = weekly_bb.get(sym)
                wdf = weekly.get(sym)
                if wbb is not None and wdf is not None:
                    w = wdf[wdf.index <= date]
                    wb = wbb[wbb.index <= date]
                    if len(w) >= 2 and len(wb) >= 2:
                        if not np.isnan(float(wb.iloc[-1])) and not np.isnan(float(wb.iloc[-2])):
                            wk = (float(w['close'].iloc[-1]) > float(wb.iloc[-1]) and
                                  float(w['close'].iloc[-2]) <= float(wb.iloc[-2]))

            hc = is_top10 and wk
            size = HIGH_CONV_SIZE if hc else NORMAL_SIZE
            tier = "TOP10+W" if hc else "NORMAL"

            qty = max(1, int(size / cl_today))
            cost = qty * cl_today + cl_today * FEES_PCT + FIXED_FEES
            if cost > capital:
                skipped += 1
                continue

            capital -= cost
            positions.append({
                'sym': sym, 'entry': round(cl_today, 2), 'qty': qty,
                'invested': round(qty * cl_today, 2), 'edate': ds,
                'iloc': loc, 'tier': tier,
            })

    for pos in positions[:]:
        df = daily[pos['sym']]
        ep = float(df['close'].iloc[-1])
        td = len(df) - 1 - pos['iloc']
        ec = pos['entry'] * FEES_PCT + FIXED_FEES
        xc = ep * FEES_PCT + FIXED_FEES
        pnl = pos['qty'] * (ep - pos['entry']) - ec - xc
        trades.append({
            'entry_date': pos['edate'],
            'exit_date': df.index[-1].strftime("%Y-%m-%d"),
            'symbol': pos['sym'], 'entry_price': pos['entry'],
            'exit_price': round(ep, 2), 'qty': pos['qty'],
            'invested': pos['invested'], 'tier': pos['tier'],
            'pnl_pct': round((ep - pos['entry']) / pos['entry'] * 100, 2),
            'pnl_rs': round(pnl), 'days_held': td,
            'exit_reason': 'STILL_OPEN', 'fees': round(ec + xc, 2),
        })
        capital += pos['qty'] * ep - xc

    return trades, skipped, capital


def analyze(label, trades, capital):
    closed = [t for t in trades if t['exit_reason'] != 'STILL_OPEN']
    if not closed:
        print(f"  {label}: No trades")
        return None

    wins = [t for t in closed if t['pnl_pct'] > 0]
    losses = [t for t in closed if t['pnl_pct'] <= 0]
    sl = [t for t in closed if t['exit_reason'] == 'SL_HIT']
    hc = [t for t in closed if t['tier'] == 'TOP10+W']
    normal = [t for t in closed if t['tier'] == 'NORMAL']
    total_pnl = sum(t['pnl_rs'] for t in closed)
    total_fees = sum(t['fees'] for t in closed)
    gross_win = sum(t['pnl_rs'] for t in wins) if wins else 0
    gross_loss = abs(sum(t['pnl_rs'] for t in losses)) if losses else 1
    pf = gross_win / gross_loss if gross_loss > 0 else 999

    eq = INIT_CASH + np.cumsum([t['pnl_rs'] for t in closed])
    dd = ((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq) * 100).min()
    peak = eq.max()

    wr = len(wins) / len(closed) * 100
    ret = (capital / INIT_CASH - 1) * 100

    hc_pnl = sum(t['pnl_rs'] for t in hc) if hc else 0
    normal_pnl = sum(t['pnl_rs'] for t in normal) if normal else 0

    # Monthly breakdown
    by_month = defaultdict(list)
    for t in closed:
        by_month[t['entry_date'][:7]].append(t)
    winning_months = sum(1 for m in by_month.values() if sum(t['pnl_rs'] for t in m) > 0)

    return {
        'label': label, 'trades': len(closed), 'wins': len(wins), 'wr': wr,
        'sl': len(sl), 'pf': pf, 'dd': dd, 'ret': ret, 'capital': capital,
        'pnl': total_pnl, 'fees': total_fees,
        'normal_trades': len(normal), 'hc_trades': len(hc),
        'normal_pnl': normal_pnl, 'hc_pnl': hc_pnl,
        'avg_win': np.mean([t['pnl_pct'] for t in wins]) if wins else 0,
        'avg_loss': np.mean([t['pnl_pct'] for t in losses]) if losses else 0,
        'peak': peak, 'months': len(by_month), 'winning_months': winning_months,
    }


if __name__ == "__main__":
    print("=" * 100)
    print("  BTST MOMENTUM + BB — MULTI-YEAR BACKTEST")
    print("  Strategy: Top30 Momentum + BB(20,1.5) Close Confirmed + SL -5% + 5d hold")
    print("  Capital: ₹1,00,000 | Verified engine (DuckDB + numpy)")
    print("=" * 100)

    t0 = time.time()
    print("\n  Loading data from DuckDB...", flush=True)
    daily, weekly = load_data()
    daily_bb, weekly_bb = precompute_bb(daily, weekly)
    print(f"  Loaded {len(daily)} stocks ({time.time()-t0:.1f}s)")

    periods = [
        ("1 Year (Jan 2026 – Oct 2026)", "2026-01-01"),
        ("2 Years (Jan 2025 – Oct 2026)", "2025-01-01"),
        ("3 Years (Jan 2024 – Oct 2026)", "2024-01-01"),
        ("Full Data (~3.3yr, Jul 2023 – Oct 2026)", "2023-07-01"),
    ]

    results = []
    for label, start in periods:
        print(f"\n  Running: {label}...", flush=True)
        t1 = time.time()
        trades, skipped, capital = run_backtest(daily, weekly, daily_bb, weekly_bb, start)
        r = analyze(label, trades, capital)
        if r:
            results.append(r)
            # Save trades CSV
            tag = label.split("(")[0].strip().replace(" ", "_").lower()
            pd.DataFrame(trades).to_csv(f"openalgo_scanner/backtest_{tag}.csv", index=False)
        print(f"    Done in {time.time()-t1:.1f}s")

    # Print comparison
    print(f"\n\n{'=' * 100}")
    print(f"  MULTI-YEAR COMPARISON")
    print(f"{'=' * 100}")
    print(f"  {'Period':<40} {'Trades':<8} {'WR%':<7} {'PF':<6} {'MaxDD':<8} {'Return':<10} {'Final ₹':<12} {'Normal P&L':<12} {'HC P&L'}")
    print(f"  {'─'*40} {'─'*8} {'─'*7} {'─'*6} {'─'*8} {'─'*10} {'─'*12} {'─'*12} {'─'*10}")

    for r in results:
        print(f"  {r['label']:<40} {r['trades']:<8} {r['wr']:.1f}% {r['pf']:.2f}  {r['dd']:.1f}%  {r['ret']:>+7.1f}%  ₹{r['capital']:>10,.0f} ₹{r['normal_pnl']:>+10,} ₹{r['hc_pnl']:>+8,}")

    # Detailed per-period
    for r in results:
        print(f"\n  {'━'*90}")
        print(f"  {r['label']}")
        print(f"  {'━'*90}")
        print(f"  Trades: {r['trades']} closed | Wins: {r['wins']} ({r['wr']:.1f}%) | SL: {r['sl']}")
        print(f"  Avg win: {r['avg_win']:+.2f}% | Avg loss: {r['avg_loss']:+.2f}% | Win/Loss: {abs(r['avg_win']/r['avg_loss']):.2f}x")
        print(f"  Profit Factor: {r['pf']:.2f} | Max Drawdown: {r['dd']:.2f}%")
        print(f"  Normal: {r['normal_trades']} trades → ₹{r['normal_pnl']:+,}")
        print(f"  HC:     {r['hc_trades']} trades → ₹{r['hc_pnl']:+,}")
        print(f"  Fees:   ₹{r['fees']:,}")
        print(f"  Months: {r['months']} total, {r['winning_months']} winning ({r['winning_months']/r['months']*100:.0f}%)")
        print(f"  Return: ₹{INIT_CASH:,} → ₹{r['capital']:,.0f} ({r['ret']:+.1f}%)")
        print(f"  Peak equity: ₹{r['peak']:,.0f}")

    print(f"\n  Total time: {time.time()-t0:.0f}s")
    print("=" * 100)
