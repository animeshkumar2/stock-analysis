#!/usr/bin/env python3
"""
Find BTST BB Crossover signals from June 18, 2026 onwards
===========================================================
Replicates the deployed_btst_v2.py logic to find all signals
from June 18 with their buying prices (BB cross level).

Filters checked:
1. Daily BB(20, 1.5) crossover - Close > Upper BB today, Close <= Upper BB yesterday
2. Weekly BB(20, 1.5) crossover - For high conviction (Top10 + weekly cross)
3. Top 30 Momentum (126-day lookback)
4. Volume > 100,000
"""

import sys
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import pandas as pd
import duckdb

DB_PATH = "/Users/ANKUMAR2503/openalgo/db/historify.duckdb"

# Strategy constants (from deployed_btst_v2.py)
MOM_LOOKBACK = 126
TOP_N = 30
TOP_N_HIGH = 10
MIN_AVG_VOL = 200_000
MIN_PRICE = 10
MIN_VOLUME = 100_000
BB_PERIOD = 20
BB_STD = 1.5

# Date range to scan
START_DATE = "2026-06-18"
END_DATE = datetime.now().strftime("%Y-%m-%d")


def load_data():
    """Load all data from DuckDB."""
    print(f"  Loading data from DuckDB: {DB_PATH}")
    conn = duckdb.connect(DB_PATH, read_only=True)
    
    # Daily data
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

    # Weekly data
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
    
    print(f"  Loaded {len(daily)} daily stocks, {len(weekly)} weekly stocks")
    return daily, weekly


def compute_bb(series, period=BB_PERIOD, std_mult=BB_STD):
    """Compute Bollinger Band upper."""
    ma = series.rolling(period).mean()
    std = series.rolling(period).std(ddof=0)
    return ma + std_mult * std


def precompute_bb(daily, weekly):
    """Pre-compute BB for all stocks."""
    daily_bb, weekly_bb = {}, {}
    for sym, df in daily.items():
        daily_bb[sym] = compute_bb(df['close'])
    for sym, df in weekly.items():
        weekly_bb[sym] = compute_bb(df['close'])
    return daily_bb, weekly_bb


def find_signals(daily, weekly, daily_bb, weekly_bb):
    """Find all BB crossover signals from June 18, 2026."""
    print(f"\n  Scanning for signals from {START_DATE} to {END_DATE}...")
    
    # Get reference dates
    ref = daily.get("RELIANCE", list(daily.values())[0])
    start_dt = pd.Timestamp(START_DATE)
    end_dt = pd.Timestamp(END_DATE)
    dates = ref.index[(ref.index >= start_dt) & (ref.index <= end_dt)]
    
    print(f"  Trading days to scan: {len(dates)}")
    
    all_signals = []
    last_month = None
    top30 = set()
    top10 = set()
    top30_sorted = []
    
    for date in dates:
        ds = date.strftime("%Y-%m-%d")
        month = ds[:7]
        
        # Recompute momentum rankings monthly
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
                    momentum = (p / pp - 1) * 100
                    scores.append((sym, momentum))
            scores.sort(key=lambda x: -x[1])
            top30 = set(s for s, _ in scores[:TOP_N])
            top10 = set(s for s, _ in scores[:TOP_N_HIGH])
            top30_sorted = [(s, m) for s, m in scores[:TOP_N]]
        
        # Check each stock in top 30 for BB crossover
        for rank, (sym, momentum) in enumerate(top30_sorted, 1):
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
            
            # Volume filter
            if vol < MIN_VOLUME:
                continue
            
            # BB crossover check: prev close <= prev BB AND today close > today BB
            if cl_prev > bb_prev:
                continue  # Was already above BB
            if cl_today <= bb_today:
                continue  # Not crossing above
            
            # --- SIGNAL FOUND ---
            is_top10 = sym in top10
            weekly_cross = False
            weekly_bb_level = None
            
            # Check weekly BB crossover for high conviction
            if is_top10:
                wbb = weekly_bb.get(sym)
                wdf = weekly.get(sym)
                if wbb is not None and wdf is not None:
                    w = wdf[wdf.index <= date]
                    wb = wbb[wbb.index <= date]
                    if len(w) >= 2 and len(wb) >= 2:
                        wbb_today = float(wb.iloc[-1])
                        wbb_prev = float(wb.iloc[-2])
                        wcl_today = float(w['close'].iloc[-1])
                        wcl_prev = float(w['close'].iloc[-2])
                        if not np.isnan(wbb_today) and not np.isnan(wbb_prev):
                            weekly_cross = (wcl_today > wbb_today and wcl_prev <= wbb_prev)
                            weekly_bb_level = wbb_today
            
            high_conviction = is_top10 and weekly_cross
            tier = "TOP10+W" if high_conviction else "NORMAL"
            
            signal = {
                'date': ds,
                'symbol': sym,
                'rank': rank,
                'momentum_pct': round(momentum, 2),
                'close_price': round(cl_today, 2),
                'daily_bb_level': round(bb_today, 2),
                'prev_close': round(cl_prev, 2),
                'prev_bb_level': round(bb_prev, 2),
                'volume': vol,
                'tier': tier,
                'is_top10': is_top10,
                'weekly_bb_cross': weekly_cross,
                'weekly_bb_level': round(weekly_bb_level, 2) if weekly_bb_level else None,
                'buy_price_bb_cross': round(bb_today, 2),  # This is the BB level at crossover
            }
            all_signals.append(signal)
    
    return all_signals


def main():
    print("=" * 100)
    print("  BTST BB CROSSOVER SIGNALS FINDER")
    print(f"  Date Range: {START_DATE} to {END_DATE}")
    print("  Filters: Top30 Momentum + Daily BB(20,1.5) + Volume > 100K")
    print("=" * 100)
    
    # Load data
    daily, weekly = load_data()
    
    # Precompute BB
    print("\n  Computing Bollinger Bands...")
    daily_bb, weekly_bb = precompute_bb(daily, weekly)
    
    # Find signals
    signals = find_signals(daily, weekly, daily_bb, weekly_bb)
    
    # Results
    print(f"\n{'=' * 100}")
    print(f"  SIGNALS FOUND: {len(signals)}")
    print(f"{'=' * 100}")
    
    if signals:
        # Group by date
        by_date = defaultdict(list)
        for s in signals:
            by_date[s['date']].append(s)
        
        for dt in sorted(by_date.keys()):
            day_signals = by_date[dt]
            print(f"\n  📅 {dt} — {len(day_signals)} signal(s)")
            print(f"  {'Symbol':<12} {'Rank':<5} {'Tier':<10} {'Close':<10} {'Daily BB':<10} {'Weekly BB':<10} {'Volume':<12} {'Mom%'}")
            print(f"  {'─'*12} {'─'*5} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*12} {'─'*8}")
            
            for s in sorted(day_signals, key=lambda x: x['rank']):
                wbb = f"₹{s['weekly_bb_level']:,.2f}" if s['weekly_bb_level'] else "—"
                tier_icon = "🔥" if s['tier'] == 'TOP10+W' else "📊"
                print(f"  {tier_icon} {s['symbol']:<10} #{s['rank']:<4} {s['tier']:<10} "
                      f"₹{s['close_price']:>8,.2f} ₹{s['daily_bb_level']:>8,.2f} {wbb:>10} "
                      f"{s['volume']:>10,}  {s['momentum_pct']:+.1f}%")
        
        # Save to CSV
        df = pd.DataFrame(signals)
        output_file = "openalgo_scanner/signals_june18_onwards.csv"
        df.to_csv(output_file, index=False)
        print(f"\n  💾 Saved {len(signals)} signals to {output_file}")
        
        # Summary
        hc_signals = [s for s in signals if s['tier'] == 'TOP10+W']
        normal_signals = [s for s in signals if s['tier'] == 'NORMAL']
        
        print(f"\n  📊 SUMMARY:")
        print(f"     Total Signals: {len(signals)}")
        print(f"     High Conviction (Top10+Weekly): {len(hc_signals)}")
        print(f"     Normal: {len(normal_signals)}")
        print(f"     Unique Stocks: {len(set(s['symbol'] for s in signals))}")
        print(f"     Trading Days with Signals: {len(by_date)}")
    else:
        print("\n  No signals found in the date range.")
    
    print("\n" + "=" * 100)


if __name__ == "__main__":
    main()
