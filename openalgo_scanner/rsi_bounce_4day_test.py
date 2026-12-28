#!/usr/bin/env python3
"""
RSI Bounce: 4-day vs 7-day max hold comparison
===============================================
Fetches fresh data from Delta Exchange API, runs both hold periods,
compares results side by side.
"""

import json, time, requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ─── Delta Exchange API data fetch ────────────────────────────────
DELTA_API = "https://api.india.delta.exchange"
COINS = [
    "BTCUSDFUT", "ETHUSDFUT", "SOLUSDFUT", "XRPUSDFUT", "DOGEUSDFUT",
    "AVAXUSDFUT", "ADAUSDFUT", "LINKUSDFUT", "DOTUSDFUT", "NEARUSDFUT",
    "SUIUSDFUT", "INJUSDFUT", "ARBUSDFUT", "APTUSDFUT",
    # BNB and PAXG not on Delta — skip
]

# Map to Delta Exchange product symbols
DELTA_SYMBOL_MAP = {
    "BTCUSDFUT": "BTCUSD", "ETHUSDFUT": "ETHUSD", "SOLUSDFUT": "SOLUSD",
    "XRPUSDFUT": "XRPUSD", "DOGEUSDFUT": "DOGEUSD", "AVAXUSDFUT": "AVAXUSD",
    "ADAUSDFUT": "ADAUSD", "LINKUSDFUT": "LINKUSD", "DOTUSDFUT": "DOTUSD",
    "NEARUSDFUT": "NEARUSD", "SUIUSDFUT": "SUIUSD", "INJUSDFUT": "INJUSD",
    "ARBUSDFUT": "ARBUSD", "APTUSDFUT": "APTUSD",
}

CONTRACT_QTY_RSI = {
    "BTCUSDFUT": 2, "ETHUSDFUT": 5, "SOLUSDFUT": 1,
    "XRPUSDFUT": 100, "AVAXUSDFUT": 5, "ADAUSDFUT": 200, "DOGEUSDFUT": 500,
    "LINKUSDFUT": 10, "DOTUSDFUT": 20, "NEARUSDFUT": 20, "SUIUSDFUT": 40,
    "INJUSDFUT": 5, "ARBUSDFUT": 100, "APTUSDFUT": 10,
}

CONTRACT_VALUE = {"BTCUSDFUT": 0.001, "ETHUSDFUT": 0.01}


def get_cv(sym):
    return CONTRACT_VALUE.get(sym, 1.0)


def fetch_delta_candles(symbol, resolution="1d", start_days_ago=400):
    """Fetch daily candles from Delta Exchange."""
    delta_sym = DELTA_SYMBOL_MAP.get(symbol, symbol.replace("FUT", ""))
    
    # Get product ID first
    try:
        resp = requests.get(f"{DELTA_API}/v2/products", timeout=10)
        products = resp.json().get("result", [])
        pid = None
        for p in products:
            if p.get("symbol") == delta_sym:
                pid = p["id"]
                break
        if not pid:
            # Try with PERP suffix
            for p in products:
                if p.get("symbol") == f"{delta_sym}PERP" or delta_sym in str(p.get("symbol", "")):
                    pid = p["id"]
                    delta_sym = p["symbol"]
                    break
        if not pid:
            return None
    except Exception as e:
        print(f"    Error getting product for {symbol}: {e}")
        return None

    # Fetch candles
    end_ts = int(time.time())
    start_ts = end_ts - (start_days_ago * 86400)
    
    all_candles = []
    current_start = start_ts
    
    while current_start < end_ts:
        try:
            params = {
                "resolution": resolution,
                "symbol": delta_sym,
                "start": current_start,
                "end": min(current_start + 500 * 86400, end_ts),
            }
            resp = requests.get(f"{DELTA_API}/v2/history/candles", params=params, timeout=15)
            data = resp.json().get("result", [])
            if not data:
                break
            all_candles.extend(data)
            current_start = max(c["time"] for c in data) + 86400
            time.sleep(0.3)
        except Exception as e:
            print(f"    Error fetching candles for {symbol}: {e}")
            break

    if not all_candles:
        return None

    rows = []
    seen = set()
    for c in all_candles:
        ts = c["time"]
        if ts in seen:
            continue
        seen.add(ts)
        rows.append({
            "date": pd.Timestamp(ts, unit="s"),
            "open": float(c["open"]),
            "high": float(c["high"]),
            "low": float(c["low"]),
            "close": float(c["close"]),
            "volume": float(c.get("volume", 0)),
        })

    df = pd.DataFrame(rows).set_index("date").sort_index()
    return df


def compute_rsi(closes, period=2):
    delta = closes.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_sma(closes, period=200):
    return closes.rolling(period).mean()


# ─── RSI Bounce Backtest ──────────────────────────────────────────
def run_rsi_bounce(crypto_data, start_date, end_date, max_hold_days=7, label=""):
    RSI_PERIOD = 2
    RSI_ENTRY = 10
    RSI_EXIT = 65
    SMA_PERIOD = 200
    EMERGENCY_SL_PCT = -15.0
    MAX_POSITIONS = 3

    universe = sorted(crypto_data.keys())

    # Use BTC as reference for trading dates
    ref = crypto_data.get("BTCUSDFUT")
    if ref is None:
        print(f"  No BTC data!")
        return []
    
    dates = ref.index[(ref.index >= start_date) & (ref.index <= end_date)]
    positions = []
    trades = []

    for date in dates:
        ds = date.strftime("%Y-%m-%d")

        # Check exits first
        for pos in positions[:]:
            df = crypto_data[pos['sym']]
            if date not in df.index:
                continue
            loc = df.index.get_loc(date)
            close = df['close'].astype(float)
            current_price = float(close.iloc[loc])
            days_held = (date - pd.Timestamp(pos['entry_date'])).days

            rsi = compute_rsi(close.iloc[:loc + 1], RSI_PERIOD)
            current_rsi = float(rsi.iloc[-1]) if not np.isnan(float(rsi.iloc[-1])) else 50

            low = float(df['low'].iloc[loc])
            sl_price = pos['entry'] * (1 + EMERGENCY_SL_PCT / 100)

            exit_reason = None
            exit_price = current_price

            # Exit priority: RSI target > Time exit > SL
            if current_rsi > RSI_EXIT:
                exit_reason = f"RSI_EXIT (RSI={current_rsi:.1f})"
                exit_price = current_price
            elif days_held >= max_hold_days:
                exit_reason = f"TIME_EXIT ({days_held}d)"
                exit_price = current_price
            elif low <= sl_price:
                exit_reason = "EMERGENCY_SL"
                exit_price = sl_price

            if exit_reason:
                cv = get_cv(pos['sym'])
                pnl_usd = pos['qty'] * cv * (exit_price - pos['entry'])
                pnl_pct = (exit_price / pos['entry'] - 1) * 100
                trades.append({
                    'entry_date': pos['entry_date'], 'exit_date': ds,
                    'symbol': pos['sym'], 'entry_price': round(pos['entry'], 4),
                    'exit_price': round(exit_price, 4), 'qty': pos['qty'],
                    'pnl_pct': round(pnl_pct, 2), 'pnl_usd': round(pnl_usd, 2),
                    'days_held': days_held, 'exit_reason': exit_reason,
                    'rsi_entry': pos.get('rsi_entry', 0),
                })
                positions.remove(pos)

        # Check entries
        if len(positions) >= MAX_POSITIONS:
            continue
        held = {p['sym'] for p in positions}

        for sym in universe:
            if sym in held or len(positions) >= MAX_POSITIONS:
                continue
            df = crypto_data.get(sym)
            if df is None or date not in df.index:
                continue
            loc = df.index.get_loc(date)
            if loc < SMA_PERIOD + 10:
                continue

            close = df['close'].astype(float)
            current_price = float(close.iloc[loc])

            rsi = compute_rsi(close.iloc[:loc + 1], RSI_PERIOD)
            sma = compute_sma(close.iloc[:loc + 1], SMA_PERIOD)

            current_rsi = float(rsi.iloc[-1]) if len(rsi) > 0 and not np.isnan(float(rsi.iloc[-1])) else 50
            current_sma = float(sma.iloc[-1]) if len(sma) > 0 and not np.isnan(float(sma.iloc[-1])) else 0

            if current_rsi < RSI_ENTRY and current_price > current_sma:
                qty = CONTRACT_QTY_RSI.get(sym, 1)
                positions.append({
                    'sym': sym, 'entry': current_price, 'qty': qty,
                    'entry_date': ds, 'rsi_entry': round(current_rsi, 2),
                })

    # Close remaining
    for pos in positions[:]:
        df = crypto_data[pos['sym']]
        ep = float(df['close'].iloc[-1])
        days_held = (df.index[-1] - pd.Timestamp(pos['entry_date'])).days
        cv = get_cv(pos['sym'])
        pnl_usd = pos['qty'] * cv * (ep - pos['entry'])
        pnl_pct = (ep / pos['entry'] - 1) * 100
        trades.append({
            'entry_date': pos['entry_date'], 'exit_date': df.index[-1].strftime("%Y-%m-%d"),
            'symbol': pos['sym'], 'entry_price': round(pos['entry'], 4),
            'exit_price': round(ep, 4), 'qty': pos['qty'],
            'pnl_pct': round(pnl_pct, 2), 'pnl_usd': round(pnl_usd, 2),
            'days_held': days_held, 'exit_reason': 'STILL_OPEN',
            'rsi_entry': pos.get('rsi_entry', 0),
        })

    return trades


def print_comparison(trades_7d, trades_4d):
    """Print side-by-side comparison."""
    
    for label, trades in [("7-DAY MAX HOLD (current)", trades_7d), ("4-DAY MAX HOLD (proposed)", trades_4d)]:
        closed = [t for t in trades if t['exit_reason'] != 'STILL_OPEN']
        
        print(f"\n{'━' * 120}")
        print(f"  RSI BOUNCE — {label}")
        print(f"{'━' * 120}")
        
        if not closed:
            print(f"  No closed trades")
            continue

        print(f"  {'#':<3} {'Symbol':<14} {'Entry Date':<12} {'Entry $':<12} {'Exit Date':<12} {'Exit $':<12} {'P&L %':<8} {'P&L $':<10} {'Days':<5} {'Exit Reason'}")
        print(f"  {'─'*3} {'─'*14} {'─'*12} {'─'*12} {'─'*12} {'─'*12} {'─'*8} {'─'*10} {'─'*5} {'─'*20}")

        total_pnl = 0
        wins = 0
        sl_hits = 0
        rsi_exits = 0
        time_exits = 0
        total_pnl_by_exit = {"RSI": 0, "TIME": 0, "SL": 0}
        
        for i, t in enumerate(closed, 1):
            icon = '🟢' if t['pnl_usd'] > 0 else '🔴'
            total_pnl += t['pnl_usd']
            if t['pnl_usd'] > 0:
                wins += 1
            if "RSI_EXIT" in t['exit_reason']:
                rsi_exits += 1
                total_pnl_by_exit["RSI"] += t['pnl_usd']
            elif "TIME_EXIT" in t['exit_reason']:
                time_exits += 1
                total_pnl_by_exit["TIME"] += t['pnl_usd']
            elif "SL" in t['exit_reason']:
                sl_hits += 1
                total_pnl_by_exit["SL"] += t['pnl_usd']
            print(f"  {i:<3} {icon} {t['symbol']:<12} {t['entry_date']:<12} ${t['entry_price']:>10.4f} {t['exit_date']:<12} ${t['exit_price']:>10.4f} {t['pnl_pct']:>+6.1f}% ${t['pnl_usd']:>+8.2f} {t['days_held']:>4}d {t['exit_reason']}")

        n = len(closed)
        avg_hold = sum(t['days_held'] for t in closed) / n if n else 0
        avg_win = np.mean([t['pnl_usd'] for t in closed if t['pnl_usd'] > 0]) if wins else 0
        avg_loss = np.mean([t['pnl_usd'] for t in closed if t['pnl_usd'] <= 0]) if (n - wins) else 0
        
        print(f"  {'─'*120}")
        print(f"  Total: {n} trades | Wins: {wins} ({wins/n*100:.0f}%) | Losses: {n-wins} | P&L: ${total_pnl:+,.2f}")
        print(f"  Avg hold: {avg_hold:.1f} days | Avg win: ${avg_win:+.2f} | Avg loss: ${avg_loss:+.2f}")
        print(f"  By exit type: RSI exits={rsi_exits} (${total_pnl_by_exit['RSI']:+.2f}) | Time exits={time_exits} (${total_pnl_by_exit['TIME']:+.2f}) | SL hits={sl_hits} (${total_pnl_by_exit['SL']:+.2f})")

    # ─── Summary comparison ───
    c7 = [t for t in trades_7d if t['exit_reason'] != 'STILL_OPEN']
    c4 = [t for t in trades_4d if t['exit_reason'] != 'STILL_OPEN']
    
    pnl7 = sum(t['pnl_usd'] for t in c7)
    pnl4 = sum(t['pnl_usd'] for t in c4)
    w7 = sum(1 for t in c7 if t['pnl_usd'] > 0)
    w4 = sum(1 for t in c4 if t['pnl_usd'] > 0)
    te7 = sum(1 for t in c7 if "TIME_EXIT" in t['exit_reason'])
    te4 = sum(1 for t in c4 if "TIME_EXIT" in t['exit_reason'])
    te7_pnl = sum(t['pnl_usd'] for t in c7 if "TIME_EXIT" in t['exit_reason'])
    te4_pnl = sum(t['pnl_usd'] for t in c4 if "TIME_EXIT" in t['exit_reason'])
    
    print(f"\n{'━' * 120}")
    print(f"  COMPARISON SUMMARY: 4-DAY vs 7-DAY MAX HOLD")
    print(f"{'━' * 120}")
    print(f"  {'Metric':<30} {'7-day (current)':<25} {'4-day (proposed)':<25} {'Difference'}")
    print(f"  {'─'*30} {'─'*25} {'─'*25} {'─'*20}")
    print(f"  {'Total trades':<30} {len(c7):<25} {len(c4):<25} {len(c4)-len(c7):+d}")
    print(f"  {'Win rate':<30} {w7/len(c7)*100 if c7 else 0:<24.0f}% {w4/len(c4)*100 if c4 else 0:<24.0f}% {(w4/len(c4)*100 if c4 else 0)-(w7/len(c7)*100 if c7 else 0):+.0f}%")
    print(f"  {'Total P&L':<30} ${pnl7:<24.2f} ${pnl4:<24.2f} ${pnl4-pnl7:+.2f}")
    print(f"  {'Time exits':<30} {te7:<25} {te4:<25} {te4-te7:+d}")
    print(f"  {'Time exit P&L':<30} ${te7_pnl:<24.2f} ${te4_pnl:<24.2f} ${te4_pnl-te7_pnl:+.2f}")
    
    avg7 = sum(t['days_held'] for t in c7) / len(c7) if c7 else 0
    avg4 = sum(t['days_held'] for t in c4) / len(c4) if c4 else 0
    print(f"  {'Avg hold days':<30} {avg7:<25.1f} {avg4:<25.1f} {avg4-avg7:+.1f}")
    
    print(f"\n  Verdict: {'4-day is BETTER' if pnl4 > pnl7 else '7-day is BETTER'} by ${abs(pnl4-pnl7):.2f}")
    print(f"{'━' * 120}")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 120)
    print("  CRYPTO RSI BOUNCE: 4-DAY vs 7-DAY MAX HOLD TEST")
    print("  Data source: Delta Exchange API (daily candles)")
    print("=" * 120)

    # Fetch data
    print("\n  Fetching data from Delta Exchange...")
    crypto_data = {}
    for sym in COINS:
        print(f"    {sym}...", end=" ", flush=True)
        df = fetch_delta_candles(sym, start_days_ago=400)
        if df is not None and len(df) > 200:
            crypto_data[sym] = df
            print(f"{len(df)} days ({df.index[0].date()} to {df.index[-1].date()})")
        else:
            print(f"SKIPPED (insufficient data: {len(df) if df is not None else 0} days)")

    print(f"\n  Loaded {len(crypto_data)} coins with 200+ days of data")

    if not crypto_data:
        print("  ERROR: No data loaded. Check API connectivity.")
        exit(1)

    # Save data for reuse
    save_data = {}
    for sym, df in crypto_data.items():
        save_data[sym] = df.to_dict(orient="index")
        # Convert Timestamps to strings for JSON
        save_data[sym] = {k.isoformat(): v for k, v in save_data[sym].items()}
    
    with open("/tmp/crypto_delta_data.json", "w") as f:
        json.dump(save_data, f)
    print("  Saved data to /tmp/crypto_delta_data.json")

    # Run backtests
    start = "2026-01-01"
    end = datetime.now().strftime("%Y-%m-%d")
    
    print(f"\n  Running RSI Bounce with 7-day max hold (current)...")
    trades_7d = run_rsi_bounce(crypto_data, start, end, max_hold_days=7)
    
    print(f"  Running RSI Bounce with 4-day max hold (proposed)...")
    trades_4d = run_rsi_bounce(crypto_data, start, end, max_hold_days=4)

    # Also test 5-day and 3-day for completeness
    print(f"  Running RSI Bounce with 5-day max hold...")
    trades_5d = run_rsi_bounce(crypto_data, start, end, max_hold_days=5)
    
    print(f"  Running RSI Bounce with 3-day max hold...")
    trades_3d = run_rsi_bounce(crypto_data, start, end, max_hold_days=3)

    # Print main comparison
    print_comparison(trades_7d, trades_4d)

    # Also show 3d and 5d summary
    print(f"\n{'━' * 120}")
    print(f"  ALL HOLD PERIODS COMPARISON")
    print(f"{'━' * 120}")
    
    for days, trades in [(3, trades_3d), (4, trades_4d), (5, trades_5d), (7, trades_7d)]:
        closed = [t for t in trades if t['exit_reason'] != 'STILL_OPEN']
        if not closed:
            print(f"  {days}-day: No trades")
            continue
        pnl = sum(t['pnl_usd'] for t in closed)
        wins = sum(1 for t in closed if t['pnl_usd'] > 0)
        n = len(closed)
        avg_hold = sum(t['days_held'] for t in closed) / n
        rsi_exits = sum(1 for t in closed if "RSI_EXIT" in t['exit_reason'])
        time_exits = sum(1 for t in closed if "TIME_EXIT" in t['exit_reason'])
        sl_hits = sum(1 for t in closed if "SL" in t['exit_reason'])
        print(f"  {days}-day hold: {n} trades | WR {wins/n*100:.0f}% | P&L ${pnl:+.2f} | Avg hold {avg_hold:.1f}d | RSI exits {rsi_exits} | Time exits {time_exits} | SL {sl_hits}")
    
    print(f"{'━' * 120}")
