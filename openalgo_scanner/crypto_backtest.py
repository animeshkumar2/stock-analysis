#!/usr/bin/env python3
"""
Crypto Strategy Backtests — Exact Deployed Parameters
=====================================================
Strategy 1: Crypto Mom+BB (30d momentum ranking + BB(20,1.5) breakout)
Strategy 2: Crypto RSI Bounce (RSI(2)<10 + SMA(200) filter)

Both use: Yahoo Finance daily data, same 15-coin universe as deployed.
Deterministic: momentum rank ordering (same as deployed).
"""

import pickle, time
from datetime import datetime, timedelta
from collections import defaultdict
import numpy as np
import pandas as pd

# Load crypto data
with open('/tmp/crypto_delta_data.json') as f:
    import json as _json
    raw = _json.load(f)
    crypto_data = {}
    for sym, rows in raw.items():
        df = pd.DataFrame.from_dict(rows, orient="index")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        for c in ["open","high","low","close","volume"]:
            if c in df.columns: df[c] = df[c].astype(float)
        crypto_data[sym] = df

# ═══════════════════════════════════════════════════════════════════
# COMMON PARAMETERS
# ═══════════════════════════════════════════════════════════════════
UNIVERSE = list(crypto_data.keys())
INIT_CASH = 10000  # $10K for crypto

# Position sizing (from deployed strategy)
CONTRACT_QTY_MOMBB = {
    "BTCUSDFUT": 3, "ETHUSDFUT": 8, "SOLUSDFUT": 2, "BNBUSDFUT": 1,
    "XRPUSDFUT": 150, "AVAXUSDFUT": 8, "ADAUSDFUT": 300, "DOGEUSDFUT": 800,
    "LINKUSDFUT": 15, "DOTUSDFUT": 30, "NEARUSDFUT": 30, "SUIUSDFUT": 60,
    "INJUSDFUT": 8, "ARBUSDFUT": 150, "APTUSDFUT": 15,
}
CONTRACT_QTY_RSI = {
    "BTCUSDFUT": 2, "ETHUSDFUT": 5, "SOLUSDFUT": 1, "BNBUSDFUT": 1,
    "XRPUSDFUT": 100, "AVAXUSDFUT": 5, "ADAUSDFUT": 200, "DOGEUSDFUT": 500,
    "LINKUSDFUT": 10, "DOTUSDFUT": 20, "NEARUSDFUT": 20, "SUIUSDFUT": 40,
    "INJUSDFUT": 5, "ARBUSDFUT": 100, "APTUSDFUT": 10,
}
# Contract value multiplier (BTC=0.001, ETH=0.01, others=1.0)
CONTRACT_VALUE = {
    "BTCUSDFUT": 0.001, "ETHUSDFUT": 0.01,
}


def get_cv(sym):
    return CONTRACT_VALUE.get(sym, 1.0)


def compute_bb(closes, period=20, std_dev=1.5):
    ma = closes.rolling(period).mean()
    std = closes.rolling(period).std(ddof=0)
    return ma + std_dev * std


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


# ═══════════════════════════════════════════════════════════════════
# STRATEGY 1: CRYPTO MOM+BB
# ═══════════════════════════════════════════════════════════════════
def run_crypto_mombb(start_date, end_date):
    MOM_LOOKBACK = 30
    TOP_N = 5
    BB_PERIOD = 20
    BB_STD = 1.5
    SL_PCT = -5.0
    HOLD_DAYS = 5  # calendar days
    MAX_POSITIONS = 3

    # Get all trading dates from BTC
    ref = crypto_data["BTCUSDFUT"]
    dates = ref.index[(ref.index >= start_date) & (ref.index <= end_date)]

    positions = []
    trades = []
    last_ranking_date = None
    top5 = []

    for date in dates:
        ds = date.strftime("%Y-%m-%d")

        # Refresh momentum ranking every day (deployed does every 24h)
        scores = []
        for sym, df in crypto_data.items():
            if date not in df.index:
                continue
            loc = df.index.get_loc(date)
            if loc < MOM_LOOKBACK + 5:
                continue
            curr = float(df['close'].iloc[loc])
            prev = float(df['close'].iloc[loc - MOM_LOOKBACK])
            if prev > 0:
                mom = (curr / prev - 1) * 100
                scores.append((sym, mom))
        scores.sort(key=lambda x: -x[1])
        top5 = [s for s, _ in scores[:TOP_N]]

        # Check exits
        for pos in positions[:]:
            df = crypto_data[pos['sym']]
            if date not in df.index:
                continue
            loc = df.index.get_loc(date)
            current_price = float(df['close'].iloc[loc])
            days_held = (date - pd.Timestamp(pos['entry_date'])).days

            sl_price = pos['entry'] * (1 + SL_PCT / 100)
            low = float(df['low'].iloc[loc])

            exit_reason = None
            exit_price = current_price

            if low <= sl_price:
                exit_reason = "SL_HIT"
                exit_price = sl_price
            elif days_held >= HOLD_DAYS:
                exit_reason = "TIME_EXIT"
                exit_price = current_price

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
                    'momentum': pos.get('momentum', 0),
                })
                positions.remove(pos)

        # Check entries (only top-5 momentum, BB crossover)
        if len(positions) >= MAX_POSITIONS:
            continue
        held = {p['sym'] for p in positions}

        for sym in top5:
            if sym in held or len(positions) >= MAX_POSITIONS:
                continue
            df = crypto_data.get(sym)
            if df is None or date not in df.index:
                continue
            loc = df.index.get_loc(date)
            if loc < BB_PERIOD + 2:
                continue

            close = df['close'].astype(float)
            bb = compute_bb(close.iloc[:loc + 1], BB_PERIOD, BB_STD)
            if len(bb) < 2 or np.isnan(float(bb.iloc[-1])) or np.isnan(float(bb.iloc[-2])):
                continue

            bb_today = float(bb.iloc[-1])
            bb_prev = float(bb.iloc[-2])
            cl_today = float(close.iloc[loc])
            cl_prev = float(close.iloc[loc - 1])

            if cl_prev > bb_prev:
                continue
            if cl_today <= bb_today:
                continue

            # Entry!
            qty = CONTRACT_QTY_MOMBB.get(sym, 1)
            mom = next((m for s, m in scores if s == sym), 0)
            positions.append({
                'sym': sym, 'entry': cl_today, 'qty': qty,
                'entry_date': ds, 'momentum': round(mom, 2),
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
            'momentum': pos.get('momentum', 0),
        })

    return trades


# ═══════════════════════════════════════════════════════════════════
# STRATEGY 2: CRYPTO RSI BOUNCE
# ═══════════════════════════════════════════════════════════════════
def run_crypto_rsi_bounce(start_date, end_date):
    RSI_PERIOD = 2
    RSI_ENTRY = 10
    RSI_EXIT = 65
    SMA_PERIOD = 200
    MAX_HOLD_DAYS = 7  # calendar days
    EMERGENCY_SL_PCT = -15.0
    MAX_POSITIONS = 3

    ref = crypto_data["BTCUSDFUT"]
    dates = ref.index[(ref.index >= start_date) & (ref.index <= end_date)]

    positions = []
    trades = []

    for date in dates:
        ds = date.strftime("%Y-%m-%d")

        # Check exits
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

            if current_rsi > RSI_EXIT:
                exit_reason = f"RSI_EXIT (RSI={current_rsi:.1f})"
                exit_price = current_price
            elif days_held >= MAX_HOLD_DAYS:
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

        # Sort universe alphabetically for determinism
        for sym in UNIVERSE:  # exact deployed order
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


# ═══════════════════════════════════════════════════════════════════
# PRINT RESULTS
# ═══════════════════════════════════════════════════════════════════
def print_trades(name, trades, month_filter=None):
    if month_filter:
        trades = [t for t in trades if t['entry_date'].startswith(month_filter) or t['exit_date'].startswith(month_filter)]
    
    closed = [t for t in trades if t['exit_reason'] != 'STILL_OPEN']
    still_open = [t for t in trades if t['exit_reason'] == 'STILL_OPEN']

    print(f"\n{'━' * 120}")
    print(f"  {name}" + (f" — {month_filter}" if month_filter else ""))
    print(f"{'━' * 120}")

    if not trades:
        print(f"  No trades")
        return

    print(f"  {'#':<3} {'Symbol':<14} {'Entry Date':<12} {'Entry $':<12} {'Exit Date':<12} {'Exit $':<12} {'P&L %':<8} {'P&L $':<10} {'Days':<5} {'Exit Reason'}")
    print(f"  {'─'*3} {'─'*14} {'─'*12} {'─'*12} {'─'*12} {'─'*12} {'─'*8} {'─'*10} {'─'*5} {'─'*20}")

    total_pnl = 0
    wins = 0
    for i, t in enumerate(trades, 1):
        icon = '🟢' if t['pnl_usd'] > 0 else '🔴'
        total_pnl += t['pnl_usd']
        if t['pnl_usd'] > 0:
            wins += 1
        print(f"  {i:<3} {icon} {t['symbol']:<12} {t['entry_date']:<12} ${t['entry_price']:>10.4f} {t['exit_date']:<12} ${t['exit_price']:>10.4f} {t['pnl_pct']:>+6.1f}% ${t['pnl_usd']:>+8.2f} {t['days_held']:>4}d {t['exit_reason']}")

    n = len(trades)
    print(f"  {'─'*120}")
    print(f"  Total: {n} trades | Wins: {wins} ({wins/n*100:.0f}%) | Losses: {n-wins} | P&L: ${total_pnl:+,.2f}")


# ═══════════════════════════════════════════════════════════════════
# RUN OCTOBER 2026 FOR VERIFICATION
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 120)
    print("  CRYPTO STRATEGIES BACKTEST — OCTOBER 2026 (for paper trade verification)")
    print("  Data: Yahoo Finance daily candles | Same 15-coin universe as deployed")
    print("=" * 120)

    # Run both for full 2026, then filter October
    print("\n  Running Crypto Mom+BB...", flush=True)
    mombb_trades = run_crypto_mombb("2026-01-01", "2026-10-25")
    
    print("  Running Crypto RSI Bounce...", flush=True)
    rsi_trades = run_crypto_rsi_bounce("2026-01-01", "2026-10-25")

    # Show October trades
    print_trades("STRATEGY 1: CRYPTO MOM+BB (30d momentum + BB(20,1.5) breakout)", mombb_trades, "2026-10")
    print_trades("STRATEGY 2: CRYPTO RSI BOUNCE (RSI(2)<10 + SMA(200))", rsi_trades, "2026-10")

    # Show what the paper trader should have
    print(f"\n{'=' * 120}")
    print(f"  VERIFY AGAINST PAPER TRADING:")
    print(f"  Your live RSI Bounce positions as of Oct 24:")
    print(f"    AVAXUSDFUT — bought Oct 22 @ $9.186, RSI=6.71")
    print(f"    INJUSDFUT  — bought Oct 23 @ $7.858, RSI=9.11")
    print(f"    DOTUSDFUT  — bought Oct 23 @ $1.107, RSI=9.64")
    print(f"  Compare entry dates and prices with backtest above.")
    print(f"{'=' * 120}")

    # Save all trades
    pd.DataFrame(mombb_trades).to_csv('openalgo_scanner/crypto_mombb_trades_2026.csv', index=False)
    pd.DataFrame(rsi_trades).to_csv('openalgo_scanner/crypto_rsi_trades_2026.csv', index=False)
    print(f"\n  Saved: crypto_mombb_trades_2026.csv, crypto_rsi_trades_2026.csv")
