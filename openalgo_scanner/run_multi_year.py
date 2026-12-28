#!/usr/bin/env python3
"""
Multi-Year Backtest Runner
==========================
Uses the EXACT same code from proper_backtest.py (Mode B: Close Confirmed).
Same ta.bbands(), same client.history(source="db"), same everything.
Just runs it for different START dates.
"""
import time, sys, os
sys.path.insert(0, os.path.dirname(__file__))

# Import everything from proper_backtest.py
from proper_backtest import load_data, run_mode, report, INIT_CASH

import numpy as np
from collections import defaultdict

print("=" * 80)
print("  BTST MOMENTUM + BB — MULTI-YEAR BACKTEST")
print("  Using exact proper_backtest.py code (Mode B: Close Confirmed)")
print("  Same ta.bbands(), same client.history(source='db')")
print("=" * 80)

# Load data ONCE (this is the slow part)
t0 = time.time()
print("\n  Loading data from DuckDB via OpenAlgo SDK...", flush=True)
daily, weekly = load_data()
print(f"  Loaded in {time.time()-t0:.0f}s")

# Monkey-patch START for each period
import proper_backtest as pb

periods = [
    ("1 Year (Jan 2026 – Oct 2026)", "2026-01-01"),
    ("2 Years (Jan 2025 – Oct 2026)", "2025-01-01"),
    ("3 Years (Jan 2024 – Oct 2026)", "2024-01-01"),
    ("Full (~3.3yr, Jul 2023 – Oct 2026)", "2023-07-01"),
]

results = []

for label, start in periods:
    print(f"\n  Running: {label}...", flush=True)
    t1 = time.time()
    
    # Patch the START variable
    pb.START = start
    
    # Run Mode B (Close Confirmed) — exact same function
    trades, skipped, capital = run_mode(daily, weekly, "B")
    
    closed = [t for t in trades if t["exit_reason"] != "STILL_OPEN"]
    
    if not closed:
        print(f"    No trades")
        continue
    
    wins = [t for t in closed if t["pnl_pct"] > 0]
    losses = [t for t in closed if t["pnl_pct"] <= 0]
    sl = [t for t in closed if t["exit_reason"] == "SL_HIT"]
    hc = [t for t in closed if t["tier"] == "TOP10+W"]
    normal = [t for t in closed if t["tier"] == "NORMAL"]
    
    total_pnl = sum(t["pnl_rs"] for t in closed)
    total_fees = sum(t["fees"] for t in closed)
    gross_win = sum(t["pnl_rs"] for t in wins) if wins else 0
    gross_loss = abs(sum(t["pnl_rs"] for t in losses)) if losses else 1
    pf = gross_win / gross_loss if gross_loss > 0 else 999
    
    wr = len(wins) / len(closed) * 100
    ret = (capital / INIT_CASH - 1) * 100
    
    eq = INIT_CASH + np.cumsum([t["pnl_rs"] for t in closed])
    dd = ((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq) * 100).min()
    
    hc_pnl = sum(t["pnl_rs"] for t in hc)
    normal_pnl = sum(t["pnl_rs"] for t in normal)
    
    # Monthly breakdown
    by_month = defaultdict(list)
    for t in closed:
        by_month[t["entry_date"][:7]].append(t)
    winning_months = sum(1 for m in by_month.values() if sum(t["pnl_rs"] for t in m) > 0)
    
    avg_win = np.mean([t["pnl_pct"] for t in wins]) if wins else 0
    avg_loss = np.mean([t["pnl_pct"] for t in losses]) if losses else 0
    
    results.append({
        'label': label, 'trades': len(closed), 'wins': len(wins), 'wr': wr,
        'sl': len(sl), 'pf': pf, 'dd': dd, 'ret': ret, 'capital': capital,
        'pnl': total_pnl, 'fees': total_fees,
        'normal_trades': len(normal), 'hc_trades': len(hc),
        'normal_pnl': normal_pnl, 'hc_pnl': hc_pnl,
        'avg_win': avg_win, 'avg_loss': avg_loss,
        'months': len(by_month), 'winning_months': winning_months,
        'all_trades': trades,
    })
    
    elapsed = time.time() - t1
    print(f"    {len(closed)} trades | WR: {wr:.1f}% | PF: {pf:.2f} | Return: {ret:+.1f}% | ₹{INIT_CASH:,} → ₹{capital:,.0f} ({elapsed:.1f}s)")

# ═══ COMPARISON TABLE ═══
print(f"\n\n{'=' * 100}")
print(f"  MULTI-YEAR COMPARISON")
print(f"{'=' * 100}")
print(f"  {'Period':<38} {'Trades':<8} {'WR%':<7} {'PF':<6} {'MaxDD':<8} {'Return':<10} {'₹1L becomes':<14} {'Normal':<10} {'HC'}")
print(f"  {'─'*38} {'─'*8} {'─'*7} {'─'*6} {'─'*8} {'─'*10} {'─'*14} {'─'*10} {'─'*10}")

for r in results:
    print(f"  {r['label']:<38} {r['trades']:<8} {r['wr']:.1f}% {r['pf']:.2f}  {r['dd']:.1f}%  {r['ret']:>+7.1f}%  ₹{r['capital']:>11,.0f} ₹{r['normal_pnl']:>+8,} ₹{r['hc_pnl']:>+8,}")

# ═══ DETAILED PER PERIOD ═══
for r in results:
    print(f"\n  {'━'*90}")
    print(f"  {r['label']}")
    print(f"  {'━'*90}")
    print(f"  Trades: {r['trades']} | Wins: {r['wins']} ({r['wr']:.1f}%) | SL hits: {r['sl']}")
    print(f"  Avg win: {r['avg_win']:+.2f}% | Avg loss: {r['avg_loss']:+.2f}% | Win/Loss ratio: {abs(r['avg_win']/r['avg_loss']):.2f}x")
    print(f"  Profit Factor: {r['pf']:.2f} | Max Drawdown: {r['dd']:.2f}%")
    print(f"  Normal (₹20K): {r['normal_trades']} trades → ₹{r['normal_pnl']:+,}")
    print(f"  HC (₹60K):     {r['hc_trades']} trades → ₹{r['hc_pnl']:+,}")
    print(f"  Total fees: ₹{r['fees']:,.0f}")
    print(f"  Months: {r['months']} total, {r['winning_months']} winning ({r['winning_months']/r['months']*100:.0f}%)")
    print(f"  ₹{INIT_CASH:,} → ₹{r['capital']:,.0f} ({r['ret']:+.1f}%)")
    
    # Save trades to CSV
    import pandas as pd
    tag = label.split("(")[0].strip().replace(" ", "_").lower()
    csv_path = f"openalgo_scanner/backtest_{r['label'].split('(')[0].strip().replace(' ','_').lower()}.csv"
    pd.DataFrame(r['all_trades']).to_csv(csv_path, index=False)
    print(f"  Saved → {csv_path}")

print(f"\n  Total time: {time.time()-t0:.0f}s")
print("=" * 100)
