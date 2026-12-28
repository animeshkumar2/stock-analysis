#!/usr/bin/env python3
"""
Generate QuantStats HTML Tearsheet for BTST Momentum+BB Strategy
================================================================
Reads backtest_close_confirmed.csv (Mode B, verified +71.1%) and generates
a professional HTML report with 30+ metrics, charts, and NIFTY benchmark.
"""

import pandas as pd
import numpy as np
import quantstats as qs
from datetime import datetime, timedelta

# ─── Config ───
TRADES_CSV = "/Users/ANKUMAR2503/stock-analysis/openalgo_scanner/backtest_close_confirmed.csv"
OUTPUT_HTML = "/Users/ANKUMAR2503/stock-analysis/openalgo_scanner/btst_quantstats_report.html"
INIT_CASH = 100_000
START = "2026-01-01"
END = "2026-10-16"

print("=" * 70)
print("  QUANTSTATS TEARSHEET GENERATOR")
print("  Strategy: BTST Momentum + BB (Mode B: Close Confirmed)")
print("=" * 70)

# ─── Load trades ───
trades = pd.read_csv(TRADES_CSV)
print(f"\n  Loaded {len(trades)} trades from {TRADES_CSV}")

# ─── Build daily equity curve from trades ───
# We need a daily returns series for QuantStats
# Reconstruct equity day by day from trade entries/exits

# Parse dates
trades['entry_dt'] = pd.to_datetime(trades['entry_date'])
trades['exit_dt'] = pd.to_datetime(trades['exit_date'])

# Create date range
all_dates = pd.date_range(start=START, end=END, freq='B')  # business days

# For each day, calculate total P&L from positions active on that day
# Simpler approach: build equity curve from cumulative P&L of closed trades

# Sort trades by exit date
closed = trades[trades['exit_reason'] != 'STILL_OPEN'].sort_values('exit_dt')

# Build equity curve: on each exit_date, capital changes by pnl_rs
equity_changes = closed.groupby('exit_dt')['pnl_rs'].sum()

# Create daily equity series
equity = pd.Series(dtype=float, index=all_dates)
equity.iloc[0] = INIT_CASH

running = INIT_CASH
for dt in all_dates:
    if dt in equity_changes.index:
        running += equity_changes[dt]
    equity[dt] = running

# Forward fill any gaps
equity = equity.ffill()

# Convert to daily returns
daily_returns = equity.pct_change().dropna()
daily_returns.index.name = 'Date'

print(f"  Equity curve: {len(equity)} days")
print(f"  Start: ₹{INIT_CASH:,} → End: ₹{equity.iloc[-1]:,.0f}")
print(f"  Return: {(equity.iloc[-1]/INIT_CASH - 1)*100:+.1f}%")

# ─── Try to get NIFTY 50 as benchmark ───
print("\n  Fetching NIFTY 50 benchmark data...")
try:
    # Use yfinance for NIFTY
    import yfinance as yf
    nifty = yf.download("^NSEI", start=START, end=END, progress=False)
    if not nifty.empty:
        # Handle MultiIndex columns from yfinance
        if isinstance(nifty.columns, pd.MultiIndex):
            nifty_close = nifty[('Close', '^NSEI')].squeeze()
        else:
            nifty_close = nifty['Close'].squeeze()
        benchmark = nifty_close.pct_change().dropna()
        benchmark.index = benchmark.index.tz_localize(None)
        print(f"  NIFTY 50 benchmark loaded: {len(benchmark)} days")
        has_benchmark = True
    else:
        has_benchmark = False
        print("  NIFTY data empty, generating without benchmark")
except Exception as e:
    has_benchmark = False
    benchmark = None
    print(f"  Could not fetch NIFTY: {e}")
    print("  Generating report without benchmark")

# ─── Generate QuantStats HTML Report ───
print(f"\n  Generating HTML tearsheet...")

# Extend QuantStats
qs.extend_pandas()

try:
    if has_benchmark:
        # Align dates — ensure both are clean float Series with DatetimeIndex
        common_idx = daily_returns.index.intersection(benchmark.index)
        dr = daily_returns.loc[common_idx].astype(float)
        bm = benchmark.loc[common_idx].astype(float)
        dr.name = "Strategy"
        bm.name = "NIFTY 50"
        
        qs.reports.html(
            dr,
            benchmark=bm,
            output=OUTPUT_HTML,
            title="BTST Momentum + BB Strategy (Mode B: Close Confirmed)",
        )
    else:
        dr = daily_returns.astype(float)
        dr.name = "Strategy"
        qs.reports.html(
            dr,
            output=OUTPUT_HTML,
            title="BTST Momentum + BB Strategy (Mode B: Close Confirmed)",
        )
    
    print(f"  ✅ Report saved → {OUTPUT_HTML}")
    print(f"  Open in browser: file://{OUTPUT_HTML}")
    
except Exception as e:
    print(f"  Error generating HTML with benchmark: {e}")
    import traceback; traceback.print_exc()
    print("  Trying without benchmark...")
    try:
        dr2 = daily_returns.astype(float)
        dr2.name = "Strategy"
        qs.reports.html(
            dr2,
            output=OUTPUT_HTML,
            title="BTST Momentum + BB Strategy (Mode B: Close Confirmed)",
        )
        print(f"  ✅ Report saved (no benchmark) → {OUTPUT_HTML}")
    except Exception as e2:
        print(f"  Second attempt also failed: {e2}")
        # Fallback: print metrics
        print(f"\n  QuantStats Metrics:")
        print(f"  {'─'*50}")
        print(f"  Sharpe Ratio:      {qs.stats.sharpe(daily_returns):.3f}")
        print(f"  Sortino Ratio:     {qs.stats.sortino(daily_returns):.3f}")
        print(f"  Max Drawdown:      {qs.stats.max_drawdown(daily_returns)*100:.2f}%")
        print(f"  CAGR:              {qs.stats.cagr(daily_returns)*100:.2f}%")
        print(f"  Calmar Ratio:      {qs.stats.calmar(daily_returns):.3f}")
        print(f"  Win Rate:          {qs.stats.win_rate(daily_returns)*100:.1f}%")
        print(f"  Volatility (ann.): {qs.stats.volatility(daily_returns)*100:.2f}%")
        print(f"  Avg Win:           {qs.stats.avg_win(daily_returns)*100:.3f}%")
        print(f"  Avg Loss:          {qs.stats.avg_loss(daily_returns)*100:.3f}%")

# ─── Also print key metrics to console ───
print(f"\n  {'═'*50}")
print(f"  KEY METRICS")
print(f"  {'═'*50}")
try:
    print(f"  Sharpe:    {qs.stats.sharpe(daily_returns):.3f}")
    print(f"  Sortino:   {qs.stats.sortino(daily_returns):.3f}")
    print(f"  Max DD:    {qs.stats.max_drawdown(daily_returns)*100:.2f}%")
    print(f"  CAGR:      {qs.stats.cagr(daily_returns)*100:.2f}%")
    print(f"  Calmar:    {qs.stats.calmar(daily_returns):.3f}")
    print(f"  Vol (ann): {qs.stats.volatility(daily_returns)*100:.2f}%")
except Exception as e:
    print(f"  Error computing metrics: {e}")

print(f"\n  Done! Open the HTML file in your browser for the full tearsheet.")
