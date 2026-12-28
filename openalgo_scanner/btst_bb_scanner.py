#!/usr/bin/env python3
"""
BTST BB Crossover Scanner — OpenAlgo Edition
=============================================
Exact replica of the Chartink scan:
  1. Daily Close CROSSED ABOVE Daily Upper Bollinger Band(20,2)
  2. Weekly Close CROSSED ABOVE Weekly Upper Bollinger Band(20,2)
  3. Monthly Close CROSSED ABOVE Monthly Upper Bollinger Band(20,2)
  4. Daily Volume > 100,000

Uses OpenAlgo SDK for data + ta.bbands() for Bollinger Bands.
Runs against historical data for backtesting, or live for scanning.
"""
import os
import sys
from datetime import datetime, timedelta

import pandas as pd
from openalgo import api, ta

# ─── Configuration ─────────────────────────────────────────────────────────────
API_KEY = os.getenv("OPENALGO_API_KEY", "")
HOST = os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000")

BB_PERIOD = 20
BB_STD_DEV = 2.0
MIN_VOLUME = 100000

# ─── Connect ───────────────────────────────────────────────────────────────────
client = api(api_key=API_KEY, host=HOST)


# ─── Helpers ───────────────────────────────────────────────────────────────────
OHLC_RECIPE = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def fetch_daily(symbol, days_back=400):
    """Fetch daily OHLCV history for a symbol."""
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    try:
        df = client.history(symbol=symbol, exchange="NSE", interval="D",
                            start_date=start, end_date=end)
        if isinstance(df, pd.DataFrame) and not df.empty and "close" in df.columns:
            return df
    except Exception as e:
        pass
    return None


def resample_weekly(df):
    """Resample daily candles to weekly."""
    return df.resample("W").agg(OHLC_RECIPE).dropna()


def resample_monthly(df):
    """Resample daily candles to monthly."""
    return df.resample("ME").agg(OHLC_RECIPE).dropna()


def check_bb_crossover(closes, period=BB_PERIOD, std_dev=BB_STD_DEV):
    """
    Check if the latest close crossed above the upper Bollinger Band.
    Returns: (crossed: bool, current_close, current_upper_bb, prev_close, prev_upper_bb)
    """
    if len(closes) < period + 2:
        return False, None, None, None, None

    upper, middle, lower = ta.bbands(closes, period=period, std_dev=std_dev)

    current_close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2])
    current_upper = float(upper.iloc[-1])
    prev_upper = float(upper.iloc[-2])

    # Crossover: current close > current upper BB AND previous close <= previous upper BB
    crossed = (current_close > current_upper) and (prev_close <= prev_upper)

    return crossed, current_close, current_upper, prev_close, prev_upper


def scan_stock(symbol):
    """
    Run the full BTST BB crossover scan on one stock.
    Returns signal dict if all 4 conditions met, else None.
    """
    # 1. Fetch daily data
    daily = fetch_daily(symbol, days_back=500)
    if daily is None or len(daily) < 30:
        return None

    # 2. Check daily volume
    latest_volume = int(daily["volume"].iloc[-1])
    if latest_volume < MIN_VOLUME:
        return None

    # 3. Check DAILY BB crossover
    d_crossed, d_close, d_upper, d_prev_close, d_prev_upper = check_bb_crossover(daily["close"])
    if not d_crossed:
        return None

    # 4. Resample to weekly and check WEEKLY BB crossover
    weekly = resample_weekly(daily)
    if len(weekly) < BB_PERIOD + 2:
        return None
    w_crossed, w_close, w_upper, w_prev_close, w_prev_upper = check_bb_crossover(weekly["close"])
    if not w_crossed:
        return None

    # 5. Resample to monthly and check MONTHLY BB crossover
    monthly = resample_monthly(daily)
    if len(monthly) < BB_PERIOD + 2:
        return None
    m_crossed, m_close, m_upper, m_prev_close, m_prev_upper = check_bb_crossover(monthly["close"])
    if not m_crossed:
        return None

    # ALL 4 CONDITIONS MET
    trigger_price = max(d_upper, w_upper, m_upper)
    binding = "Daily" if trigger_price == d_upper else ("Weekly" if trigger_price == w_upper else "Monthly")

    return {
        "symbol": symbol,
        "date": daily.index[-1].strftime("%Y-%m-%d"),
        "daily_close": d_close,
        "daily_upper_bb": d_upper,
        "daily_prev_close": d_prev_close,
        "daily_prev_upper": d_prev_upper,
        "weekly_close": w_close,
        "weekly_upper_bb": w_upper,
        "monthly_close": m_close,
        "monthly_upper_bb": m_upper,
        "volume": latest_volume,
        "trigger_price": trigger_price,
        "binding_filter": binding,
    }


def get_universe():
    """Get all NSE equity symbols."""
    try:
        instruments = client.instruments(exchange="NSE")
        if isinstance(instruments, pd.DataFrame) and not instruments.empty:
            # Filter to equities only (lotsize=1 typically means equity)
            equities = instruments[instruments["lotsize"] == 1]
            symbols = sorted(equities["symbol"].tolist())
            print(f"  Loaded {len(symbols)} NSE equity symbols")
            return symbols
    except Exception as e:
        print(f"  Error loading instruments: {e}")
    return []


def run_scan(universe=None):
    """Run the full scan across all stocks."""
    print("=" * 80)
    print("  BTST BB CROSSOVER SCANNER — OpenAlgo Edition")
    print(f"  Replicating Chartink: D+W+M BB(20,2) Crossover + Volume > {MIN_VOLUME:,}")
    print(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 80)

    if universe is None:
        print("\n  Loading NSE universe...")
        universe = get_universe()

    if not universe:
        print("  ERROR: No symbols to scan")
        return []

    print(f"\n  Scanning {len(universe)} stocks...")
    signals = []
    checked = 0
    errors = 0

    for sym in universe:
        checked += 1
        if checked % 50 == 0:
            print(f"    [{checked}/{len(universe)}] ... {len(signals)} signals found")

        try:
            result = scan_stock(sym)
            if result:
                signals.append(result)
                print(f"    ✓ SIGNAL: {result['symbol']} @ ₹{result['trigger_price']:,.2f} "
                      f"(D:{result['daily_upper_bb']:.2f} W:{result['weekly_upper_bb']:.2f} "
                      f"M:{result['monthly_upper_bb']:.2f})")
        except Exception as e:
            errors += 1

    # Results
    print(f"\n  Scan complete: {checked} checked, {len(signals)} signals, {errors} errors")

    if signals:
        print(f"\n{'═' * 80}")
        print(f"  SIGNALS FOUND")
        print(f"{'═' * 80}")
        print(f"  {'Symbol':<14} {'Close':<10} {'D-UBB':<10} {'W-UBB':<10} {'M-UBB':<10} "
              f"{'Trigger':<10} {'Volume':<12} {'Binding'}")
        print(f"  {'─'*14} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*12} {'─'*10}")

        for s in signals:
            print(f"  {s['symbol']:<14} ₹{s['daily_close']:>8,.2f} ₹{s['daily_upper_bb']:>8,.2f} "
                  f"₹{s['weekly_upper_bb']:>8,.2f} ₹{s['monthly_upper_bb']:>8,.2f} "
                  f"₹{s['trigger_price']:>8,.2f} {s['volume']:>10,}  {s['binding_filter']}")

    return signals


if __name__ == "__main__":
    # You can pass a small universe for testing, or None for full scan
    test_universe = None

    # Quick test with a few known stocks first
    if "--test" in sys.argv:
        test_universe = [
            "STARHEALTH", "VTL", "WELSPUNLIV", "TIMKEN", "THYROCARE",
            "AJANTPHARM", "SIS", "HDFCBANK", "SBIN", "RELIANCE",
            "TATASTEEL", "INFY", "TCS", "ICICIBANK", "AXISBANK",
        ]
        print("  [TEST MODE] Scanning 15 stocks only")

    signals = run_scan(test_universe)

    if signals:
        # Save to CSV
        df = pd.DataFrame(signals)
        df.to_csv("openalgo_scanner/scan_results.csv", index=False)
        print(f"\n  Saved to openalgo_scanner/scan_results.csv")
