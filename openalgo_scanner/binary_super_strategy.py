#!/usr/bin/env python3
"""
Binary Options Super Strategy — Combined Multi-Confirmation Backtest
====================================================================
Downloads real forex 5-minute data from Yahoo Finance.
Tests 8 individual strategies + 3 combined "super strategies".
Uses proper binary options math: 80% payout on win, 100% loss on loss.

Strategies tested individually:
  1. RSI Oversold/Overbought Reversal
  2. Bollinger Band Touch + Reversal
  3. EMA 3/8 Crossover
  4. MACD Histogram Reversal
  5. Engulfing Candlestick Pattern
  6. Support/Resistance Bounce
  7. BB Squeeze → Breakout
  8. Stochastic RSI Extreme

Combined Super Strategies:
  A. "Triple Confirmation" — BB Touch + RSI Extreme + Engulfing Candle
  B. "Momentum Confluence" — EMA Cross + MACD + Stochastic agree
  C. "Ultimate Filter" — S/R Level + BB + RSI + Engulfing (4-layer)

Author: AI Strategy Builder
"""

import warnings
warnings.filterwarnings("ignore")

import time
import json
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import pandas as pd
import yfinance as yf

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

FOREX_PAIRS = {
    "EURUSD=X": "EUR/USD",
    "GBPUSD=X": "GBP/USD",
    "USDJPY=X": "USD/JPY",
    "AUDUSD=X": "AUD/USD",
}

# Binary options parameters
PAYOUT_PCT = 80          # 80% payout on win
STAKE = 100              # $100 per trade
EXPIRY_CANDLES = 3       # 3 candles = 15 min on M5 chart

# Indicator parameters
BB_PERIOD = 20
BB_STD = 2.0
RSI_PERIOD = 14
EMA_FAST = 3
EMA_SLOW = 8
EMA_TREND = 50
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
STOCH_RSI_PERIOD = 14
STOCH_SMOOTH = 3
SR_LOOKBACK = 50         # Candles to look back for S/R levels
SR_TOUCH_THRESHOLD = 3   # Min touches to confirm S/R
BB_SQUEEZE_PERCENTILE = 20  # BB width below this percentile = squeeze

OUTPUT_DIR = "/Users/ANKUMAR2503/stock-analysis/openalgo_scanner"


# ═══════════════════════════════════════════════════════════════════
# DATA DOWNLOAD
# ═══════════════════════════════════════════════════════════════════

def download_data():
    """Download 5-minute forex data from Yahoo Finance."""
    print("  Downloading 5-minute forex data...")
    data = {}
    for symbol, name in FOREX_PAIRS.items():
        df = yf.download(symbol, period="60d", interval="5m", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)
        df = df.dropna()
        data[name] = df
        print(f"    {name}: {len(df)} candles ({df.index[0].date()} → {df.index[-1].date()})")
    return data


def download_hourly_data():
    """Download 1-hour data for longer validation."""
    print("  Downloading 1-hour forex data (2+ years)...")
    data = {}
    for symbol, name in FOREX_PAIRS.items():
        df = yf.download(symbol, period="730d", interval="1h", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)
        df = df.dropna()
        data[name] = df
        print(f"    {name}: {len(df)} candles ({df.index[0].date()} → {df.index[-1].date()})")
    return data


# ═══════════════════════════════════════════════════════════════════
# INDICATOR CALCULATIONS
# ═══════════════════════════════════════════════════════════════════

def compute_rsi(closes, period=14):
    delta = closes.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_bollinger(closes, period=20, std=2.0):
    ma = closes.rolling(period).mean()
    sd = closes.rolling(period).std(ddof=0)
    upper = ma + std * sd
    lower = ma - std * sd
    width = (upper - lower) / ma  # normalized width
    return upper, ma, lower, width


def compute_ema(closes, period):
    return closes.ewm(span=period, adjust=False).mean()


def compute_macd(closes, fast=12, slow=26, signal=9):
    ema_fast = closes.ewm(span=fast, adjust=False).mean()
    ema_slow = closes.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_stoch_rsi(closes, rsi_period=14, stoch_period=14, smooth_k=3, smooth_d=3):
    rsi = compute_rsi(closes, rsi_period)
    rsi_min = rsi.rolling(stoch_period).min()
    rsi_max = rsi.rolling(stoch_period).max()
    stoch_rsi = (rsi - rsi_min) / (rsi_max - rsi_min) * 100
    stoch_rsi = stoch_rsi.replace([np.inf, -np.inf], np.nan)
    k = stoch_rsi.rolling(smooth_k).mean()
    d = k.rolling(smooth_d).mean()
    return k, d


def compute_atr(high, low, close, period=14):
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def find_support_resistance(df, lookback=50, n_levels=5, tolerance_pct=0.001):
    """Find S/R levels based on pivot highs and lows."""
    levels = []
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values

    for i in range(2, len(df) - 2):
        # Pivot high
        if high[i] > high[i-1] and high[i] > high[i-2] and high[i] > high[i+1] and high[i] > high[i+2]:
            levels.append(high[i])
        # Pivot low
        if low[i] < low[i-1] and low[i] < low[i-2] and low[i] < low[i+1] and low[i] < low[i+2]:
            levels.append(low[i])

    if not levels:
        return []

    # Cluster nearby levels
    levels.sort()
    clusters = []
    current_cluster = [levels[0]]
    for lv in levels[1:]:
        if abs(lv - current_cluster[-1]) / current_cluster[-1] < tolerance_pct:
            current_cluster.append(lv)
        else:
            clusters.append(current_cluster)
            current_cluster = [lv]
    clusters.append(current_cluster)

    # Return strongest levels (most touches)
    sr_levels = [(np.mean(c), len(c)) for c in clusters if len(c) >= 2]
    sr_levels.sort(key=lambda x: -x[1])
    return [lv for lv, _ in sr_levels[:n_levels]]


def is_near_sr(price, sr_levels, tolerance_pct=0.0005):
    """Check if price is near any S/R level."""
    for lv in sr_levels:
        if abs(price - lv) / lv < tolerance_pct:
            return True, lv
    return False, None


def is_bullish_engulfing(o, h, l, c, po, ph, pl, pc):
    """Check for bullish engulfing pattern."""
    prev_bearish = pc < po
    curr_bullish = c > o
    engulfs = o <= pc and c >= po
    body_bigger = abs(c - o) > abs(pc - po)
    return prev_bearish and curr_bullish and engulfs and body_bigger


def is_bearish_engulfing(o, h, l, c, po, ph, pl, pc):
    """Check for bearish engulfing pattern."""
    prev_bullish = pc > po
    curr_bearish = c < o
    engulfs = o >= pc and c <= po
    body_bigger = abs(c - o) > abs(pc - po)
    return prev_bullish and curr_bearish and engulfs and body_bigger


def is_pin_bar(o, h, l, c, atr_val, direction="bull"):
    """Check for pin bar / hammer / shooting star."""
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    total_range = h - l

    if total_range < atr_val * 0.3:
        return False

    if direction == "bull":
        # Hammer: long lower wick, small body at top
        return lower_wick > body * 2 and lower_wick > upper_wick * 2
    else:
        # Shooting star: long upper wick, small body at bottom
        return upper_wick > body * 2 and upper_wick > lower_wick * 2


# ═══════════════════════════════════════════════════════════════════
# PRECOMPUTE ALL INDICATORS
# ═══════════════════════════════════════════════════════════════════

def precompute_indicators(df):
    """Add all indicator columns to dataframe."""
    c = df['close'].astype(float)
    h = df['high'].astype(float)
    l = df['low'].astype(float)
    o = df['open'].astype(float)

    # RSI
    df['rsi'] = compute_rsi(c, RSI_PERIOD)

    # Bollinger Bands
    df['bb_upper'], df['bb_mid'], df['bb_lower'], df['bb_width'] = compute_bollinger(c, BB_PERIOD, BB_STD)

    # EMAs
    df['ema_fast'] = compute_ema(c, EMA_FAST)
    df['ema_slow'] = compute_ema(c, EMA_SLOW)
    df['ema_trend'] = compute_ema(c, EMA_TREND)

    # MACD
    df['macd'], df['macd_signal'], df['macd_hist'] = compute_macd(c, MACD_FAST, MACD_SLOW, MACD_SIGNAL)

    # Stochastic RSI
    df['stoch_k'], df['stoch_d'] = compute_stoch_rsi(c, STOCH_RSI_PERIOD, STOCH_RSI_PERIOD, STOCH_SMOOTH, STOCH_SMOOTH)

    # ATR
    df['atr'] = compute_atr(h, l, c, 14)

    # BB width percentile (rolling)
    df['bb_width_pct'] = df['bb_width'].rolling(100).rank(pct=True) * 100

    return df


# ═══════════════════════════════════════════════════════════════════
# INDIVIDUAL STRATEGY SIGNALS
# ═══════════════════════════════════════════════════════════════════

def strategy_rsi_reversal(df, i):
    """Strategy 1: RSI Oversold/Overbought Reversal."""
    if i < 2:
        return 0
    rsi = df['rsi'].iloc[i]
    rsi_prev = df['rsi'].iloc[i-1]
    if pd.isna(rsi) or pd.isna(rsi_prev):
        return 0

    # RSI was oversold, now turning up
    if rsi_prev < 30 and rsi > rsi_prev:
        return 1  # CALL
    # RSI was overbought, now turning down
    if rsi_prev > 70 and rsi < rsi_prev:
        return -1  # PUT
    return 0


def strategy_bb_touch(df, i):
    """Strategy 2: Bollinger Band Touch + Reversal candle."""
    if i < 1:
        return 0
    c = float(df['close'].iloc[i])
    o = float(df['open'].iloc[i])
    bb_lower = df['bb_lower'].iloc[i]
    bb_upper = df['bb_upper'].iloc[i]
    if pd.isna(bb_lower) or pd.isna(bb_upper):
        return 0

    # Price touched lower BB and closed above open (bullish)
    low = float(df['low'].iloc[i])
    high = float(df['high'].iloc[i])

    if low <= bb_lower and c > o:
        return 1  # CALL
    if high >= bb_upper and c < o:
        return -1  # PUT
    return 0


def strategy_ema_cross(df, i):
    """Strategy 3: EMA 3/8 Crossover with trend filter."""
    if i < 2:
        return 0
    ef = df['ema_fast'].iloc[i]
    es = df['ema_slow'].iloc[i]
    ef_prev = df['ema_fast'].iloc[i-1]
    es_prev = df['ema_slow'].iloc[i-1]
    et = df['ema_trend'].iloc[i]
    c = float(df['close'].iloc[i])
    if pd.isna(ef) or pd.isna(es) or pd.isna(et):
        return 0

    # Bullish cross + above trend EMA
    if ef_prev <= es_prev and ef > es and c > et:
        return 1  # CALL
    # Bearish cross + below trend EMA
    if ef_prev >= es_prev and ef < es and c < et:
        return -1  # PUT
    return 0


def strategy_macd_reversal(df, i):
    """Strategy 4: MACD Histogram Reversal."""
    if i < 2:
        return 0
    hist = df['macd_hist'].iloc[i]
    hist_prev = df['macd_hist'].iloc[i-1]
    hist_prev2 = df['macd_hist'].iloc[i-2]
    if pd.isna(hist) or pd.isna(hist_prev) or pd.isna(hist_prev2):
        return 0

    # Histogram was decreasing, now increasing (bullish reversal)
    if hist_prev2 > hist_prev and hist > hist_prev and hist_prev < 0:
        return 1  # CALL
    # Histogram was increasing, now decreasing (bearish reversal)
    if hist_prev2 < hist_prev and hist < hist_prev and hist_prev > 0:
        return -1  # PUT
    return 0


def strategy_engulfing(df, i):
    """Strategy 5: Engulfing Candlestick Pattern."""
    if i < 1:
        return 0
    o = float(df['open'].iloc[i])
    h = float(df['high'].iloc[i])
    l = float(df['low'].iloc[i])
    c = float(df['close'].iloc[i])
    po = float(df['open'].iloc[i-1])
    ph = float(df['high'].iloc[i-1])
    pl = float(df['low'].iloc[i-1])
    pc = float(df['close'].iloc[i-1])

    if is_bullish_engulfing(o, h, l, c, po, ph, pl, pc):
        return 1  # CALL
    if is_bearish_engulfing(o, h, l, c, po, ph, pl, pc):
        return -1  # PUT
    return 0


def strategy_sr_bounce(df, i, sr_levels):
    """Strategy 6: Support/Resistance Bounce."""
    if i < 1 or not sr_levels:
        return 0
    c = float(df['close'].iloc[i])
    o = float(df['open'].iloc[i])
    l = float(df['low'].iloc[i])
    h = float(df['high'].iloc[i])

    near, level = is_near_sr(c, sr_levels, tolerance_pct=0.0008)
    if not near:
        return 0

    # Price near S/R level: check candle direction
    if c > o and l <= level * 1.0008:  # Bounced off support
        return 1  # CALL
    if c < o and h >= level * 0.9992:  # Rejected at resistance
        return -1  # PUT
    return 0


def strategy_bb_squeeze(df, i):
    """Strategy 7: Bollinger Band Squeeze → Breakout."""
    if i < 3:
        return 0
    width_pct = df['bb_width_pct'].iloc[i-1]  # Previous candle in squeeze
    c = float(df['close'].iloc[i])
    bb_upper = df['bb_upper'].iloc[i]
    bb_lower = df['bb_lower'].iloc[i]
    o = float(df['open'].iloc[i])

    if pd.isna(width_pct) or pd.isna(bb_upper):
        return 0

    # Was in squeeze, now breaking out
    if width_pct < BB_SQUEEZE_PERCENTILE:
        if c > bb_upper and c > o:
            return 1  # CALL breakout
        if c < bb_lower and c < o:
            return -1  # PUT breakout
    return 0


def strategy_stoch_rsi(df, i):
    """Strategy 8: Stochastic RSI Extreme + Cross."""
    if i < 2:
        return 0
    k = df['stoch_k'].iloc[i]
    d = df['stoch_d'].iloc[i]
    k_prev = df['stoch_k'].iloc[i-1]
    d_prev = df['stoch_d'].iloc[i-1]
    if pd.isna(k) or pd.isna(d) or pd.isna(k_prev) or pd.isna(d_prev):
        return 0

    # Oversold cross up
    if k_prev < 20 and d_prev < 20 and k > d and k_prev <= d_prev:
        return 1  # CALL
    # Overbought cross down
    if k_prev > 80 and d_prev > 80 and k < d and k_prev >= d_prev:
        return -1  # PUT
    return 0


# ═══════════════════════════════════════════════════════════════════
# COMBINED SUPER STRATEGIES
# ═══════════════════════════════════════════════════════════════════

def super_triple_confirmation(df, i, sr_levels):
    """
    Super Strategy A: Triple Confirmation
    BB Touch + RSI Extreme + Engulfing Candle
    All three must agree on direction.
    """
    bb_sig = strategy_bb_touch(df, i)
    rsi_sig = strategy_rsi_reversal(df, i)
    eng_sig = strategy_engulfing(df, i)

    if bb_sig == 1 and rsi_sig == 1 and eng_sig == 1:
        return 1
    if bb_sig == -1 and rsi_sig == -1 and eng_sig == -1:
        return -1
    return 0


def super_momentum_confluence(df, i):
    """
    Super Strategy B: Momentum Confluence
    EMA Cross + MACD Histogram reversal + StochRSI extreme
    All three momentum indicators must agree.
    """
    ema_sig = strategy_ema_cross(df, i)
    macd_sig = strategy_macd_reversal(df, i)
    stoch_sig = strategy_stoch_rsi(df, i)

    if ema_sig == 1 and macd_sig == 1 and stoch_sig == 1:
        return 1
    if ema_sig == -1 and macd_sig == -1 and stoch_sig == -1:
        return -1
    return 0


def super_ultimate_filter(df, i, sr_levels):
    """
    Super Strategy C: Ultimate Filter (4-layer)
    S/R Level + BB Touch + RSI Extreme + Engulfing
    Maximum filtering — fewest trades, highest conviction.
    """
    sr_sig = strategy_sr_bounce(df, i, sr_levels)
    bb_sig = strategy_bb_touch(df, i)
    rsi_sig = strategy_rsi_reversal(df, i)
    eng_sig = strategy_engulfing(df, i)

    if sr_sig == 1 and bb_sig == 1 and rsi_sig == 1 and eng_sig == 1:
        return 1
    if sr_sig == -1 and bb_sig == -1 and rsi_sig == -1 and eng_sig == -1:
        return -1
    return 0


def super_dual_confirmation(df, i, sr_levels):
    """
    Super Strategy D: Dual Confirmation (Best 2 of 3)
    Any 2 of: (BB Touch, RSI Reversal, Engulfing) must agree.
    More trades than triple, potentially higher overall profit.
    """
    bb_sig = strategy_bb_touch(df, i)
    rsi_sig = strategy_rsi_reversal(df, i)
    eng_sig = strategy_engulfing(df, i)

    signals = [bb_sig, rsi_sig, eng_sig]
    call_count = signals.count(1)
    put_count = signals.count(-1)

    if call_count >= 2:
        return 1
    if put_count >= 2:
        return -1
    return 0


def super_snr_price_action(df, i, sr_levels):
    """
    Super Strategy E: SNR + Price Action
    S/R Level + (Engulfing OR Pin Bar) + RSI confirmation
    The classic binary strategy used by top traders.
    """
    if i < 2 or not sr_levels:
        return 0

    c = float(df['close'].iloc[i])
    near, level = is_near_sr(c, sr_levels, tolerance_pct=0.001)
    if not near:
        return 0

    rsi = df['rsi'].iloc[i]
    if pd.isna(rsi):
        return 0

    eng_sig = strategy_engulfing(df, i)
    atr_val = df['atr'].iloc[i]
    if pd.isna(atr_val):
        atr_val = 0.001

    o = float(df['open'].iloc[i])
    h = float(df['high'].iloc[i])
    l = float(df['low'].iloc[i])

    pin_bull = is_pin_bar(o, h, l, c, atr_val, "bull")
    pin_bear = is_pin_bar(o, h, l, c, atr_val, "bear")

    # Bullish: near S/R + (engulfing or pin bar) + RSI < 40
    if (eng_sig == 1 or pin_bull) and rsi < 40 and c > level:
        return 1
    # Bearish: near S/R + (engulfing or pin bar) + RSI > 60
    if (eng_sig == -1 or pin_bear) and rsi > 60 and c < level:
        return -1
    return 0


# ═══════════════════════════════════════════════════════════════════
# BACKTEST ENGINE
# ═══════════════════════════════════════════════════════════════════

def evaluate_binary_trade(df, entry_idx, direction, expiry_candles=3):
    """
    Evaluate a binary option trade.
    direction: 1 = CALL, -1 = PUT
    Returns: True (win) or False (loss)
    """
    exit_idx = entry_idx + expiry_candles
    if exit_idx >= len(df):
        return None  # Can't evaluate

    entry_price = float(df['close'].iloc[entry_idx])
    exit_price = float(df['close'].iloc[exit_idx])

    if direction == 1:  # CALL
        return exit_price > entry_price
    else:  # PUT
        return exit_price < entry_price


def run_backtest(df, strategy_fn, name, sr_levels=None, expiry_candles=3, payout_pct=80):
    """Run backtest for a single strategy on a single pair."""
    trades = []
    # Start after warmup period
    warmup = max(BB_PERIOD, RSI_PERIOD, MACD_SLOW + MACD_SIGNAL, EMA_TREND, SR_LOOKBACK) + 10
    cooldown = 0  # Candles to wait between trades

    for i in range(warmup, len(df) - expiry_candles):
        if cooldown > 0:
            cooldown -= 1
            continue

        # Get signal
        if sr_levels is not None:
            # Update S/R levels periodically (every 200 candles)
            if i % 200 == 0:
                start_idx = max(0, i - SR_LOOKBACK * 3)
                sr_levels = find_support_resistance(df.iloc[start_idx:i+1], SR_LOOKBACK)
            signal = strategy_fn(df, i, sr_levels)
        else:
            signal = strategy_fn(df, i)

        if signal == 0:
            continue

        # Evaluate trade
        result = evaluate_binary_trade(df, i, signal, expiry_candles)
        if result is None:
            continue

        entry_price = float(df['close'].iloc[i])
        exit_price = float(df['close'].iloc[i + expiry_candles])
        pnl = STAKE * payout_pct / 100 if result else -STAKE

        trades.append({
            'datetime': df.index[i],
            'direction': 'CALL' if signal == 1 else 'PUT',
            'entry_price': entry_price,
            'exit_price': exit_price,
            'win': result,
            'pnl': pnl,
        })

        cooldown = 1  # Wait 1 candle between trades to avoid clustering

    return trades


def analyze_results(name, all_trades, payout_pct=80):
    """Analyze and print results for a strategy across all pairs."""
    if not all_trades:
        return {"name": name, "trades": 0, "win_rate": 0, "net_pnl": 0, "edge": 0}

    wins = sum(1 for t in all_trades if t['win'])
    losses = len(all_trades) - wins
    wr = wins / len(all_trades) * 100
    net_pnl = sum(t['pnl'] for t in all_trades)
    breakeven_wr = 100 / (1 + payout_pct / 100)
    edge = wr - breakeven_wr

    # Profit factor
    gross_profit = sum(t['pnl'] for t in all_trades if t['pnl'] > 0)
    gross_loss = abs(sum(t['pnl'] for t in all_trades if t['pnl'] < 0))
    pf = gross_profit / gross_loss if gross_loss > 0 else 999

    # Max consecutive losses
    max_consec_loss = 0
    curr_consec = 0
    for t in all_trades:
        if not t['win']:
            curr_consec += 1
            max_consec_loss = max(max_consec_loss, curr_consec)
        else:
            curr_consec = 0

    # Equity curve for drawdown
    equity = [STAKE * 10]  # Start with $1000
    for t in all_trades:
        equity.append(equity[-1] + t['pnl'])
    eq_arr = np.array(equity)
    peak = np.maximum.accumulate(eq_arr)
    dd = ((eq_arr - peak) / peak * 100).min()

    # Monthly breakdown
    by_month = defaultdict(list)
    for t in all_trades:
        by_month[t['datetime'].strftime('%Y-%m')].append(t)

    return {
        "name": name,
        "trades": len(all_trades),
        "wins": wins,
        "losses": losses,
        "win_rate": round(wr, 1),
        "breakeven_wr": round(breakeven_wr, 1),
        "edge": round(edge, 1),
        "net_pnl": round(net_pnl, 2),
        "profit_factor": round(pf, 2),
        "max_consec_loss": max_consec_loss,
        "max_drawdown": round(dd, 1),
        "avg_trades_per_day": round(len(all_trades) / 60, 1),  # ~60 trading days
        "monthly": {m: {"trades": len(ts), "wins": sum(1 for t in ts if t['win']),
                        "wr": round(sum(1 for t in ts if t['win'])/len(ts)*100, 1),
                        "pnl": round(sum(t['pnl'] for t in ts), 2)}
                    for m, ts in sorted(by_month.items())},
    }


# ═══════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()

    print("=" * 100)
    print("  BINARY OPTIONS SUPER STRATEGY BACKTEST")
    print("  Real forex 5-minute data | Multiple strategies + combined super strategies")
    print(f"  Payout: {PAYOUT_PCT}% | Stake: ${STAKE} | Expiry: {EXPIRY_CANDLES} candles (15 min)")
    print(f"  Breakeven win rate: {100/(1+PAYOUT_PCT/100):.1f}%")
    print("=" * 100)

    # Download data
    data_5m = download_data()

    # Also test on 1-hour data for validation
    print()
    data_1h = download_hourly_data()

    # ──── 5-MINUTE BACKTEST ────
    print(f"\n{'═' * 100}")
    print(f"  PHASE 1: 5-MINUTE DATA BACKTEST (~60 days, 4 forex pairs)")
    print(f"{'═' * 100}")

    all_strategies = {
        "1. RSI Reversal": (strategy_rsi_reversal, False),
        "2. BB Touch": (strategy_bb_touch, False),
        "3. EMA 3/8 Cross": (strategy_ema_cross, False),
        "4. MACD Histogram": (strategy_macd_reversal, False),
        "5. Engulfing": (strategy_engulfing, False),
        "6. S/R Bounce": (strategy_sr_bounce, True),
        "7. BB Squeeze": (strategy_bb_squeeze, False),
        "8. StochRSI": (strategy_stoch_rsi, False),
        "A. SUPER: Triple Confirm": (super_triple_confirmation, True),
        "B. SUPER: Momentum Conf": (super_momentum_confluence, False),
        "C. SUPER: Ultimate Filter": (super_ultimate_filter, True),
        "D. SUPER: Dual Confirm": (super_dual_confirmation, True),
        "E. SUPER: SNR+PriceAction": (super_snr_price_action, True),
    }

    results_5m = {}
    for strat_name, (strat_fn, uses_sr) in all_strategies.items():
        all_trades = []
        for pair_name, df in data_5m.items():
            df = precompute_indicators(df.copy())
            sr_levels = find_support_resistance(df.iloc[:SR_LOOKBACK*3], SR_LOOKBACK) if uses_sr else None

            if uses_sr:
                trades = run_backtest(df, strat_fn, strat_name, sr_levels=sr_levels,
                                     expiry_candles=EXPIRY_CANDLES, payout_pct=PAYOUT_PCT)
            else:
                trades = run_backtest(df, strat_fn, strat_name,
                                     expiry_candles=EXPIRY_CANDLES, payout_pct=PAYOUT_PCT)

            for t in trades:
                t['pair'] = pair_name
            all_trades.extend(trades)

        result = analyze_results(strat_name, all_trades, PAYOUT_PCT)
        results_5m[strat_name] = result
        print(f"  {strat_name:<30} | Trades: {result['trades']:>5} | WR: {result['win_rate']:>5.1f}% "
              f"| Edge: {result['edge']:>+5.1f}% | P&L: ${result['net_pnl']:>+10,.2f} "
              f"| PF: {result['profit_factor']:>5.2f} | MaxDD: {result['max_drawdown']:>5.1f}%")

    # ──── 1-HOUR BACKTEST (VALIDATION) ────
    print(f"\n{'═' * 100}")
    print(f"  PHASE 2: 1-HOUR DATA BACKTEST (~2 years, 4 forex pairs) — VALIDATION")
    print(f"  Expiry: 3 candles = 3 hours")
    print(f"{'═' * 100}")

    results_1h = {}
    for strat_name, (strat_fn, uses_sr) in all_strategies.items():
        all_trades = []
        for pair_name, df in data_1h.items():
            df = precompute_indicators(df.copy())
            sr_levels = find_support_resistance(df.iloc[:SR_LOOKBACK*3], SR_LOOKBACK) if uses_sr else None

            if uses_sr:
                trades = run_backtest(df, strat_fn, strat_name, sr_levels=sr_levels,
                                     expiry_candles=EXPIRY_CANDLES, payout_pct=PAYOUT_PCT)
            else:
                trades = run_backtest(df, strat_fn, strat_name,
                                     expiry_candles=EXPIRY_CANDLES, payout_pct=PAYOUT_PCT)

            for t in trades:
                t['pair'] = pair_name
            all_trades.extend(trades)

        result = analyze_results(strat_name, all_trades, PAYOUT_PCT)
        results_1h[strat_name] = result
        print(f"  {strat_name:<30} | Trades: {result['trades']:>5} | WR: {result['win_rate']:>5.1f}% "
              f"| Edge: {result['edge']:>+5.1f}% | P&L: ${result['net_pnl']:>+10,.2f} "
              f"| PF: {result['profit_factor']:>5.2f} | MaxDD: {result['max_drawdown']:>5.1f}%")

    # ──── DIFFERENT EXPIRY TESTS ────
    print(f"\n{'═' * 100}")
    print(f"  PHASE 3: EXPIRY OPTIMIZATION (Testing best strategies with different expiries)")
    print(f"{'═' * 100}")

    # Test top strategies with different expiry lengths
    top_strategies = ["A. SUPER: Triple Confirm", "D. SUPER: Dual Confirm", "E. SUPER: SNR+PriceAction"]
    expiry_tests = [1, 2, 3, 4, 5, 6]

    print(f"\n  {'Strategy':<30} {'Expiry':<10} {'Trades':<8} {'WR%':<8} {'Edge%':<8} {'P&L':<12} {'PF':<8}")
    print(f"  {'─'*30} {'─'*10} {'─'*8} {'─'*8} {'─'*8} {'─'*12} {'─'*8}")

    best_combo = None
    best_edge = -999

    for strat_name in top_strategies:
        strat_fn, uses_sr = all_strategies[strat_name]
        for expiry in expiry_tests:
            all_trades = []
            for pair_name, df in data_5m.items():
                df = precompute_indicators(df.copy())
                sr_levels = find_support_resistance(df.iloc[:SR_LOOKBACK*3], SR_LOOKBACK) if uses_sr else None

                if uses_sr:
                    trades = run_backtest(df, strat_fn, strat_name, sr_levels=sr_levels,
                                         expiry_candles=expiry, payout_pct=PAYOUT_PCT)
                else:
                    trades = run_backtest(df, strat_fn, strat_name,
                                         expiry_candles=expiry, payout_pct=PAYOUT_PCT)
                for t in trades:
                    t['pair'] = pair_name
                all_trades.extend(trades)

            result = analyze_results(f"{strat_name} E{expiry}", all_trades, PAYOUT_PCT)
            mark = " ★" if result['edge'] > 0 and result['trades'] >= 10 else ""
            print(f"  {strat_name:<30} {expiry*5:>4} min  {result['trades']:>6} {result['win_rate']:>6.1f}% "
                  f"{result['edge']:>+6.1f}% ${result['net_pnl']:>+10,.2f} {result['profit_factor']:>6.2f}{mark}")

            if result['edge'] > best_edge and result['trades'] >= 10:
                best_edge = result['edge']
                best_combo = (strat_name, expiry, result)

    # ──── DIFFERENT PAYOUT TESTS ────
    print(f"\n{'═' * 100}")
    print(f"  PHASE 4: PAYOUT SENSITIVITY (Same strategies at different payout levels)")
    print(f"{'═' * 100}")

    payouts = [70, 75, 80, 85, 90]
    print(f"\n  {'Strategy':<30} {'Payout':<10} {'Trades':<8} {'WR%':<8} {'BEwr%':<8} {'Edge%':<8} {'P&L':<12}")
    print(f"  {'─'*30} {'─'*10} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*12}")

    for strat_name in top_strategies:
        strat_fn, uses_sr = all_strategies[strat_name]
        for payout in payouts:
            all_trades = []
            for pair_name, df in data_5m.items():
                df = precompute_indicators(df.copy())
                sr_levels = find_support_resistance(df.iloc[:SR_LOOKBACK*3], SR_LOOKBACK) if uses_sr else None

                if uses_sr:
                    trades = run_backtest(df, strat_fn, strat_name, sr_levels=sr_levels,
                                         expiry_candles=EXPIRY_CANDLES, payout_pct=payout)
                else:
                    trades = run_backtest(df, strat_fn, strat_name,
                                         expiry_candles=EXPIRY_CANDLES, payout_pct=payout)
                for t in trades:
                    t['pair'] = pair_name
                all_trades.extend(trades)

            result = analyze_results(f"{strat_name}", all_trades, payout)
            mark = " ★" if result['edge'] > 0 else ""
            print(f"  {strat_name:<30} {payout:>5}%   {result['trades']:>6} {result['win_rate']:>6.1f}% "
                  f"{result['breakeven_wr']:>6.1f}% {result['edge']:>+6.1f}% ${result['net_pnl']:>+10,.2f}{mark}")

    # ──── FINAL RANKING ────
    print(f"\n{'═' * 100}")
    print(f"  FINAL RANKING — ALL STRATEGIES (5-min data, sorted by Edge)")
    print(f"{'═' * 100}")

    ranked = sorted(results_5m.items(), key=lambda x: x[1]['edge'], reverse=True)
    print(f"\n  {'#':<4} {'Strategy':<32} {'Trades':<8} {'Wins':<6} {'WR%':<7} {'Edge%':<8} "
          f"{'P&L':<12} {'PF':<7} {'MaxDD':<7} {'ConsecL':<8} {'Trd/Day':<8}")
    print(f"  {'─'*4} {'─'*32} {'─'*8} {'─'*6} {'─'*7} {'─'*8} {'─'*12} {'─'*7} {'─'*7} {'─'*8} {'─'*8}")

    for rank, (name, r) in enumerate(ranked, 1):
        icon = "🏆" if rank <= 3 and r['edge'] > 0 else "  "
        print(f"  {icon}{rank:<3} {name:<32} {r['trades']:>6} {r['wins']:>5} {r['win_rate']:>5.1f}% "
              f"{r['edge']:>+6.1f}% ${r['net_pnl']:>+10,.2f} {r['profit_factor']:>5.2f} "
              f"{r['max_drawdown']:>5.1f}% {r['max_consec_loss']:>6} {r['avg_trades_per_day']:>6.1f}")

    # ──── VALIDATION: 1H vs 5M comparison ────
    print(f"\n{'═' * 100}")
    print(f"  CROSS-VALIDATION: 5-min vs 1-hour results")
    print(f"{'═' * 100}")
    print(f"\n  {'Strategy':<32} {'5m WR%':<9} {'5m Edge':<10} {'1h WR%':<9} {'1h Edge':<10} {'Consistent?'}")
    print(f"  {'─'*32} {'─'*9} {'─'*10} {'─'*9} {'─'*10} {'─'*12}")

    for name in results_5m:
        r5 = results_5m[name]
        r1 = results_1h.get(name, {"win_rate": 0, "edge": 0, "trades": 0})
        consistent = "✓ YES" if (r5['edge'] > 0 and r1['edge'] > 0) else ("✗ NO" if r5['edge'] > 0 or r1['edge'] > 0 else "— BOTH NEG")
        print(f"  {name:<32} {r5['win_rate']:>5.1f}%  {r5['edge']:>+6.1f}%    {r1['win_rate']:>5.1f}%  {r1['edge']:>+6.1f}%    {consistent}")

    # ──── BEST STRATEGY DETAIL ────
    if best_combo:
        bname, bexpiry, bresult = best_combo
        print(f"\n{'═' * 100}")
        print(f"  🏆 BEST OVERALL COMBINATION")
        print(f"{'═' * 100}")
        print(f"  Strategy: {bname}")
        print(f"  Expiry:   {bexpiry * 5} minutes ({bexpiry} candles on M5)")
        print(f"  Win Rate: {bresult['win_rate']}%")
        print(f"  Edge:     {bresult['edge']:+.1f}% over breakeven ({bresult['breakeven_wr']}%)")
        print(f"  Trades:   {bresult['trades']} ({bresult['avg_trades_per_day']}/day)")
        print(f"  Net P&L:  ${bresult['net_pnl']:+,.2f} (at ${STAKE}/trade)")
        print(f"  PF:       {bresult['profit_factor']}")
        print(f"  Max DD:   {bresult['max_drawdown']}%")

    # ──── MONEY MANAGEMENT SIMULATION ────
    print(f"\n{'═' * 100}")
    print(f"  PHASE 5: MONEY MANAGEMENT SIMULATION")
    print(f"  Starting capital: $1,000 | Best strategy applied with different risk levels")
    print(f"{'═' * 100}")

    # Re-run best strategy to get trade sequence
    if best_combo:
        bname, bexpiry, _ = best_combo
        strat_fn, uses_sr = all_strategies[bname]
        all_trades = []
        for pair_name, df in data_5m.items():
            df = precompute_indicators(df.copy())
            sr_levels = find_support_resistance(df.iloc[:SR_LOOKBACK*3], SR_LOOKBACK) if uses_sr else None
            if uses_sr:
                trades = run_backtest(df, strat_fn, bname, sr_levels=sr_levels,
                                     expiry_candles=bexpiry, payout_pct=PAYOUT_PCT)
            else:
                trades = run_backtest(df, strat_fn, bname,
                                     expiry_candles=bexpiry, payout_pct=PAYOUT_PCT)
            for t in trades:
                t['pair'] = pair_name
            all_trades.extend(trades)

        # Sort by datetime
        all_trades.sort(key=lambda t: t['datetime'])

        risk_levels = [1, 2, 3, 5]
        print(f"\n  {'Risk %':<10} {'Final Capital':<16} {'Return':<12} {'Max DD':<10} {'Trades'}")
        print(f"  {'─'*10} {'─'*16} {'─'*12} {'─'*10} {'─'*8}")

        for risk_pct in risk_levels:
            capital = 1000
            peak = 1000
            max_dd = 0
            for t in all_trades:
                trade_size = capital * risk_pct / 100
                if t['win']:
                    capital += trade_size * PAYOUT_PCT / 100
                else:
                    capital -= trade_size
                if capital <= 0:
                    capital = 0
                    break
                peak = max(peak, capital)
                dd = (peak - capital) / peak * 100
                max_dd = max(max_dd, dd)

            ret = (capital / 1000 - 1) * 100
            print(f"  {risk_pct}%{'':<8} ${capital:>12,.2f}   {ret:>+8.1f}%   {max_dd:>6.1f}%   {len(all_trades)}")

    # ──── SAVE RESULTS ────
    print(f"\n{'═' * 100}")
    print(f"  SAVING RESULTS")
    print(f"{'═' * 100}")

    # Save summary
    summary = []
    for name, r in ranked:
        summary.append({
            'strategy': name,
            'trades': r['trades'],
            'wins': r['wins'],
            'losses': r['losses'],
            'win_rate_pct': r['win_rate'],
            'breakeven_wr_pct': r['breakeven_wr'],
            'edge_pct': r['edge'],
            'net_pnl': r['net_pnl'],
            'profit_factor': r['profit_factor'],
            'max_drawdown_pct': r['max_drawdown'],
            'max_consecutive_losses': r['max_consec_loss'],
            'avg_trades_per_day': r['avg_trades_per_day'],
        })

    summary_df = pd.DataFrame(summary)
    summary_path = f"{OUTPUT_DIR}/binary_backtest_results.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"  Summary: {summary_path}")

    # Save all trades from best strategy
    if best_combo and all_trades:
        trades_df = pd.DataFrame(all_trades)
        trades_path = f"{OUTPUT_DIR}/binary_best_strategy_trades.csv"
        trades_df.to_csv(trades_path, index=False)
        print(f"  Trades:  {trades_path}")

    elapsed = time.time() - t0
    print(f"\n  Done in {elapsed:.1f}s")
    print("=" * 100)


if __name__ == "__main__":
    main()
