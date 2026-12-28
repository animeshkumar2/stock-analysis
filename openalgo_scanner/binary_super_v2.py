#!/usr/bin/env python3
"""
Binary Options Super Strategy V2 — Enhanced with Session + Trend + Volatility Filters
======================================================================================
V1 showed: raw strategies barely beat 50%. The edge comes from FILTERING.

Key improvements in V2:
  1. SESSION FILTER: Only trade during London-NY overlap (highest liquidity)
  2. TREND FILTER: Only trade in direction of 1-hour trend (higher TF alignment)
  3. VOLATILITY FILTER: Skip low-vol (noise) and extreme-vol (chaos) candles
  4. CANDLE BODY FILTER: Skip doji/indecision candles
  5. COOLDOWN: Min 3 candles between trades (avoid clustering)
  6. BETTER S/R: Rolling S/R recalculated more frequently

Tests individual strategies + combined strategies with each filter layer,
showing how each filter improves (or not) the win rate.
"""

import warnings
warnings.filterwarnings("ignore")

import time
from datetime import datetime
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

PAYOUT_PCT = 80
STAKE = 100
EXPIRY_CANDLES = 3  # 15 min on M5
COOLDOWN_CANDLES = 3

# Indicator params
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
SR_LOOKBACK = 100
ATR_PERIOD = 14

# Session filter: London-NY overlap hours (UTC)
# London: 07:00-16:00 UTC, NY: 12:00-21:00 UTC, Overlap: 12:00-16:00 UTC
# Extended window: 08:00-17:00 UTC to capture London morning + overlap
SESSION_START_UTC = 8   # 08:00 UTC
SESSION_END_UTC = 17    # 17:00 UTC

OUTPUT_DIR = "/Users/ANKUMAR2503/stock-analysis/openalgo_scanner"


# ═══════════════════════════════════════════════════════════════════
# DATA DOWNLOAD
# ═══════════════════════════════════════════════════════════════════

def download_data():
    print("  Downloading 5-min forex data...")
    data = {}
    for symbol, name in FOREX_PAIRS.items():
        df = yf.download(symbol, period="60d", interval="5m", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)
        df = df.dropna()
        # Convert to UTC if needed
        if df.index.tz is not None:
            df.index = df.index.tz_convert('UTC')
        else:
            df.index = df.index.tz_localize('UTC')
        data[name] = df
        print(f"    {name}: {len(df)} candles")
    return data


# ═══════════════════════════════════════════════════════════════════
# INDICATORS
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
    width = (upper - lower) / ma
    return upper, ma, lower, width


def compute_ema(closes, period):
    return closes.ewm(span=period, adjust=False).mean()


def compute_macd(closes, fast=12, slow=26, signal=9):
    ef = closes.ewm(span=fast, adjust=False).mean()
    es = closes.ewm(span=slow, adjust=False).mean()
    ml = ef - es
    sl = ml.ewm(span=signal, adjust=False).mean()
    return ml, sl, ml - sl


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


def find_sr_levels(df, end_idx, lookback=100, min_touches=2, tolerance_pct=0.0008):
    start = max(0, end_idx - lookback)
    sub = df.iloc[start:end_idx+1]
    levels = []
    h = sub['high'].values
    l = sub['low'].values

    for i in range(2, len(sub) - 2):
        if h[i] > h[i-1] and h[i] > h[i-2] and h[i] > h[i+1] and h[i] > h[i+2]:
            levels.append(h[i])
        if l[i] < l[i-1] and l[i] < l[i-2] and l[i] < l[i+1] and l[i] < l[i+2]:
            levels.append(l[i])

    if not levels:
        return []

    levels.sort()
    clusters = []
    current = [levels[0]]
    for lv in levels[1:]:
        if abs(lv - current[-1]) / current[-1] < tolerance_pct:
            current.append(lv)
        else:
            clusters.append(current)
            current = [lv]
    clusters.append(current)

    sr = [(np.mean(c), len(c)) for c in clusters if len(c) >= min_touches]
    sr.sort(key=lambda x: -x[1])
    return [lv for lv, _ in sr[:8]]


def precompute(df):
    c = df['close'].astype(float)
    h = df['high'].astype(float)
    l = df['low'].astype(float)

    df['rsi'] = compute_rsi(c, RSI_PERIOD)
    df['bb_upper'], df['bb_mid'], df['bb_lower'], df['bb_width'] = compute_bollinger(c, BB_PERIOD, BB_STD)
    df['ema_fast'] = compute_ema(c, EMA_FAST)
    df['ema_slow'] = compute_ema(c, EMA_SLOW)
    df['ema_trend'] = compute_ema(c, EMA_TREND)
    df['macd'], df['macd_signal'], df['macd_hist'] = compute_macd(c)
    df['stoch_k'], df['stoch_d'] = compute_stoch_rsi(c)
    df['atr'] = compute_atr(h, l, c)
    df['bb_width_pct'] = df['bb_width'].rolling(200).rank(pct=True) * 100

    # Higher timeframe trend: 1-hour EMA using rolling 12 candles (12 × 5min = 1h)
    df['ema_1h'] = c.rolling(12 * 50).mean()  # ~50-period 1H EMA equivalent
    # Simpler: use 200-period EMA as major trend
    df['ema_200'] = compute_ema(c, 200)

    # Candle body size relative to ATR
    df['body_ratio'] = (df['close'] - df['open']).abs() / df['atr']

    return df


# ═══════════════════════════════════════════════════════════════════
# FILTER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def is_session_active(timestamp):
    """Check if within London-NY overlap window."""
    hour = timestamp.hour
    return SESSION_START_UTC <= hour < SESSION_END_UTC


def passes_volatility_filter(df, i):
    """Skip extreme low or high volatility."""
    wp = df['bb_width_pct'].iloc[i]
    if pd.isna(wp):
        return True  # Allow if can't calculate
    return 15 < wp < 90  # Skip bottom 15% (noise) and top 10% (chaos)


def passes_candle_filter(df, i):
    """Skip doji/indecision candles (body too small relative to range)."""
    br = df['body_ratio'].iloc[i]
    if pd.isna(br):
        return True
    return br > 0.15  # Body must be >15% of ATR


def get_trend_direction(df, i):
    """Get higher-timeframe trend direction. 1=up, -1=down, 0=neutral."""
    c = float(df['close'].iloc[i])
    e200 = df['ema_200'].iloc[i]
    et = df['ema_trend'].iloc[i]
    if pd.isna(e200) or pd.isna(et):
        return 0
    if c > e200 and c > et:
        return 1
    if c < e200 and c < et:
        return -1
    return 0


def passes_trend_filter(df, i, signal):
    """Trade must be in direction of higher-TF trend."""
    trend = get_trend_direction(df, i)
    if trend == 0:
        return True  # Allow when neutral
    return signal == trend


# ═══════════════════════════════════════════════════════════════════
# STRATEGY SIGNALS (same as V1)
# ═══════════════════════════════════════════════════════════════════

def sig_rsi(df, i):
    if i < 2: return 0
    rsi, rsi_p = df['rsi'].iloc[i], df['rsi'].iloc[i-1]
    if pd.isna(rsi) or pd.isna(rsi_p): return 0
    if rsi_p < 30 and rsi > rsi_p: return 1
    if rsi_p > 70 and rsi < rsi_p: return -1
    return 0


def sig_bb_touch(df, i):
    if i < 1: return 0
    c, o = float(df['close'].iloc[i]), float(df['open'].iloc[i])
    bl, bu = df['bb_lower'].iloc[i], df['bb_upper'].iloc[i]
    if pd.isna(bl) or pd.isna(bu): return 0
    lo, hi = float(df['low'].iloc[i]), float(df['high'].iloc[i])
    if lo <= bl and c > o: return 1
    if hi >= bu and c < o: return -1
    return 0


def sig_ema_cross(df, i):
    if i < 2: return 0
    ef, es = df['ema_fast'].iloc[i], df['ema_slow'].iloc[i]
    efp, esp = df['ema_fast'].iloc[i-1], df['ema_slow'].iloc[i-1]
    if pd.isna(ef) or pd.isna(es): return 0
    if efp <= esp and ef > es: return 1
    if efp >= esp and ef < es: return -1
    return 0


def sig_macd(df, i):
    if i < 2: return 0
    h0, h1, h2 = df['macd_hist'].iloc[i], df['macd_hist'].iloc[i-1], df['macd_hist'].iloc[i-2]
    if pd.isna(h0) or pd.isna(h1) or pd.isna(h2): return 0
    if h2 > h1 and h0 > h1 and h1 < 0: return 1
    if h2 < h1 and h0 < h1 and h1 > 0: return -1
    return 0


def sig_engulfing(df, i):
    if i < 1: return 0
    o, h, l, c = float(df['open'].iloc[i]), float(df['high'].iloc[i]), float(df['low'].iloc[i]), float(df['close'].iloc[i])
    po, ph, pl, pc = float(df['open'].iloc[i-1]), float(df['high'].iloc[i-1]), float(df['low'].iloc[i-1]), float(df['close'].iloc[i-1])
    # Bullish engulfing
    if pc < po and c > o and o <= pc and c >= po and abs(c-o) > abs(pc-po):
        return 1
    # Bearish engulfing
    if pc > po and c < o and o >= pc and c <= po and abs(c-o) > abs(pc-po):
        return -1
    return 0


def sig_stoch(df, i):
    if i < 2: return 0
    k, d = df['stoch_k'].iloc[i], df['stoch_d'].iloc[i]
    kp, dp = df['stoch_k'].iloc[i-1], df['stoch_d'].iloc[i-1]
    if pd.isna(k) or pd.isna(d) or pd.isna(kp) or pd.isna(dp): return 0
    if kp < 20 and dp < 20 and k > d and kp <= dp: return 1
    if kp > 80 and dp > 80 and k < d and kp >= dp: return -1
    return 0


def sig_sr_bounce(df, i, sr_levels):
    if i < 1 or not sr_levels: return 0
    c, o = float(df['close'].iloc[i]), float(df['open'].iloc[i])
    lo, hi = float(df['low'].iloc[i]), float(df['high'].iloc[i])
    for lv in sr_levels:
        dist = abs(c - lv) / lv
        if dist < 0.001:
            if c > o and lo <= lv * 1.001: return 1
            if c < o and hi >= lv * 0.999: return -1
    return 0


def is_pin_bar(df, i, direction):
    o, h, l, c = float(df['open'].iloc[i]), float(df['high'].iloc[i]), float(df['low'].iloc[i]), float(df['close'].iloc[i])
    body = abs(c - o)
    uw = h - max(o, c)
    lw = min(o, c) - l
    rng = h - l
    atr = df['atr'].iloc[i]
    if pd.isna(atr) or rng < atr * 0.3: return False
    if direction == 1: return lw > body * 2 and lw > uw * 2
    return uw > body * 2 and uw > lw * 2


# ═══════════════════════════════════════════════════════════════════
# COMBINED SUPER STRATEGIES
# ═══════════════════════════════════════════════════════════════════

def super_triple(df, i, sr_levels):
    """BB Touch + RSI Extreme + Engulfing — all 3 agree."""
    b = sig_bb_touch(df, i)
    r = sig_rsi(df, i)
    e = sig_engulfing(df, i)
    if b == 1 and r == 1 and e == 1: return 1
    if b == -1 and r == -1 and e == -1: return -1
    return 0


def super_dual(df, i, sr_levels):
    """Any 2 of (BB, RSI, Engulfing) agree."""
    sigs = [sig_bb_touch(df, i), sig_rsi(df, i), sig_engulfing(df, i)]
    if sigs.count(1) >= 2: return 1
    if sigs.count(-1) >= 2: return -1
    return 0


def super_momentum(df, i, sr_levels):
    """EMA Cross + MACD + Stochastic agree."""
    e = sig_ema_cross(df, i)
    m = sig_macd(df, i)
    s = sig_stoch(df, i)
    if e == 1 and m == 1 and s == 1: return 1
    if e == -1 and m == -1 and s == -1: return -1
    return 0


def super_ultimate(df, i, sr_levels):
    """S/R + BB + RSI + Engulfing — 4 layer filter."""
    s = sig_sr_bounce(df, i, sr_levels)
    b = sig_bb_touch(df, i)
    r = sig_rsi(df, i)
    e = sig_engulfing(df, i)
    if s == 1 and b == 1 and r == 1 and e == 1: return 1
    if s == -1 and b == -1 and r == -1 and e == -1: return -1
    return 0


def super_snr_pa(df, i, sr_levels):
    """S/R + (Engulfing OR Pin Bar) + RSI confirm."""
    if i < 2 or not sr_levels: return 0
    c = float(df['close'].iloc[i])
    near = False
    for lv in sr_levels:
        if abs(c - lv) / lv < 0.0012:
            near = True; break
    if not near: return 0
    rsi = df['rsi'].iloc[i]
    if pd.isna(rsi): return 0
    e = sig_engulfing(df, i)
    pb = is_pin_bar(df, i, 1)
    ps = is_pin_bar(df, i, -1)
    if (e == 1 or pb) and rsi < 40: return 1
    if (e == -1 or ps) and rsi > 60: return -1
    return 0


def super_bb_rsi_trend_nowrap(df, i):
    """BB Touch + RSI + Trend alignment — the 'smart' reversal."""
    b = sig_bb_touch(df, i)
    r = sig_rsi(df, i)
    if b == 0 or r == 0 or b != r: return 0
    # Check higher-TF trend: we want mean-reversion TOWARD trend
    trend = get_trend_direction(df, i)
    if b == 1 and trend >= 0: return 1  # Buying dip in uptrend/neutral
    if b == -1 and trend <= 0: return -1  # Selling rally in downtrend/neutral
    return 0


def super_confluence_5_nowrap(df, i):
    """
    Ultimate Confluence: Count agreement across 5 indicators.
    Need 3+ to agree. Weighted by quality.
    """
    sigs = [
        sig_rsi(df, i),
        sig_bb_touch(df, i),
        sig_engulfing(df, i),
        sig_macd(df, i),
        sig_stoch(df, i),
    ]
    call_count = sigs.count(1)
    put_count = sigs.count(-1)
    if call_count >= 3: return 1
    if put_count >= 3: return -1
    return 0


# ═══════════════════════════════════════════════════════════════════
# BACKTEST ENGINE
# ═══════════════════════════════════════════════════════════════════

def evaluate_trade(df, entry_idx, direction, expiry):
    exit_idx = entry_idx + expiry
    if exit_idx >= len(df): return None
    entry = float(df['close'].iloc[entry_idx])
    exit_p = float(df['close'].iloc[exit_idx])
    if direction == 1: return exit_p > entry
    return exit_p < entry


def run_backtest(df, strat_fn, use_sr=False, use_session=False, use_trend=False,
                 use_vol=False, use_candle=False, expiry=3, cooldown=3):
    warmup = 250
    trades = []
    cd = 0
    sr_levels = []

    for i in range(warmup, len(df) - expiry):
        if cd > 0:
            cd -= 1
            continue

        # Session filter
        if use_session and not is_session_active(df.index[i]):
            continue

        # Update S/R periodically
        if use_sr and i % 100 == 0:
            sr_levels = find_sr_levels(df, i, SR_LOOKBACK)

        # Get signal (all strategies now accept sr_levels uniformly)
        signal = strat_fn(df, i, sr_levels)

        if signal == 0:
            continue

        # Volatility filter
        if use_vol and not passes_volatility_filter(df, i):
            continue

        # Candle filter
        if use_candle and not passes_candle_filter(df, i):
            continue

        # Trend filter
        if use_trend and not passes_trend_filter(df, i, signal):
            continue

        # Evaluate
        result = evaluate_trade(df, i, signal, expiry)
        if result is None:
            continue

        pnl = STAKE * PAYOUT_PCT / 100 if result else -STAKE
        trades.append({
            'dt': df.index[i],
            'dir': 'CALL' if signal == 1 else 'PUT',
            'win': result,
            'pnl': pnl,
        })
        cd = cooldown

    return trades


def analyze(name, trades):
    if not trades:
        return {"name": name, "trades": 0, "wr": 0, "edge": 0, "pnl": 0, "pf": 0, "mcl": 0}
    w = sum(1 for t in trades if t['win'])
    wr = w / len(trades) * 100
    be = 100 / (1 + PAYOUT_PCT / 100)
    edge = wr - be
    pnl = sum(t['pnl'] for t in trades)
    gp = sum(t['pnl'] for t in trades if t['pnl'] > 0)
    gl = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
    pf = gp / gl if gl > 0 else 999
    mcl = 0
    cl = 0
    for t in trades:
        if not t['win']:
            cl += 1
            mcl = max(mcl, cl)
        else:
            cl = 0
    return {"name": name, "trades": len(trades), "wr": round(wr, 1), "edge": round(edge, 1),
            "pnl": round(pnl, 2), "pf": round(pf, 2), "mcl": mcl}


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print("=" * 110)
    print("  BINARY OPTIONS SUPER STRATEGY V2 — With Session + Trend + Volatility Filters")
    print(f"  Payout: {PAYOUT_PCT}% | Breakeven: {100/(1+PAYOUT_PCT/100):.1f}% | Expiry: {EXPIRY_CANDLES*5}min | Cooldown: {COOLDOWN_CANDLES} candles")
    print("=" * 110)

    data = download_data()

    # Wrap individual strategies to accept sr_levels param uniformly
    def wrap(fn):
        def wrapped(df, i, sr_levels):
            return fn(df, i)
        return wrapped

    strategies = {
        "RSI Reversal":        (wrap(sig_rsi), False),
        "BB Touch":            (wrap(sig_bb_touch), False),
        "EMA Cross":           (wrap(sig_ema_cross), False),
        "MACD Histogram":      (wrap(sig_macd), False),
        "Engulfing":           (wrap(sig_engulfing), False),
        "StochRSI":            (wrap(sig_stoch), False),
        "S/R Bounce":          (sig_sr_bounce, True),
        "SUPER: Triple":       (super_triple, True),
        "SUPER: Dual":         (super_dual, True),
        "SUPER: Momentum":     (super_momentum, True),
        "SUPER: Ultimate4":    (super_ultimate, True),
        "SUPER: SNR+PA":       (super_snr_pa, True),
        "SUPER: BB+RSI+Trend": (wrap(super_bb_rsi_trend_nowrap), False),
        "SUPER: Confluence5":  (wrap(super_confluence_5_nowrap), False),
    }

    # ──── PHASE 1: Raw strategies (no filters) ────
    print(f"\n{'═'*110}")
    print(f"  PHASE 1: RAW STRATEGIES (no filters)")
    print(f"{'═'*110}")
    print(f"  {'Strategy':<25} {'Trades':>7} {'WR%':>7} {'Edge%':>7} {'P&L':>12} {'PF':>6} {'MaxCL':>6}")
    print(f"  {'─'*25} {'─'*7} {'─'*7} {'─'*7} {'─'*12} {'─'*6} {'─'*6}")

    raw_results = {}
    for name, (fn, use_sr) in strategies.items():
        all_t = []
        for pair, df in data.items():
            df = precompute(df.copy())
            trades = run_backtest(df, fn, use_sr=use_sr, use_session=False, use_trend=False,
                                use_vol=False, use_candle=False, expiry=EXPIRY_CANDLES, cooldown=COOLDOWN_CANDLES)
            all_t.extend(trades)
        r = analyze(name, all_t)
        raw_results[name] = r
        mark = " ★" if r['edge'] > 0 else ""
        print(f"  {name:<25} {r['trades']:>7} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+10,.2f} {r['pf']:>5.2f} {r['mcl']:>5}{mark}")

    # ──── PHASE 2: With SESSION filter only ────
    print(f"\n{'═'*110}")
    print(f"  PHASE 2: + SESSION FILTER (London-NY overlap, {SESSION_START_UTC}:00-{SESSION_END_UTC}:00 UTC)")
    print(f"{'═'*110}")
    print(f"  {'Strategy':<25} {'Trades':>7} {'WR%':>7} {'Edge%':>7} {'P&L':>12} {'PF':>6} {'Δ Edge':>7}")
    print(f"  {'─'*25} {'─'*7} {'─'*7} {'─'*7} {'─'*12} {'─'*6} {'─'*7}")

    session_results = {}
    for name, (fn, use_sr) in strategies.items():
        all_t = []
        for pair, df in data.items():
            df = precompute(df.copy())
            trades = run_backtest(df, fn, use_sr=use_sr, use_session=True, use_trend=False,
                                use_vol=False, use_candle=False, expiry=EXPIRY_CANDLES, cooldown=COOLDOWN_CANDLES)
            all_t.extend(trades)
        r = analyze(name, all_t)
        session_results[name] = r
        delta = r['edge'] - raw_results[name]['edge']
        mark = " ★" if r['edge'] > 0 else ""
        print(f"  {name:<25} {r['trades']:>7} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+10,.2f} {r['pf']:>5.2f} {delta:>+6.1f}%{mark}")

    # ──── PHASE 3: Session + Volatility filter ────
    print(f"\n{'═'*110}")
    print(f"  PHASE 3: + SESSION + VOLATILITY FILTER")
    print(f"{'═'*110}")
    print(f"  {'Strategy':<25} {'Trades':>7} {'WR%':>7} {'Edge%':>7} {'P&L':>12} {'PF':>6} {'Δ Edge':>7}")
    print(f"  {'─'*25} {'─'*7} {'─'*7} {'─'*7} {'─'*12} {'─'*6} {'─'*7}")

    sv_results = {}
    for name, (fn, use_sr) in strategies.items():
        all_t = []
        for pair, df in data.items():
            df = precompute(df.copy())
            trades = run_backtest(df, fn, use_sr=use_sr, use_session=True, use_trend=False,
                                use_vol=True, use_candle=False, expiry=EXPIRY_CANDLES, cooldown=COOLDOWN_CANDLES)
            all_t.extend(trades)
        r = analyze(name, all_t)
        sv_results[name] = r
        delta = r['edge'] - raw_results[name]['edge']
        mark = " ★" if r['edge'] > 0 else ""
        print(f"  {name:<25} {r['trades']:>7} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+10,.2f} {r['pf']:>5.2f} {delta:>+6.1f}%{mark}")

    # ──── PHASE 4: ALL FILTERS (Session + Vol + Candle + Trend) ────
    print(f"\n{'═'*110}")
    print(f"  PHASE 4: ALL FILTERS (Session + Volatility + Candle + Trend)")
    print(f"{'═'*110}")
    print(f"  {'Strategy':<25} {'Trades':>7} {'WR%':>7} {'Edge%':>7} {'P&L':>12} {'PF':>6} {'Δ Edge':>7}")
    print(f"  {'─'*25} {'─'*7} {'─'*7} {'─'*7} {'─'*12} {'─'*6} {'─'*7}")

    full_results = {}
    for name, (fn, use_sr) in strategies.items():
        all_t = []
        for pair, df in data.items():
            df = precompute(df.copy())
            trades = run_backtest(df, fn, use_sr=use_sr, use_session=True, use_trend=True,
                                use_vol=True, use_candle=True, expiry=EXPIRY_CANDLES, cooldown=COOLDOWN_CANDLES)
            all_t.extend(trades)
        r = analyze(name, all_t)
        full_results[name] = r
        delta = r['edge'] - raw_results[name]['edge']
        mark = " ★" if r['edge'] > 0 else ""
        print(f"  {name:<25} {r['trades']:>7} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+10,.2f} {r['pf']:>5.2f} {delta:>+6.1f}%{mark}")

    # ──── PHASE 5: EXPIRY SWEEP for top strategies with all filters ────
    print(f"\n{'═'*110}")
    print(f"  PHASE 5: EXPIRY SWEEP (All filters ON, testing 5-30 min expiries)")
    print(f"{'═'*110}")

    # Get strategies that had positive or near-positive edge with full filters
    top_names = sorted(full_results.keys(), key=lambda n: full_results[n]['edge'], reverse=True)[:6]

    print(f"  {'Strategy':<25} {'Expiry':>8} {'Trades':>7} {'WR%':>7} {'Edge%':>7} {'P&L':>12} {'PF':>6}")
    print(f"  {'─'*25} {'─'*8} {'─'*7} {'─'*7} {'─'*7} {'─'*12} {'─'*6}")

    best_overall = None
    best_edge = -999

    for name in top_names:
        fn, use_sr = strategies[name]
        for exp in [1, 2, 3, 4, 5, 6]:
            all_t = []
            for pair, df in data.items():
                df = precompute(df.copy())
                trades = run_backtest(df, fn, use_sr=use_sr, use_session=True, use_trend=True,
                                    use_vol=True, use_candle=True, expiry=exp, cooldown=COOLDOWN_CANDLES)
                all_t.extend(trades)
            r = analyze(f"{name} E{exp}", all_t)
            mark = " ★" if r['edge'] > 0 and r['trades'] >= 10 else ""
            print(f"  {name:<25} {exp*5:>5}min {r['trades']:>7} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+10,.2f} {r['pf']:>5.2f}{mark}")

            if r['edge'] > best_edge and r['trades'] >= 10:
                best_edge = r['edge']
                best_overall = (name, exp, r)

    # ──── FINAL COMPARISON TABLE ────
    print(f"\n{'═'*110}")
    print(f"  FINAL COMPARISON: RAW vs FILTERED (sorted by Filtered Edge)")
    print(f"{'═'*110}")
    print(f"  {'Strategy':<25} {'Raw WR%':>8} {'Raw Edge':>9} {'Filt WR%':>9} {'Filt Edge':>10} {'Improvement':>12} {'Trades':>7}")
    print(f"  {'─'*25} {'─'*8} {'─'*9} {'─'*9} {'─'*10} {'─'*12} {'─'*7}")

    for name in sorted(full_results.keys(), key=lambda n: full_results[n]['edge'], reverse=True):
        rr = raw_results[name]
        fr = full_results[name]
        imp = fr['edge'] - rr['edge']
        mark = " 🏆" if fr['edge'] > 0 and fr['trades'] >= 10 else (" ★" if fr['edge'] > -3 else "")
        print(f"  {name:<25} {rr['wr']:>6.1f}% {rr['edge']:>+7.1f}%  {fr['wr']:>6.1f}% {fr['edge']:>+8.1f}%  {imp:>+10.1f}%  {fr['trades']:>6}{mark}")

    # ──── MONEY MANAGEMENT ────
    if best_overall:
        bname, bexp, br = best_overall
        fn, use_sr = strategies[bname]

        print(f"\n{'═'*110}")
        print(f"  🏆 BEST COMBINATION: {bname} | {bexp*5}min expiry | All filters ON")
        print(f"     WR: {br['wr']}% | Edge: {br['edge']:+.1f}% | Trades: {br['trades']} | PF: {br['pf']}")
        print(f"{'═'*110}")

        # Get trade sequence
        all_t = []
        for pair, df in data.items():
            df = precompute(df.copy())
            trades = run_backtest(df, fn, use_sr=use_sr, use_session=True, use_trend=True,
                                use_vol=True, use_candle=True, expiry=bexp, cooldown=COOLDOWN_CANDLES)
            all_t.extend(trades)
        all_t.sort(key=lambda t: t['dt'])

        print(f"\n  MONEY MANAGEMENT SIMULATION ($1,000 starting capital)")
        print(f"  {'Risk%':<8} {'Final $':>12} {'Return':>10} {'MaxDD':>8}")
        print(f"  {'─'*8} {'─'*12} {'─'*10} {'─'*8}")

        for risk in [1, 2, 3, 5]:
            cap = 1000
            peak = 1000
            mdd = 0
            for t in all_t:
                sz = cap * risk / 100
                if t['win']:
                    cap += sz * PAYOUT_PCT / 100
                else:
                    cap -= sz
                if cap <= 0:
                    cap = 0; break
                peak = max(peak, cap)
                dd = (peak - cap) / peak * 100
                mdd = max(mdd, dd)
            ret = (cap / 1000 - 1) * 100
            print(f"  {risk}%{'':<6} ${cap:>10,.2f}  {ret:>+8.1f}%  {mdd:>6.1f}%")

    # ──── SAVE ────
    rows = []
    for phase, results in [("Raw", raw_results), ("Session", session_results),
                           ("Sess+Vol", sv_results), ("AllFilters", full_results)]:
        for name, r in results.items():
            rows.append({"phase": phase, **r})
    pd.DataFrame(rows).to_csv(f"{OUTPUT_DIR}/binary_v2_results.csv", index=False)
    print(f"\n  Saved: {OUTPUT_DIR}/binary_v2_results.csv")

    print(f"\n  Done in {time.time()-t0:.0f}s")
    print("=" * 110)


if __name__ == "__main__":
    main()
