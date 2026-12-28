#!/usr/bin/env python3
"""
Crypto F&O Strategy Backtest — All Strategies + Combinations
=============================================================
Tests 12+ strategies on BTC, ETH, SOL using asymmetric R/R (futures-style).
Unlike binary (all-or-nothing), F&O uses stop-loss and take-profit.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import warnings, time, sys, math
from collections import defaultdict

warnings.filterwarnings("ignore")

# ─── CONFIG ───
INITIAL_CAPITAL = 100_000
RISK_PER_TRADE = 0.02       # 2% of capital per trade
COMMISSION = 0.0008          # 0.08% round trip (maker on Delta)
SLIPPAGE = 0.0005            # 0.05%

ASSETS = {
    "BTC-USD": "BTC",
    "ETH-USD": "ETH",
    "SOL-USD": "SOL",
}

def fetch_data(symbol, period="2y", interval="1h"):
    """Fetch OHLCV data"""
    df = yf.download(symbol, period=period, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower).dropna()
    if df.index.tz:
        df.index = df.index.tz_convert("UTC")
    else:
        df.index = df.index.tz_localize("UTC")
    return df


def fetch_daily(symbol, period="5y"):
    """Fetch daily data for longer-term strategies"""
    df = yf.download(symbol, period=period, interval="1d", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower).dropna()
    return df


# ═══════════════════════════════════════════════════════════════
#  INDICATOR LIBRARY
# ═══════════════════════════════════════════════════════════════

def sma(s, n): return s.rolling(n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(s, n=14):
    d = s.diff()
    g = d.where(d > 0, 0.0)
    l = (-d).where(d < 0, 0.0)
    ag = g.ewm(alpha=1/n, min_periods=n).mean()
    al = l.ewm(alpha=1/n, min_periods=n).mean()
    return 100 - (100 / (1 + ag / al))

def rsi_period(s, n=2):
    """Short-period RSI for ConnorsRSI"""
    return rsi(s, n)

def atr(h, l, c, n=14):
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def bollinger(c, n=20, k=2):
    m = c.rolling(n).mean()
    s = c.rolling(n).std(ddof=0)
    return m, m + k * s, m - k * s

def keltner(c, h, l, n=20, k=1.5, atr_n=14):
    m = ema(c, n)
    a = atr(h, l, c, atr_n)
    return m, m + k * a, m - k * a

def macd(c, fast=12, slow=26, signal=9):
    f = ema(c, fast)
    s = ema(c, slow)
    line = f - s
    sig = ema(line, signal)
    hist = line - sig
    return line, sig, hist

def vwap(h, l, c, v, n=20):
    tp = (h + l + c) / 3
    return (tp * v).rolling(n).sum() / v.rolling(n).sum()


# ═══════════════════════════════════════════════════════════════
#  BACKTESTER ENGINE (F&O style with SL/TP)
# ═══════════════════════════════════════════════════════════════

def backtest_fno(df, signals, sl_mult=1.5, tp_mult=3.0, max_hold=None, use_trailing=False):
    """
    F&O backtest engine with asymmetric risk/reward.
    
    signals: list of dicts with keys:
        - idx: integer index into df
        - direction: 'long' or 'short'
        - atr: ATR value at signal (for SL/TP calculation)
    
    Returns: list of trade dicts
    """
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    n = len(c)
    trades = []
    
    i = 0
    sig_idx = 0
    in_trade = False
    
    # Sort signals by index
    signals = sorted(signals, key=lambda x: x["idx"])
    
    for sig in signals:
        entry_bar = sig["idx"] + 1  # Enter on next bar
        if entry_bar >= n - 1:
            continue
        
        direction = sig["direction"]
        entry_price = c[entry_bar]
        atr_val = sig["atr"]
        
        if atr_val <= 0 or np.isnan(atr_val):
            continue
        
        sl_dist = atr_val * sl_mult
        tp_dist = atr_val * tp_mult
        
        if direction == "long":
            sl_price = entry_price - sl_dist
            tp_price = entry_price + tp_dist
        else:
            sl_price = entry_price + sl_dist
            tp_price = entry_price - tp_dist
        
        # Walk forward bar by bar
        exit_price = None
        exit_reason = None
        best_price = entry_price
        
        hold_limit = max_hold if max_hold else min(200, n - entry_bar - 1)
        
        for j in range(1, hold_limit):
            bar = entry_bar + j
            if bar >= n:
                break
            
            if direction == "long":
                # Check SL (hit low)
                if l[bar] <= sl_price:
                    exit_price = sl_price
                    exit_reason = "SL"
                    break
                # Check TP (hit high)
                if h[bar] >= tp_price:
                    exit_price = tp_price
                    exit_reason = "TP"
                    break
                # Trailing stop
                if use_trailing and h[bar] > best_price:
                    best_price = h[bar]
                    sl_price = max(sl_price, best_price - atr_val * sl_mult)
            else:
                # Check SL (hit high)
                if h[bar] >= sl_price:
                    exit_price = sl_price
                    exit_reason = "SL"
                    break
                # Check TP (hit low)
                if l[bar] <= tp_price:
                    exit_price = tp_price
                    exit_reason = "TP"
                    break
                # Trailing stop
                if use_trailing and l[bar] < best_price:
                    best_price = l[bar]
                    sl_price = min(sl_price, best_price + atr_val * sl_mult)
        
        if exit_price is None:
            # Max hold reached, exit at close
            exit_bar = min(entry_bar + hold_limit, n - 1)
            exit_price = c[exit_bar]
            exit_reason = "HOLD"
        
        # Calculate P&L
        if direction == "long":
            pnl_pct = (exit_price - entry_price) / entry_price - COMMISSION - SLIPPAGE
        else:
            pnl_pct = (entry_price - exit_price) / entry_price - COMMISSION - SLIPPAGE
        
        risk_amt = INITIAL_CAPITAL * RISK_PER_TRADE
        pnl_dollar = risk_amt * (pnl_pct / (sl_dist / entry_price))
        
        trades.append({
            "direction": direction,
            "entry": entry_price,
            "exit": exit_price,
            "pnl_pct": pnl_pct * 100,
            "pnl_dollar": pnl_dollar,
            "reason": exit_reason,
            "win": pnl_pct > 0,
        })
    
    return trades


def analyze_trades(trades, name=""):
    """Analyze trade results"""
    if len(trades) < 3:
        return None
    
    n = len(trades)
    wins = sum(1 for t in trades if t["win"])
    wr = wins / n * 100
    
    total_pnl = sum(t["pnl_dollar"] for t in trades)
    avg_win = np.mean([t["pnl_pct"] for t in trades if t["win"]]) if wins > 0 else 0
    avg_loss = np.mean([abs(t["pnl_pct"]) for t in trades if not t["win"]]) if wins < n else 0
    
    gross_profit = sum(t["pnl_dollar"] for t in trades if t["win"])
    gross_loss = abs(sum(t["pnl_dollar"] for t in trades if not t["win"]))
    pf = gross_profit / gross_loss if gross_loss > 0 else 999
    
    # Max consecutive losses
    mcl = cl = 0
    for t in trades:
        if not t["win"]:
            cl += 1
            mcl = max(mcl, cl)
        else:
            cl = 0
    
    # Max drawdown
    equity = [0]
    for t in trades:
        equity.append(equity[-1] + t["pnl_dollar"])
    peak = equity[0]
    max_dd = 0
    for e in equity:
        peak = max(peak, e)
        dd = (peak - e)
        max_dd = max(max_dd, dd)
    
    # Expectancy
    expectancy = (wr/100 * avg_win) - ((100-wr)/100 * avg_loss)
    
    # R:R ratio
    rr = avg_win / avg_loss if avg_loss > 0 else 999
    
    return {
        "name": name,
        "trades": n,
        "wr": round(wr, 1),
        "pf": round(pf, 2),
        "total_pnl": round(total_pnl),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "rr": round(rr, 2),
        "expectancy": round(expectancy, 3),
        "mcl": mcl,
        "max_dd": round(max_dd),
    }


# ═══════════════════════════════════════════════════════════════
#  STRATEGY 1: RSI(2) Pullback (ConnorsRSI style)
# ═══════════════════════════════════════════════════════════════

def strategy_rsi2_pullback(df, rsi_entry=10, rsi_exit=60, trend_period=200):
    """Buy when RSI(2) < threshold within uptrend, sell when overbought in downtrend"""
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    
    r2 = rsi_period(c, 2)
    trend = sma(c, trend_period)
    a = atr(h, l, c, 14)
    
    signals = []
    for i in range(trend_period + 5, len(df) - 2):
        if pd.isna(r2.iloc[i]) or pd.isna(trend.iloc[i]) or pd.isna(a.iloc[i]):
            continue
        if a.iloc[i] <= 0:
            continue
        
        # Long: price above 200 SMA + RSI(2) < entry threshold
        if c.iloc[i] > trend.iloc[i] and r2.iloc[i] < rsi_entry:
            signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        # Short: price below 200 SMA + RSI(2) > (100 - entry threshold)
        elif c.iloc[i] < trend.iloc[i] and r2.iloc[i] > (100 - rsi_entry):
            signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  STRATEGY 2: 50-SMA Trend Filter
# ═══════════════════════════════════════════════════════════════

def strategy_sma_trend(df, fast=10, slow=50):
    """Long when fast SMA crosses above slow, short when below"""
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    
    f = sma(c, fast)
    s = sma(c, slow)
    a = atr(h, l, c, 14)
    
    signals = []
    for i in range(slow + 5, len(df) - 2):
        if pd.isna(f.iloc[i]) or pd.isna(s.iloc[i]) or pd.isna(a.iloc[i]):
            continue
        if a.iloc[i] <= 0:
            continue
        
        # Crossover
        if f.iloc[i] > s.iloc[i] and f.iloc[i-1] <= s.iloc[i-1]:
            signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        elif f.iloc[i] < s.iloc[i] and f.iloc[i-1] >= s.iloc[i-1]:
            signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  STRATEGY 3: BB-KC Squeeze Breakout
# ═══════════════════════════════════════════════════════════════

def strategy_bb_kc_squeeze(df, bb_n=20, bb_k=2, kc_n=20, kc_k=1.5, squeeze_bars=3):
    """Bollinger-Keltner squeeze breakout"""
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    
    bb_mid, bb_up, bb_lo = bollinger(c, bb_n, bb_k)
    kc_mid, kc_up, kc_lo = keltner(c, h, l, kc_n, kc_k)
    a = atr(h, l, c, 14)
    
    # Momentum (linear regression of close - bb_mid)
    mom = c - bb_mid
    
    # Squeeze detection
    squeeze = (bb_up < kc_up) & (bb_lo > kc_lo)
    
    signals = []
    for i in range(max(bb_n, kc_n) + squeeze_bars + 5, len(df) - 2):
        if pd.isna(a.iloc[i]) or a.iloc[i] <= 0:
            continue
        
        # Check if squeeze was on for N bars and just released
        was_squeezing = all(squeeze.iloc[i-j-1] for j in range(squeeze_bars))
        just_released = not squeeze.iloc[i] and was_squeezing
        
        if just_released:
            # Direction based on momentum
            if mom.iloc[i] > 0 and mom.iloc[i] > mom.iloc[i-1]:
                signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
            elif mom.iloc[i] < 0 and mom.iloc[i] < mom.iloc[i-1]:
                signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  STRATEGY 4: OI Proxy — Volume + Price Divergence
# ═══════════════════════════════════════════════════════════════

def strategy_oi_divergence(df, lookback=10):
    """
    Since we can't get real OI from yfinance, proxy OI behavior with volume.
    Rising volume + rising price = new longs (continuation)
    Rising volume + falling price = new shorts (continuation)
    Falling volume + rising price = profit taking (reversal)
    Falling volume + falling price = short covering (reversal)
    """
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["volume"].astype(float).replace(0, np.nan)
    
    a = atr(h, l, c, 14)
    v_sma = sma(v, lookback)
    c_change = c.diff(lookback)
    v_change = v.rolling(lookback).mean() - v.rolling(lookback * 2).mean()
    
    signals = []
    for i in range(lookback * 3 + 5, len(df) - 2):
        if pd.isna(a.iloc[i]) or a.iloc[i] <= 0:
            continue
        if pd.isna(c_change.iloc[i]) or pd.isna(v_change.iloc[i]):
            continue
        
        price_up = c_change.iloc[i] > 0
        vol_up = v_change.iloc[i] > 0
        
        if price_up and vol_up:
            # New longs entering → continuation LONG
            signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        elif not price_up and vol_up:
            # New shorts entering → continuation SHORT
            signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
        elif price_up and not vol_up:
            # Profit taking → mean reversion SHORT
            signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
        elif not price_up and not vol_up:
            # Short covering → mean reversion LONG
            signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  STRATEGY 5: RSI + BB Mean Reversion
# ═══════════════════════════════════════════════════════════════

def strategy_rsi_bb_reversion(df, rsi_lo=25, rsi_hi=75, rsi_n=14):
    """Mean reversion: RSI extreme + BB touch"""
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    
    r = rsi(c, rsi_n)
    bb_mid, bb_up, bb_lo = bollinger(c, 20, 2)
    a = atr(h, l, c, 14)
    
    signals = []
    for i in range(30, len(df) - 2):
        if pd.isna(r.iloc[i]) or pd.isna(bb_lo.iloc[i]) or pd.isna(a.iloc[i]):
            continue
        if a.iloc[i] <= 0:
            continue
        
        if r.iloc[i] < rsi_lo and c.iloc[i] <= bb_lo.iloc[i]:
            signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        elif r.iloc[i] > rsi_hi and c.iloc[i] >= bb_up.iloc[i]:
            signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  STRATEGY 6: MACD + EMA Trend
# ═══════════════════════════════════════════════════════════════

def strategy_macd_trend(df):
    """MACD histogram flip + EMA trend"""
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    
    _, _, hist = macd(c)
    trend = ema(c, 50)
    a = atr(h, l, c, 14)
    
    signals = []
    for i in range(55, len(df) - 2):
        if pd.isna(hist.iloc[i]) or pd.isna(trend.iloc[i]) or pd.isna(a.iloc[i]):
            continue
        if a.iloc[i] <= 0:
            continue
        
        # MACD histogram crosses zero + aligned with trend
        if hist.iloc[i] > 0 and hist.iloc[i-1] <= 0 and c.iloc[i] > trend.iloc[i]:
            signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        elif hist.iloc[i] < 0 and hist.iloc[i-1] >= 0 and c.iloc[i] < trend.iloc[i]:
            signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  STRATEGY 7: Volatility Breakout (ATR channel)
# ═══════════════════════════════════════════════════════════════

def strategy_volatility_breakout(df, atr_mult=2.0, lookback=20):
    """Breakout above/below ATR channel from recent consolidation"""
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    
    a = atr(h, l, c, 14)
    mid = sma(c, lookback)
    
    # Volatility compression: current ATR < 70% of 50-period ATR
    a_long = atr(h, l, c, 50)
    vol_compressed = a < (a_long * 0.7)
    
    signals = []
    for i in range(55, len(df) - 2):
        if pd.isna(a.iloc[i]) or pd.isna(mid.iloc[i]) or a.iloc[i] <= 0:
            continue
        
        upper = mid.iloc[i] + atr_mult * a.iloc[i]
        lower = mid.iloc[i] - atr_mult * a.iloc[i]
        
        # Was compressed recently, now breaking out
        was_compressed = any(vol_compressed.iloc[max(0,i-5):i])
        
        if was_compressed:
            if c.iloc[i] > upper:
                signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
            elif c.iloc[i] < lower:
                signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  STRATEGY 8: Momentum Score (Multi-timeframe)
# ═══════════════════════════════════════════════════════════════

def strategy_momentum_score(df, periods=[5, 10, 20, 50]):
    """Score momentum across multiple lookbacks"""
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    
    a = atr(h, l, c, 14)
    
    signals = []
    for i in range(max(periods) + 5, len(df) - 2):
        if pd.isna(a.iloc[i]) or a.iloc[i] <= 0:
            continue
        
        score = 0
        for p in periods:
            if c.iloc[i] > c.iloc[i-p]:
                score += 1
            else:
                score -= 1
        
        # Strong momentum alignment
        if score >= 3:
            signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        elif score <= -3:
            signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  STRATEGY 9: VWAP Deviation
# ═══════════════════════════════════════════════════════════════

def strategy_vwap_deviation(df, dev_mult=2.0):
    """Trade mean reversion from VWAP bands"""
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["volume"].astype(float).replace(0, 1)
    
    a = atr(h, l, c, 14)
    vw = vwap(h, l, c, v, 50)
    
    # VWAP deviation bands
    dev = ((c - vw)**2).rolling(50).mean().apply(np.sqrt)
    
    signals = []
    for i in range(60, len(df) - 2):
        if pd.isna(vw.iloc[i]) or pd.isna(dev.iloc[i]) or pd.isna(a.iloc[i]):
            continue
        if a.iloc[i] <= 0 or dev.iloc[i] <= 0:
            continue
        
        lower = vw.iloc[i] - dev_mult * dev.iloc[i]
        upper = vw.iloc[i] + dev_mult * dev.iloc[i]
        
        if c.iloc[i] < lower:
            signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        elif c.iloc[i] > upper:
            signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  STRATEGY 10: Liquidation Cascade Proxy
# ═══════════════════════════════════════════════════════════════

def strategy_liquidation_cascade(df, vol_spike_mult=2.0):
    """
    Proxy for liquidation cascade: detect sharp volume spike + price spike,
    then fade the move (post-cascade mean reversion).
    """
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["volume"].astype(float).replace(0, 1)
    
    a = atr(h, l, c, 14)
    v_avg = sma(v, 20)
    r = rsi(c, 5)
    
    signals = []
    for i in range(25, len(df) - 2):
        if pd.isna(v_avg.iloc[i]) or pd.isna(a.iloc[i]) or pd.isna(r.iloc[i]):
            continue
        if a.iloc[i] <= 0 or v_avg.iloc[i] <= 0:
            continue
        
        vol_spike = v.iloc[i] > vol_spike_mult * v_avg.iloc[i]
        big_candle = abs(c.iloc[i] - c.iloc[i-1]) > 2 * a.iloc[i]
        
        if vol_spike and big_candle:
            # After a cascade, fade the move
            if c.iloc[i] < c.iloc[i-1] and r.iloc[i] < 20:
                # Crash → buy the dip
                signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
            elif c.iloc[i] > c.iloc[i-1] and r.iloc[i] > 80:
                # Pump → fade it
                signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  COMBINED STRATEGIES (Custom Blends)
# ═══════════════════════════════════════════════════════════════

def strategy_combo_squeeze_rsi(df):
    """BB Squeeze + RSI confirmation"""
    squeeze_sigs = strategy_bb_kc_squeeze(df)
    
    c = df["close"].astype(float)
    r = rsi(c, 14)
    
    filtered = []
    for sig in squeeze_sigs:
        i = sig["idx"]
        if pd.isna(r.iloc[i]):
            continue
        # Only take long if RSI < 65 (not overbought), short if RSI > 35
        if sig["direction"] == "long" and r.iloc[i] < 65:
            filtered.append(sig)
        elif sig["direction"] == "short" and r.iloc[i] > 35:
            filtered.append(sig)
    
    return filtered


def strategy_combo_momentum_reversion(df):
    """
    CUSTOM: Trend filter + mean reversion entry.
    Use 50 SMA for trend, RSI(2) for entry timing.
    Only take pullbacks in the direction of the trend.
    Add ATR compression filter.
    """
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    
    trend50 = sma(c, 50)
    trend200 = sma(c, 200)
    r2 = rsi_period(c, 2)
    r14 = rsi(c, 14)
    a = atr(h, l, c, 14)
    a50 = atr(h, l, c, 50)
    
    bb_mid, bb_up, bb_lo = bollinger(c, 20, 2)
    
    signals = []
    for i in range(205, len(df) - 2):
        if any(pd.isna(x) for x in [trend50.iloc[i], trend200.iloc[i], r2.iloc[i], 
                                      r14.iloc[i], a.iloc[i], a50.iloc[i]]):
            continue
        if a.iloc[i] <= 0:
            continue
        
        # Trend alignment
        bullish = c.iloc[i] > trend50.iloc[i] and trend50.iloc[i] > trend200.iloc[i]
        bearish = c.iloc[i] < trend50.iloc[i] and trend50.iloc[i] < trend200.iloc[i]
        
        # Volatility not extreme
        vol_ok = a.iloc[i] < a50.iloc[i] * 1.8
        
        if bullish and vol_ok:
            # Deep pullback in uptrend
            if r2.iloc[i] < 10 and c.iloc[i] <= bb_lo.iloc[i]:
                signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
            elif r2.iloc[i] < 20 and r14.iloc[i] < 40:
                signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        
        elif bearish and vol_ok:
            # Bounce in downtrend
            if r2.iloc[i] > 90 and c.iloc[i] >= bb_up.iloc[i]:
                signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
            elif r2.iloc[i] > 80 and r14.iloc[i] > 60:
                signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


def strategy_combo_kiro_best(df):
    """
    KIRO's BEST: Multi-factor confluence strategy.
    Combines the best elements from all research:
    1. Trend: 50/200 SMA alignment
    2. Entry: RSI(2) extreme OR BB-KC squeeze release
    3. Confirmation: Volume above average
    4. Filter: Not too volatile (ATR check)
    5. Asymmetric R:R via ATR-based TP/SL
    """
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["volume"].astype(float).replace(0, 1)
    
    trend50 = sma(c, 50)
    trend200 = sma(c, 200)
    r2 = rsi_period(c, 2)
    r14 = rsi(c, 14)
    a = atr(h, l, c, 14)
    a50 = atr(h, l, c, 50)
    v_avg = sma(v, 20)
    
    bb_mid, bb_up, bb_lo = bollinger(c, 20, 2)
    kc_mid, kc_up, kc_lo = keltner(c, h, l, 20, 1.5)
    squeeze = (bb_up < kc_up) & (bb_lo > kc_lo)
    
    _, _, m_hist = macd(c)
    
    signals = []
    for i in range(205, len(df) - 2):
        if any(pd.isna(x) for x in [trend50.iloc[i], trend200.iloc[i], r2.iloc[i],
                                      r14.iloc[i], a.iloc[i], bb_lo.iloc[i],
                                      m_hist.iloc[i], v_avg.iloc[i]]):
            continue
        if a.iloc[i] <= 0:
            continue
        
        # ─── TREND ───
        bullish_trend = c.iloc[i] > trend50.iloc[i]
        bearish_trend = c.iloc[i] < trend50.iloc[i]
        
        # ─── VOLATILITY FILTER ───
        vol_ok = a.iloc[i] < a50.iloc[i] * 2.0
        vol_compressed = a.iloc[i] < a50.iloc[i] * 0.75
        
        # ─── VOLUME CONFIRMATION ───
        vol_active = v.iloc[i] > v_avg.iloc[i] * 0.8
        
        # ─── SQUEEZE CHECK ───
        was_squeezing = all(squeeze.iloc[max(0,i-j-1)] for j in range(3)) if i >= 3 else False
        just_released = not squeeze.iloc[i] and was_squeezing
        
        if not vol_ok:
            continue
        
        score_long = 0
        score_short = 0
        
        # Factor 1: Trend direction
        if bullish_trend:
            score_long += 2
        if bearish_trend:
            score_short += 2
        
        # Factor 2: RSI(2) extreme
        if r2.iloc[i] < 10:
            score_long += 2
        elif r2.iloc[i] < 25:
            score_long += 1
        if r2.iloc[i] > 90:
            score_short += 2
        elif r2.iloc[i] > 75:
            score_short += 1
        
        # Factor 3: BB touch
        if c.iloc[i] <= bb_lo.iloc[i]:
            score_long += 1
        if c.iloc[i] >= bb_up.iloc[i]:
            score_short += 1
        
        # Factor 4: MACD alignment
        if m_hist.iloc[i] > 0 and m_hist.iloc[i] > m_hist.iloc[i-1]:
            score_long += 1
        if m_hist.iloc[i] < 0 and m_hist.iloc[i] < m_hist.iloc[i-1]:
            score_short += 1
        
        # Factor 5: Squeeze release
        if just_released:
            if c.iloc[i] > bb_mid.iloc[i]:
                score_long += 2
            else:
                score_short += 2
        
        # Factor 6: Volume
        if vol_active:
            score_long += 1
            score_short += 1
        
        # ─── SIGNAL GENERATION ───
        # Need at least 4 points to trade
        if score_long >= 4 and score_long > score_short:
            signals.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        elif score_short >= 4 and score_short > score_long:
            signals.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return signals


# ═══════════════════════════════════════════════════════════════
#  MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════

def print_results_table(results, title=""):
    """Print formatted results"""
    if not results:
        return
    
    # Sort by total PnL
    results = sorted(results, key=lambda x: x["total_pnl"] if x else -999999, reverse=True)
    
    print(f"\n  {'Strategy':<40} {'Trades':>7} {'WR%':>6} {'PF':>6} {'R:R':>5} {'Expect':>7} "
          f"{'Total P&L':>12} {'MaxDD':>8} {'MCL':>4}")
    print(f"  {'='*40} {'='*7} {'='*6} {'='*6} {'='*5} {'='*7} {'='*12} {'='*8} {'='*4}")
    
    for r in results:
        if r is None:
            continue
        mark = " 🏆" if r["pf"] >= 1.5 and r["trades"] >= 20 else (
               " ✅" if r["pf"] >= 1.2 and r["trades"] >= 10 else (
               " ⚠️" if r["trades"] < 10 else ""))
        print(f"  {r['name']:<40} {r['trades']:>7} {r['wr']:>5.1f}% {r['pf']:>5.2f} "
              f"{r['rr']:>5.2f} {r['expectancy']:>+6.3f} ${r['total_pnl']:>+10,} "
              f"${r['max_dd']:>7,} {r['mcl']:>4}{mark}")


if __name__ == "__main__":
    print("=" * 120)
    print("  CRYPTO F&O STRATEGY BACKTEST — All Strategies + Combinations")
    print(f"  Capital: ${INITIAL_CAPITAL:,} | Risk/trade: {RISK_PER_TRADE*100}% | Commission: {COMMISSION*100}%")
    print("=" * 120)
    
    # ─── R/R CONFIGURATIONS TO TEST ───
    rr_configs = [
        {"name": "1.5:1", "sl": 1.5, "tp": 2.25, "trail": False},
        {"name": "2:1",   "sl": 1.5, "tp": 3.0,  "trail": False},
        {"name": "3:1",   "sl": 1.5, "tp": 4.5,  "trail": False},
        {"name": "2:1T",  "sl": 1.5, "tp": 3.0,  "trail": True},   # With trailing
        {"name": "3:1T",  "sl": 1.5, "tp": 4.5,  "trail": True},   # With trailing
    ]
    
    all_grand_results = []
    
    for sym, name in ASSETS.items():
        print(f"\n{'='*120}")
        print(f"  {name} ({sym})")
        print(f"{'='*120}")
        
        t0 = time.time()
        
        # Fetch hourly data
        df_1h = fetch_data(sym, period="2y", interval="1h")
        print(f"  Hourly: {len(df_1h)} candles ({df_1h.index[0].date()} → {df_1h.index[-1].date()})")
        
        # Define all strategies
        strategies = [
            ("1. RSI(2) Pullback",          lambda df=df_1h: strategy_rsi2_pullback(df)),
            ("2. SMA Cross (10/50)",        lambda df=df_1h: strategy_sma_trend(df)),
            ("3. BB-KC Squeeze",            lambda df=df_1h: strategy_bb_kc_squeeze(df)),
            ("4. OI Proxy (Vol+Price)",     lambda df=df_1h: strategy_oi_divergence(df)),
            ("5. RSI+BB Reversion",         lambda df=df_1h: strategy_rsi_bb_reversion(df)),
            ("6. MACD + EMA Trend",         lambda df=df_1h: strategy_macd_trend(df)),
            ("7. Volatility Breakout",      lambda df=df_1h: strategy_volatility_breakout(df)),
            ("8. Momentum Score",           lambda df=df_1h: strategy_momentum_score(df)),
            ("9. VWAP Deviation",           lambda df=df_1h: strategy_vwap_deviation(df)),
            ("10. Liquidation Cascade",     lambda df=df_1h: strategy_liquidation_cascade(df)),
            ("11. Squeeze + RSI",           lambda df=df_1h: strategy_combo_squeeze_rsi(df)),
            ("12. Momentum + Reversion",    lambda df=df_1h: strategy_combo_momentum_reversion(df)),
            ("13. KIRO BEST (Multi-Factor)",lambda df=df_1h: strategy_combo_kiro_best(df)),
        ]
        
        # Test each strategy with each R:R config
        best_per_asset = []
        
        for rr in rr_configs:
            print(f"\n  ─── R:R = {rr['name']} (SL={rr['sl']}×ATR, TP={rr['tp']}×ATR"
                  f"{' +Trail' if rr['trail'] else ''}) ───")
            
            results = []
            for sname, sfn in strategies:
                try:
                    sigs = sfn()
                    if len(sigs) < 3:
                        results.append(None)
                        continue
                    trades = backtest_fno(df_1h, sigs, sl_mult=rr["sl"], tp_mult=rr["tp"],
                                         use_trailing=rr["trail"])
                    r = analyze_trades(trades, f"{sname} [{rr['name']}]")
                    results.append(r)
                    if r and r["trades"] >= 10:
                        best_per_asset.append(r)
                        all_grand_results.append({**r, "asset": name})
                except Exception as e:
                    results.append(None)
            
            print_results_table([r for r in results if r is not None])
        
        # Print best for this asset
        if best_per_asset:
            best_per_asset.sort(key=lambda x: x["total_pnl"], reverse=True)
            print(f"\n  ★ TOP 5 FOR {name}:")
            for i, r in enumerate(best_per_asset[:5]):
                print(f"    #{i+1} {r['name']:<45} WR={r['wr']}% PF={r['pf']} "
                      f"P&L=${r['total_pnl']:+,} ({r['trades']} trades)")
        
        print(f"\n  ({time.time()-t0:.0f}s)")
    
    # ═══════════════════════════════════════════════════════════════
    #  GRAND RANKING
    # ═══════════════════════════════════════════════════════════════
    
    print(f"\n{'='*120}")
    print(f"  GRAND RANKING — ALL ASSETS, ALL STRATEGIES, ALL R:R CONFIGS")
    print(f"{'='*120}")
    
    if all_grand_results:
        # Sort by PF (risk-adjusted)
        all_grand_results.sort(key=lambda x: (x["pf"] if x["trades"] >= 15 else 0), reverse=True)
        
        print(f"\n  {'#':<4} {'Asset':<5} {'Strategy':<45} {'Trades':>7} {'WR%':>6} {'PF':>6} "
              f"{'P&L':>12} {'R:R':>5} {'Expect':>7}")
        print(f"  {'='*4} {'='*5} {'='*45} {'='*7} {'='*6} {'='*6} {'='*12} {'='*5} {'='*7}")
        
        for i, r in enumerate(all_grand_results[:30]):
            mark = "🏆" if i < 3 else ("✅" if r["pf"] >= 1.3 else "")
            print(f"  {i+1:<4} {r['asset']:<5} {r['name']:<45} {r['trades']:>7} "
                  f"{r['wr']:>5.1f}% {r['pf']:>5.2f} ${r['total_pnl']:>+10,} "
                  f"{r['rr']:>5.2f} {r['expectancy']:>+6.3f} {mark}")
    
    # ═══════════════════════════════════════════════════════════════
    #  STRATEGY TYPE SUMMARY
    # ═══════════════════════════════════════════════════════════════
    
    print(f"\n{'='*120}")
    print(f"  STRATEGY TYPE COMPARISON (averaged across all assets and R:R configs)")
    print(f"{'='*120}")
    
    # Group by strategy base name
    from collections import defaultdict
    strat_groups = defaultdict(list)
    for r in all_grand_results:
        # Extract base strategy name (without R:R suffix)
        base = r["name"].split("[")[0].strip()
        strat_groups[base].append(r)
    
    summary = []
    for base, results in strat_groups.items():
        valid = [r for r in results if r["trades"] >= 5]
        if not valid:
            continue
        avg_wr = np.mean([r["wr"] for r in valid])
        avg_pf = np.mean([r["pf"] for r in valid])
        avg_pnl = np.mean([r["total_pnl"] for r in valid])
        avg_trades = np.mean([r["trades"] for r in valid])
        avg_exp = np.mean([r["expectancy"] for r in valid])
        summary.append({
            "name": base, "avg_wr": avg_wr, "avg_pf": avg_pf,
            "avg_pnl": avg_pnl, "avg_trades": avg_trades, "avg_exp": avg_exp,
            "configs": len(valid),
        })
    
    summary.sort(key=lambda x: x["avg_pf"], reverse=True)
    
    print(f"\n  {'Strategy':<40} {'AvgWR':>6} {'AvgPF':>6} {'AvgP&L':>10} {'AvgTrades':>9} "
          f"{'AvgExpect':>9} {'Configs':>7}")
    print(f"  {'='*40} {'='*6} {'='*6} {'='*10} {'='*9} {'='*9} {'='*7}")
    
    for s in summary:
        mark = " 🏆" if s["avg_pf"] >= 1.3 else (" ✅" if s["avg_pf"] >= 1.1 else "")
        print(f"  {s['name']:<40} {s['avg_wr']:>5.1f}% {s['avg_pf']:>5.2f} "
              f"${s['avg_pnl']:>+9,.0f} {s['avg_trades']:>8.0f} "
              f"{s['avg_exp']:>+8.3f} {s['configs']:>7}{mark}")
    
    print(f"\n{'='*120}")
    print("  DONE")
    print(f"{'='*120}")
