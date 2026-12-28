#!/usr/bin/env python3
"""
Binary Options ML Super Strategy V3
====================================
Combines:
  1. ML Model (GradientBoosting) trained on 60+ features
  2. Multi-timeframe features (M5 + M15 + H1 equivalent)
  3. Session timing features
  4. Volatility regime classification
  5. Confidence threshold — only trade when model is >X% sure
  6. Late-candle momentum (candle already moving in predicted direction)
  7. Walk-forward validation (no lookahead bias)

Inspired by:
  - github.com/carlosrod723/Quotex-Trading-Bot (triple confluence)
  - github.com/fazxes/Trading (5-point candle confirmation)
  - github.com/michaeljf07/forex-predictor (90+ engineered features)
  - github.com/rishindra2005/Binary-bot (RandomForest ~60%)
"""

import warnings
warnings.filterwarnings("ignore")

import time
import numpy as np
import pandas as pd
import yfinance as yf
from collections import defaultdict
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

# ═══════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════

FOREX_PAIRS = {
    "EURUSD=X": "EUR/USD",
    "GBPUSD=X": "GBP/USD",
    "USDJPY=X": "USD/JPY",
    "AUDUSD=X": "AUD/USD",
}

PAYOUT_PCT = 80
STAKE = 100
EXPIRY_CANDLES = 3  # 15 min

# Walk-forward: train on first 60%, validate on next 20%, test on last 20%
TRAIN_PCT = 0.60
VAL_PCT = 0.20
TEST_PCT = 0.20

OUTPUT_DIR = "/Users/ANKUMAR2503/stock-analysis/openalgo_scanner"


# ═══════════════════════════════════════════════════════════════════
# INDICATORS
# ═══════════════════════════════════════════════════════════════════

def rsi(closes, period=14):
    delta = closes.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    ag = gain.ewm(alpha=1/period, min_periods=period).mean()
    al = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs = ag / al
    return 100 - (100 / (1 + rs))


def bollinger(closes, period=20, std=2.0):
    ma = closes.rolling(period).mean()
    sd = closes.rolling(period).std(ddof=0)
    return ma + std * sd, ma, ma - std * sd, (2 * std * sd) / ma


def ema(closes, period):
    return closes.ewm(span=period, adjust=False).mean()


def macd(closes, fast=12, slow=26, sig=9):
    ef = ema(closes, fast)
    es = ema(closes, slow)
    ml = ef - es
    sl = ema(ml, sig)
    return ml, sl, ml - sl


def stoch_rsi(closes, rsi_period=14, stoch_period=14, k_smooth=3):
    r = rsi(closes, rsi_period)
    rmin = r.rolling(stoch_period).min()
    rmax = r.rolling(stoch_period).max()
    sr = (r - rmin) / (rmax - rmin) * 100
    sr = sr.replace([np.inf, -np.inf], np.nan)
    return sr.rolling(k_smooth).mean()


def atr(high, low, close, period=14):
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def williams_r(high, low, close, period=14):
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return -100 * (hh - close) / (hh - ll)


def cci(high, low, close, period=20):
    tp = (high + low + close) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma) / (0.015 * mad)


def adx(high, low, close, period=14):
    """Simplified ADX."""
    up = high - high.shift(1)
    down = low.shift(1) - low
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0), index=high.index)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr_val = tr.ewm(span=period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr_val
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr_val
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return dx.ewm(span=period, adjust=False).mean(), plus_di, minus_di


# ═══════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING (60+ features)
# ═══════════════════════════════════════════════════════════════════

def build_features(df):
    """Build 60+ features from OHLCV data."""
    c = df['close'].astype(float)
    h = df['high'].astype(float)
    l = df['low'].astype(float)
    o = df['open'].astype(float)
    v = df['volume'].astype(float) if 'volume' in df.columns else pd.Series(0, index=df.index)

    feats = pd.DataFrame(index=df.index)

    # ── RSI features ──
    feats['rsi_14'] = rsi(c, 14)
    feats['rsi_7'] = rsi(c, 7)
    feats['rsi_21'] = rsi(c, 21)
    feats['rsi_14_slope'] = feats['rsi_14'].diff(3)
    feats['rsi_divergence'] = c.pct_change(5) - feats['rsi_14'].pct_change(5)

    # ── Bollinger Band features ──
    bb_u, bb_m, bb_l, bb_w = bollinger(c, 20, 2.0)
    feats['bb_position'] = (c - bb_l) / (bb_u - bb_l)  # 0=lower, 1=upper
    feats['bb_width'] = bb_w
    feats['bb_width_change'] = bb_w.pct_change(5)
    feats['bb_squeeze'] = (bb_w.rolling(100).rank(pct=True) < 0.2).astype(float)
    feats['dist_from_bb_upper'] = (c - bb_u) / c
    feats['dist_from_bb_lower'] = (c - bb_l) / c

    # ── EMA features ──
    e3, e8, e21, e50, e200 = ema(c, 3), ema(c, 8), ema(c, 21), ema(c, 50), ema(c, 200)
    feats['ema_3_8_diff'] = (e3 - e8) / c
    feats['ema_8_21_diff'] = (e8 - e21) / c
    feats['ema_21_50_diff'] = (e21 - e50) / c
    feats['price_vs_ema50'] = (c - e50) / c
    feats['price_vs_ema200'] = (c - e200) / c
    feats['ema_3_8_cross'] = ((e3 > e8).astype(int) - (e3.shift(1) > e8.shift(1)).astype(int))
    feats['trend_strength'] = ((c > e50) & (c > e200) & (e50 > e200)).astype(float) - \
                              ((c < e50) & (c < e200) & (e50 < e200)).astype(float)

    # ── MACD features ──
    ml, sl, hist = macd(c)
    feats['macd_hist'] = hist / c
    feats['macd_hist_slope'] = hist.diff(2) / c
    feats['macd_cross'] = ((ml > sl).astype(int) - (ml.shift(1) > sl.shift(1)).astype(int))
    feats['macd_above_zero'] = (ml > 0).astype(float)

    # ── Stochastic RSI ──
    feats['stoch_rsi'] = stoch_rsi(c)
    feats['stoch_rsi_slope'] = feats['stoch_rsi'].diff(3)

    # ── ATR / Volatility ──
    atr_val = atr(h, l, c, 14)
    feats['atr_pct'] = atr_val / c
    feats['atr_change'] = atr_val.pct_change(5)
    feats['volatility_regime'] = atr_val.rolling(50).rank(pct=True)

    # ── Williams %R ──
    feats['williams_r'] = williams_r(h, l, c, 14)

    # ── CCI ──
    feats['cci_20'] = cci(h, l, c, 20)
    feats['cci_slope'] = feats['cci_20'].diff(3)

    # ── ADX ──
    adx_val, plus_di, minus_di = adx(h, l, c, 14)
    feats['adx'] = adx_val
    feats['di_diff'] = (plus_di - minus_di) / 100

    # ── Candlestick pattern features ──
    body = (c - o).abs()
    total_range = h - l
    upper_wick = h - pd.concat([c, o], axis=1).max(axis=1)
    lower_wick = pd.concat([c, o], axis=1).min(axis=1) - l

    feats['body_pct'] = body / total_range.replace(0, np.nan)
    feats['upper_wick_pct'] = upper_wick / total_range.replace(0, np.nan)
    feats['lower_wick_pct'] = lower_wick / total_range.replace(0, np.nan)
    feats['is_bullish'] = (c > o).astype(float)
    feats['body_vs_atr'] = body / atr_val

    # Engulfing detection
    prev_body = (c.shift(1) - o.shift(1))
    curr_body = (c - o)
    feats['engulfing_bull'] = ((prev_body < 0) & (curr_body > 0) & (o <= c.shift(1)) & (c >= o.shift(1))).astype(float)
    feats['engulfing_bear'] = ((prev_body > 0) & (curr_body < 0) & (o >= c.shift(1)) & (c <= o.shift(1))).astype(float)

    # Pin bar detection
    feats['hammer'] = ((lower_wick > body * 2) & (lower_wick > upper_wick * 2) & (total_range > atr_val * 0.3)).astype(float)
    feats['shooting_star'] = ((upper_wick > body * 2) & (upper_wick > lower_wick * 2) & (total_range > atr_val * 0.3)).astype(float)

    # ── Momentum features ──
    for period in [3, 5, 10, 20]:
        feats[f'return_{period}'] = c.pct_change(period)
    feats['momentum_5'] = c / c.shift(5) - 1
    feats['momentum_10'] = c / c.shift(10) - 1

    # Consecutive candle direction
    is_up = (c > o).astype(int)
    feats['consec_up'] = is_up.rolling(5).sum()
    feats['consec_down'] = (1 - is_up).rolling(5).sum()

    # ── Multi-timeframe (simulated M15 and H1) ──
    # M15: rolling 3-candle aggregates
    feats['close_m15'] = c.rolling(3).mean()
    feats['rsi_m15'] = rsi(c.rolling(3).mean(), 14)

    # H1: rolling 12-candle aggregates
    feats['close_h1'] = c.rolling(12).mean()
    feats['rsi_h1'] = rsi(c.rolling(12).mean(), 14)
    feats['trend_h1'] = (c.rolling(12).mean() > ema(c.rolling(12).mean(), 50)).astype(float)

    # ── Time features ──
    feats['hour'] = df.index.hour
    feats['minute'] = df.index.minute
    feats['day_of_week'] = df.index.dayofweek
    feats['is_london'] = ((df.index.hour >= 7) & (df.index.hour < 16)).astype(float)
    feats['is_ny'] = ((df.index.hour >= 12) & (df.index.hour < 21)).astype(float)
    feats['is_overlap'] = ((df.index.hour >= 12) & (df.index.hour < 16)).astype(float)
    feats['is_asian'] = ((df.index.hour >= 0) & (df.index.hour < 8)).astype(float)

    # ── Support/Resistance features ──
    feats['dist_from_high_20'] = (c - h.rolling(20).max()) / c
    feats['dist_from_low_20'] = (c - l.rolling(20).min()) / c
    feats['dist_from_high_50'] = (c - h.rolling(50).max()) / c
    feats['dist_from_low_50'] = (c - l.rolling(50).min()) / c

    # ── Late-candle momentum (the fazxes insight) ──
    # How much has price moved within the current candle relative to ATR
    feats['intracandle_move'] = (c - o) / atr_val
    feats['candle_progress'] = (c - l) / total_range.replace(0, np.nan)

    return feats


def build_target(df, expiry=3):
    """Target: will price be higher (1) or lower (0) after N candles?"""
    future_close = df['close'].shift(-expiry)
    return (future_close > df['close']).astype(int)


# ═══════════════════════════════════════════════════════════════════
# ML PIPELINE
# ═══════════════════════════════════════════════════════════════════

def train_and_evaluate(features, target, train_end, val_end):
    """Walk-forward: train → validate → test."""

    # Split
    X_train = features.iloc[:train_end]
    y_train = target.iloc[:train_end]
    X_val = features.iloc[train_end:val_end]
    y_val = target.iloc[train_end:val_end]
    X_test = features.iloc[val_end:]
    y_test = target.iloc[val_end:]

    # Remove NaN rows
    valid_train = X_train.notna().all(axis=1) & y_train.notna()
    X_train = X_train[valid_train]
    y_train = y_train[valid_train]

    valid_val = X_val.notna().all(axis=1) & y_val.notna()
    X_val = X_val[valid_val]
    y_val = y_val[valid_val]

    valid_test = X_test.notna().all(axis=1) & y_test.notna()
    X_test = X_test[valid_test]
    y_test = y_test[valid_test]

    if len(X_train) < 100 or len(X_test) < 50:
        return None, None, None, None, None

    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # Train GradientBoosting
    gb = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        min_samples_leaf=20,
        subsample=0.8,
        random_state=42,
    )
    gb.fit(X_train_s, y_train)

    # Also train RandomForest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train_s, y_train)

    # Validate - pick best model
    gb_val_acc = accuracy_score(y_val, gb.predict(X_val_s))
    rf_val_acc = accuracy_score(y_val, rf.predict(X_val_s))

    model = gb if gb_val_acc >= rf_val_acc else rf
    model_name = "GradientBoosting" if gb_val_acc >= rf_val_acc else "RandomForest"

    # Test set predictions with probabilities
    probs = model.predict_proba(X_test_s)[:, 1]  # Probability of class 1 (UP)
    preds = model.predict(X_test_s)

    test_acc = accuracy_score(y_test, preds)

    return model, model_name, probs, y_test, X_test.index


def backtest_with_confidence(probs, y_test, test_idx, df, confidence_thresholds, expiry=3):
    """Backtest at different confidence thresholds."""
    results = {}
    be_wr = 100 / (1 + PAYOUT_PCT / 100)

    for thresh in confidence_thresholds:
        trades = []
        cooldown = 0

        for i in range(len(probs)):
            if cooldown > 0:
                cooldown -= 1
                continue

            prob_up = probs[i]
            prob_down = 1 - prob_up

            # Determine direction and confidence
            if prob_up >= thresh:
                direction = "CALL"
                conf = prob_up
            elif prob_down >= thresh:
                direction = "PUT"
                conf = prob_down
            else:
                continue  # Not confident enough

            # Check actual outcome
            actual = y_test.iloc[i]
            win = (direction == "CALL" and actual == 1) or (direction == "PUT" and actual == 0)
            pnl = STAKE * PAYOUT_PCT / 100 if win else -STAKE

            trades.append({
                'dt': test_idx[i],
                'dir': direction,
                'conf': round(conf * 100, 1),
                'win': win,
                'pnl': pnl,
            })
            cooldown = 3

        if not trades:
            results[thresh] = {"thresh": thresh, "trades": 0, "wr": 0, "edge": -be_wr, "pnl": 0, "pf": 0, "mcl": 0}
            continue

        wins = sum(1 for t in trades if t['win'])
        wr = wins / len(trades) * 100
        edge = wr - be_wr
        pnl = sum(t['pnl'] for t in trades)
        gp = sum(t['pnl'] for t in trades if t['pnl'] > 0)
        gl = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
        pf = gp / gl if gl > 0 else 999
        mcl = 0
        cl = 0
        for t in trades:
            if not t['win']:
                cl += 1; mcl = max(mcl, cl)
            else:
                cl = 0

        results[thresh] = {
            "thresh": thresh, "trades": len(trades), "wins": wins,
            "wr": round(wr, 1), "edge": round(edge, 1),
            "pnl": round(pnl, 2), "pf": round(pf, 2), "mcl": mcl,
            "all_trades": trades,
        }

    return results


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print("=" * 110)
    print("  BINARY OPTIONS ML SUPER STRATEGY V3")
    print("  GradientBoosting + RandomForest | 60+ features | Walk-forward validation")
    print(f"  Payout: {PAYOUT_PCT}% | Breakeven: {100/(1+PAYOUT_PCT/100):.1f}% | Expiry: {EXPIRY_CANDLES*5} min")
    print("=" * 110)

    # Download data
    print("\n  Downloading data...")
    all_data = {}
    for symbol, name in FOREX_PAIRS.items():
        df = yf.download(symbol, period="60d", interval="5m", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)
        df = df.dropna()
        if df.index.tz is not None:
            df.index = df.index.tz_convert('UTC')
        else:
            df.index = df.index.tz_localize('UTC')
        all_data[name] = df
        print(f"    {name}: {len(df)} candles")

    # Test different expiry lengths
    for expiry in [2, 3, 4, 5]:
        print(f"\n{'═'*110}")
        print(f"  EXPIRY: {expiry*5} minutes ({expiry} candles)")
        print(f"{'═'*110}")

        confidence_levels = [0.50, 0.52, 0.55, 0.58, 0.60, 0.63, 0.65, 0.70, 0.75, 0.80]

        # Aggregate across all pairs
        agg_results = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": 0, "mcl": 0, "all_trades": []})

        for pair_name, df in all_data.items():
            print(f"\n  ── {pair_name} ──")

            # Build features and target
            features = build_features(df)
            target = build_target(df, expiry)

            # Walk-forward split
            n = len(features)
            train_end = int(n * TRAIN_PCT)
            val_end = int(n * (TRAIN_PCT + VAL_PCT))

            print(f"    Train: {train_end} | Validate: {val_end - train_end} | Test: {n - val_end}")

            # Train and evaluate
            model, model_name, probs, y_test, test_idx = train_and_evaluate(
                features, target, train_end, val_end
            )

            if model is None:
                print(f"    ⚠ Insufficient data, skipping")
                continue

            raw_acc = accuracy_score(y_test, (probs > 0.5).astype(int))
            print(f"    Model: {model_name} | Raw test accuracy: {raw_acc*100:.1f}%")

            # Feature importance (top 10)
            if hasattr(model, 'feature_importances_'):
                fi = pd.Series(model.feature_importances_, index=features.columns)
                top10 = fi.nlargest(10)
                print(f"    Top features: {', '.join(f'{n}({v:.3f})' for n, v in top10.items())}")

            # Backtest at different confidence thresholds
            results = backtest_with_confidence(probs, y_test, test_idx, df, confidence_levels, expiry)

            for thresh, r in results.items():
                agg_results[thresh]["trades"] += r["trades"]
                agg_results[thresh]["wins"] += r.get("wins", 0)
                agg_results[thresh]["pnl"] += r["pnl"]
                agg_results[thresh]["mcl"] = max(agg_results[thresh]["mcl"], r["mcl"])
                agg_results[thresh]["all_trades"].extend(r.get("all_trades", []))

        # Print aggregated results
        be_wr = 100 / (1 + PAYOUT_PCT / 100)
        print(f"\n  {'─'*110}")
        print(f"  AGGREGATED RESULTS (all 4 pairs, expiry={expiry*5}min)")
        print(f"  {'─'*110}")
        print(f"  {'Confidence':>12} {'Trades':>8} {'Wins':>6} {'WR%':>7} {'Edge%':>7} {'P&L':>12} {'PF':>6} {'MaxCL':>6}")
        print(f"  {'─'*12} {'─'*8} {'─'*6} {'─'*7} {'─'*7} {'─'*12} {'─'*6} {'─'*6}")

        best_thresh = None
        best_score = -999

        for thresh in confidence_levels:
            r = agg_results[thresh]
            trades = r["trades"]
            if trades == 0:
                print(f"  {thresh*100:>10.0f}%  {0:>7}    {'-':>5}   {'-':>5}   {'-':>5} {'-':>10}  {'-':>5} {'-':>5}")
                continue
            wins = r["wins"]
            wr = wins / trades * 100
            edge = wr - be_wr
            pnl = r["pnl"]
            gp = sum(t['pnl'] for t in r["all_trades"] if t['pnl'] > 0)
            gl = abs(sum(t['pnl'] for t in r["all_trades"] if t['pnl'] < 0))
            pf = gp / gl if gl > 0 else 999
            mark = " ★" if edge > 0 and trades >= 10 else (" 🏆" if edge > 5 and trades >= 10 else "")

            print(f"  {thresh*100:>10.0f}%  {trades:>7} {wins:>6} {wr:>6.1f}% {edge:>+6.1f}% ${pnl:>+10,.2f} {pf:>5.2f} {r['mcl']:>5}{mark}")

            # Score: balance edge with trade count
            score = edge * min(trades, 200) / 200
            if score > best_score and trades >= 10:
                best_score = score
                best_thresh = (expiry, thresh, trades, wr, edge, pnl, pf, r['mcl'], r['all_trades'])

    # ──── BEST OVERALL ────
    if best_thresh:
        bexp, bth, btr, bwr, bedge, bpnl, bpf, bmcl, btrades = best_thresh
        print(f"\n{'═'*110}")
        print(f"  🏆 BEST ML STRATEGY COMBINATION")
        print(f"{'═'*110}")
        print(f"  Expiry:       {bexp*5} minutes")
        print(f"  Confidence:   ≥{bth*100:.0f}%")
        print(f"  Win Rate:     {bwr:.1f}%")
        print(f"  Edge:         {bedge:+.1f}% (breakeven: {100/(1+PAYOUT_PCT/100):.1f}%)")
        print(f"  Trades:       {btr}")
        print(f"  Net P&L:      ${bpnl:+,.2f}")
        print(f"  Profit Factor:{bpf:.2f}")
        print(f"  Max Consec L: {bmcl}")

        # Sort trades by time
        btrades.sort(key=lambda t: t['dt'])

        # Show trade details
        print(f"\n  TRADE LOG (first 30):")
        print(f"  {'Date':>22} {'Dir':>5} {'Conf%':>6} {'Result':>7} {'P&L':>8}")
        print(f"  {'─'*22} {'─'*5} {'─'*6} {'─'*7} {'─'*8}")
        for t in btrades[:30]:
            icon = "✓" if t['win'] else "✗"
            print(f"  {str(t['dt']):>22} {t['dir']:>5} {t['conf']:>5.1f}% {icon:>6}  ${t['pnl']:>+6.0f}")

        # Money management simulation
        print(f"\n  MONEY MANAGEMENT ($1,000 start)")
        print(f"  {'Risk%':<8} {'Final $':>12} {'Return':>10} {'MaxDD':>8}")
        print(f"  {'─'*8} {'─'*12} {'─'*10} {'─'*8}")
        for risk in [0.5, 1, 2, 3, 5]:
            cap = 1000; peak = 1000; mdd = 0
            for t in btrades:
                sz = cap * risk / 100
                if t['win']: cap += sz * PAYOUT_PCT / 100
                else: cap -= sz
                if cap <= 0: cap = 0; break
                peak = max(peak, cap)
                mdd = max(mdd, (peak - cap) / peak * 100)
            print(f"  {risk}%{'':<6} ${cap:>10,.2f}  {(cap/1000-1)*100:>+8.1f}%  {mdd:>6.1f}%")

        # Save trades
        pd.DataFrame(btrades).to_csv(f"{OUTPUT_DIR}/binary_ml_v3_trades.csv", index=False)
        print(f"\n  Saved: binary_ml_v3_trades.csv")

    elapsed = time.time() - t0
    print(f"\n  Done in {elapsed:.1f}s")
    print("=" * 110)


if __name__ == "__main__":
    main()
