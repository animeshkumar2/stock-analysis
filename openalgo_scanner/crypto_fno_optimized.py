#!/usr/bin/env python3
"""
Crypto F&O OPTIMIZED Backtest — Refined Top Strategies + Asset-Specific Tuning
===============================================================================
Based on Round 1 findings:
- SOL: Momentum+Reversion with trailing stop (PF 1.96)
- BTC: OI Proxy at 3:1 (PF 1.28)
- ETH: BB-KC Squeeze + Momentum+Reversion (PF 1.32)
- Common: 3:1 R/R beats everything else

This round:
1. Optimize each winning strategy with more parameter combos
2. Build asset-specific configs
3. Create the "Ultra" combined strategy
4. Test 1h, 2h, 4h timeframes
"""

import numpy as np, pandas as pd, yfinance as yf
import warnings, time
from itertools import product

warnings.filterwarnings("ignore")

INITIAL_CAPITAL = 100_000
RISK_PER_TRADE = 0.02
COMMISSION = 0.0008
SLIPPAGE = 0.0005

# ─── Indicator Library (same as Round 1) ───
def sma(s, n): return s.rolling(n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(s, n=14):
    d = s.diff()
    g = d.where(d > 0, 0.); l2 = (-d).where(d < 0, 0.)
    ag = g.ewm(alpha=1/n, min_periods=n).mean()
    al = l2.ewm(alpha=1/n, min_periods=n).mean()
    return 100 - (100 / (1 + ag / al))

def atr(h, l, c, n=14):
    tr = pd.concat([h-l, (h-c.shift(1)).abs(), (l-c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def bollinger(c, n=20, k=2):
    m = c.rolling(n).mean(); s = c.rolling(n).std(ddof=0)
    return m, m + k*s, m - k*s

def keltner(c, h, l, n=20, k=1.5, atr_n=14):
    m = ema(c, n); a = atr(h, l, c, atr_n)
    return m, m + k*a, m - k*a

def macd_hist(c):
    f = ema(c, 12); s = ema(c, 26); line = f - s; sig = ema(line, 9)
    return line - sig

# ─── Backtest Engine ───
def backtest(df, signals, sl_mult=1.5, tp_mult=4.5, trailing=True, max_hold=100,
             min_gap=3):
    """Backtest with minimum gap between trades"""
    c = df["close"].values; h = df["high"].values; l = df["low"].values
    n = len(c)
    signals = sorted(signals, key=lambda x: x["idx"])
    trades = []
    last_exit = -min_gap
    
    for sig in signals:
        entry_bar = sig["idx"] + 1
        if entry_bar >= n - 1 or entry_bar < last_exit + min_gap:
            continue
        
        d = sig["direction"]
        ep = c[entry_bar]
        av = sig["atr"]
        if av <= 0 or np.isnan(av): continue
        
        sl_d = av * sl_mult; tp_d = av * tp_mult
        
        if d == "long":
            sl_p = ep - sl_d; tp_p = ep + tp_d
        else:
            sl_p = ep + sl_d; tp_p = ep - tp_d
        
        exit_p = None; best_p = ep
        hold_lim = min(max_hold, n - entry_bar - 1)
        
        for j in range(1, hold_lim):
            bar = entry_bar + j
            if bar >= n: break
            
            if d == "long":
                if l[bar] <= sl_p:
                    exit_p = sl_p; break
                if h[bar] >= tp_p:
                    exit_p = tp_p; break
                if trailing and h[bar] > best_p:
                    best_p = h[bar]
                    sl_p = max(sl_p, best_p - av * sl_mult)
            else:
                if h[bar] >= sl_p:
                    exit_p = sl_p; break
                if l[bar] <= tp_p:
                    exit_p = tp_p; break
                if trailing and l[bar] < best_p:
                    best_p = l[bar]
                    sl_p = min(sl_p, best_p + av * sl_mult)
        
        if exit_p is None:
            exit_bar = min(entry_bar + hold_lim, n - 1)
            exit_p = c[exit_bar]
        
        last_exit = entry_bar + hold_lim  # simplified
        
        if d == "long":
            pnl_pct = (exit_p - ep) / ep - COMMISSION - SLIPPAGE
        else:
            pnl_pct = (ep - exit_p) / ep - COMMISSION - SLIPPAGE
        
        risk_amt = INITIAL_CAPITAL * RISK_PER_TRADE
        pnl_dollar = risk_amt * (pnl_pct / (sl_d / ep))
        
        trades.append({"win": pnl_pct > 0, "pnl_pct": pnl_pct * 100, "pnl_dollar": pnl_dollar})
    
    return trades

def analyze(trades, name=""):
    if len(trades) < 5: return None
    n = len(trades); w = sum(1 for t in trades if t["win"]); wr = w/n*100
    total = sum(t["pnl_dollar"] for t in trades)
    gp = sum(t["pnl_dollar"] for t in trades if t["win"])
    gl = abs(sum(t["pnl_dollar"] for t in trades if not t["win"]))
    pf = gp/gl if gl > 0 else 999
    aw = np.mean([t["pnl_pct"] for t in trades if t["win"]]) if w > 0 else 0
    al = np.mean([abs(t["pnl_pct"]) for t in trades if not t["win"]]) if w < n else 0
    rr = aw/al if al > 0 else 999
    exp = (wr/100*aw) - ((100-wr)/100*al)
    mcl = cl = 0
    for t in trades:
        if not t["win"]: cl += 1; mcl = max(mcl, cl)
        else: cl = 0
    eq = [0]
    for t in trades: eq.append(eq[-1] + t["pnl_dollar"])
    pk = eq[0]; mdd = 0
    for e in eq: pk = max(pk, e); mdd = max(mdd, pk - e)
    return {"name": name, "trades": n, "wr": round(wr,1), "pf": round(pf,2),
            "pnl": round(total), "rr": round(rr,2), "exp": round(exp,3),
            "mcl": mcl, "mdd": round(mdd), "aw": round(aw,2), "al": round(al,2)}


# ═══════════════════════════════════════════════════════════════
#  STRATEGY A: Momentum + Reversion OPTIMIZED
# ═══════════════════════════════════════════════════════════════

def strat_mom_rev(df, trend_fast=50, trend_slow=200, rsi2_lo=10, rsi2_hi=90,
                   rsi14_lo=40, rsi14_hi=60, vol_limit=1.8, bb_touch=True):
    c = df["close"].astype(float); h = df["high"].astype(float); l = df["low"].astype(float)
    t_f = sma(c, trend_fast); t_s = sma(c, trend_slow)
    r2 = rsi(c, 2); r14 = rsi(c, 14)
    a = atr(h, l, c, 14); a_long = atr(h, l, c, 50)
    bb_m, bb_u, bb_l = bollinger(c, 20, 2)
    
    sigs = []
    start = max(trend_slow, 55) + 5
    for i in range(start, len(df) - 2):
        if any(pd.isna(x) for x in [t_f.iloc[i], t_s.iloc[i], r2.iloc[i], r14.iloc[i],
                                      a.iloc[i], a_long.iloc[i], bb_l.iloc[i]]):
            continue
        if a.iloc[i] <= 0: continue
        
        bull = c.iloc[i] > t_f.iloc[i] and t_f.iloc[i] > t_s.iloc[i]
        bear = c.iloc[i] < t_f.iloc[i] and t_f.iloc[i] < t_s.iloc[i]
        vol_ok = a.iloc[i] < a_long.iloc[i] * vol_limit
        
        if bull and vol_ok:
            if r2.iloc[i] < rsi2_lo:
                if bb_touch and c.iloc[i] <= bb_l.iloc[i]:
                    sigs.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
                elif not bb_touch:
                    sigs.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
            elif r2.iloc[i] < rsi2_lo * 2 and r14.iloc[i] < rsi14_lo:
                sigs.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        
        if bear and vol_ok:
            if r2.iloc[i] > rsi2_hi:
                if bb_touch and c.iloc[i] >= bb_u.iloc[i]:
                    sigs.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
                elif not bb_touch:
                    sigs.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
            elif r2.iloc[i] > (100 - rsi2_lo * 2) and r14.iloc[i] > rsi14_hi:
                sigs.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return sigs


# ═══════════════════════════════════════════════════════════════
#  STRATEGY B: OI Proxy OPTIMIZED (for BTC)
# ═══════════════════════════════════════════════════════════════

def strat_oi_proxy(df, lookback=10, vol_filter=True, trend_filter=True):
    c = df["close"].astype(float); h = df["high"].astype(float); l = df["low"].astype(float)
    v = df["volume"].astype(float).replace(0, np.nan)
    a = atr(h, l, c, 14)
    t50 = sma(c, 50)
    v_short = sma(v, lookback)
    v_long = sma(v, lookback * 2)
    c_chg = c.diff(lookback)
    r14 = rsi(c, 14)
    
    sigs = []
    for i in range(lookback * 3 + 55, len(df) - 2):
        if any(pd.isna(x) for x in [a.iloc[i], c_chg.iloc[i], v_short.iloc[i], 
                                      v_long.iloc[i], t50.iloc[i], r14.iloc[i]]):
            continue
        if a.iloc[i] <= 0: continue
        
        price_up = c_chg.iloc[i] > 0
        vol_up = v_short.iloc[i] > v_long.iloc[i]
        
        # Only take continuation signals (not mean reversion — those lost money)
        if price_up and vol_up:
            # New longs → LONG continuation
            if not trend_filter or c.iloc[i] > t50.iloc[i]:
                if not vol_filter or r14.iloc[i] < 70:  # Not overbought
                    sigs.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
        elif not price_up and vol_up:
            # New shorts → SHORT continuation
            if not trend_filter or c.iloc[i] < t50.iloc[i]:
                if not vol_filter or r14.iloc[i] > 30:  # Not oversold
                    sigs.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return sigs


# ═══════════════════════════════════════════════════════════════
#  STRATEGY C: BB-KC Squeeze OPTIMIZED (for ETH/SOL)
# ═══════════════════════════════════════════════════════════════

def strat_squeeze(df, squeeze_bars=3, rsi_filter=True, vol_confirm=True):
    c = df["close"].astype(float); h = df["high"].astype(float); l = df["low"].astype(float)
    v = df["volume"].astype(float).replace(0, 1)
    
    bb_m, bb_u, bb_l = bollinger(c, 20, 2)
    kc_m, kc_u, kc_l = keltner(c, h, l, 20, 1.5)
    a = atr(h, l, c, 14)
    r14 = rsi(c, 14)
    v_avg = sma(v, 20)
    mom = c - bb_m
    squeeze = (bb_u < kc_u) & (bb_l > kc_l)
    
    sigs = []
    start = max(20, 20) + squeeze_bars + 5
    for i in range(start, len(df) - 2):
        if pd.isna(a.iloc[i]) or a.iloc[i] <= 0: continue
        
        was_sq = all(squeeze.iloc[i-j-1] for j in range(squeeze_bars))
        released = not squeeze.iloc[i] and was_sq
        
        if released:
            if pd.isna(mom.iloc[i]) or pd.isna(r14.iloc[i]): continue
            
            # Direction from momentum
            if mom.iloc[i] > 0 and mom.iloc[i] > mom.iloc[i-1]:
                if not rsi_filter or r14.iloc[i] < 70:
                    if not vol_confirm or v.iloc[i] > v_avg.iloc[i] * 0.8:
                        sigs.append({"idx": i, "direction": "long", "atr": a.iloc[i]})
            elif mom.iloc[i] < 0 and mom.iloc[i] < mom.iloc[i-1]:
                if not rsi_filter or r14.iloc[i] > 30:
                    if not vol_confirm or v.iloc[i] > v_avg.iloc[i] * 0.8:
                        sigs.append({"idx": i, "direction": "short", "atr": a.iloc[i]})
    
    return sigs


# ═══════════════════════════════════════════════════════════════
#  STRATEGY D: Liquidation Cascade Proxy OPTIMIZED
# ═══════════════════════════════════════════════════════════════

def strat_liq_cascade(df, vol_spike=2.0, rsi_extreme=20, wait_bars=2):
    """Fade post-cascade move after waiting for stabilization"""
    c = df["close"].astype(float); h = df["high"].astype(float); l = df["low"].astype(float)
    v = df["volume"].astype(float).replace(0, 1)
    a = atr(h, l, c, 14); v_avg = sma(v, 20); r5 = rsi(c, 5)
    
    sigs = []
    for i in range(30, len(df) - 2 - wait_bars):
        if pd.isna(v_avg.iloc[i]) or pd.isna(a.iloc[i]) or pd.isna(r5.iloc[i]): continue
        if a.iloc[i] <= 0 or v_avg.iloc[i] <= 0: continue
        
        vs = v.iloc[i] > vol_spike * v_avg.iloc[i]
        big = abs(c.iloc[i] - c.iloc[i-1]) > 2 * a.iloc[i]
        
        if vs and big:
            # Wait for stabilization, then fade
            entry_idx = i + wait_bars
            if entry_idx >= len(df) - 2: continue
            
            if c.iloc[i] < c.iloc[i-1] and r5.iloc[i] < rsi_extreme:
                sigs.append({"idx": entry_idx, "direction": "long", "atr": a.iloc[entry_idx]})
            elif c.iloc[i] > c.iloc[i-1] and r5.iloc[i] > (100 - rsi_extreme):
                sigs.append({"idx": entry_idx, "direction": "short", "atr": a.iloc[entry_idx]})
    
    return sigs


# ═══════════════════════════════════════════════════════════════
#  STRATEGY E: ULTRA COMBINED (Best of all)
# ═══════════════════════════════════════════════════════════════

def strat_ultra(df, min_score=4):
    """
    Score-based multi-strategy fusion.
    Each sub-strategy votes. Only trade when enough agree.
    """
    c = df["close"].astype(float); h = df["high"].astype(float); l = df["low"].astype(float)
    v = df["volume"].astype(float).replace(0, 1)
    
    t20 = sma(c, 20); t50 = sma(c, 50); t200 = sma(c, 200)
    r2 = rsi(c, 2); r14 = rsi(c, 14)
    a14 = atr(h, l, c, 14); a50 = atr(h, l, c, 50)
    bb_m, bb_u, bb_l = bollinger(c, 20, 2)
    kc_m, kc_u, kc_l = keltner(c, h, l, 20, 1.5)
    mh = macd_hist(c)
    v_avg = sma(v, 20)
    squeeze = (bb_u < kc_u) & (bb_l > kc_l)
    
    # Volume-price divergence
    v_short = sma(v, 10); v_long = sma(v, 20)
    c_chg10 = c.diff(10)
    
    sigs = []
    start = 210
    for i in range(start, len(df) - 2):
        if any(pd.isna(x) for x in [t50.iloc[i], t200.iloc[i], r2.iloc[i], r14.iloc[i],
                                      a14.iloc[i], a50.iloc[i], bb_l.iloc[i], mh.iloc[i],
                                      v_avg.iloc[i], v_short.iloc[i], c_chg10.iloc[i]]):
            continue
        if a14.iloc[i] <= 0: continue
        
        # Volatility gate
        if a14.iloc[i] > a50.iloc[i] * 2.5: continue
        
        long_score = 0; short_score = 0
        
        # ── FACTOR 1: Trend (0-3 pts) ──
        if c.iloc[i] > t50.iloc[i]: long_score += 1
        else: short_score += 1
        if c.iloc[i] > t200.iloc[i]: long_score += 1
        else: short_score += 1
        if t50.iloc[i] > t200.iloc[i]: long_score += 1
        else: short_score += 1
        
        # ── FACTOR 2: RSI(2) extreme (0-2 pts) ──
        if r2.iloc[i] < 5: long_score += 2
        elif r2.iloc[i] < 15: long_score += 1
        if r2.iloc[i] > 95: short_score += 2
        elif r2.iloc[i] > 85: short_score += 1
        
        # ── FACTOR 3: BB touch (0-1 pt) ──
        if c.iloc[i] <= bb_l.iloc[i]: long_score += 1
        if c.iloc[i] >= bb_u.iloc[i]: short_score += 1
        
        # ── FACTOR 4: MACD momentum (0-1 pt) ──
        if mh.iloc[i] > 0 and mh.iloc[i] > mh.iloc[i-1]: long_score += 1
        if mh.iloc[i] < 0 and mh.iloc[i] < mh.iloc[i-1]: short_score += 1
        
        # ── FACTOR 5: Squeeze release (0-2 pts) ──
        was_sq = all(squeeze.iloc[max(0,i-j-1)] for j in range(3)) if i >= 3 else False
        released = not squeeze.iloc[i] and was_sq
        if released:
            mom = c.iloc[i] - bb_m.iloc[i]
            if not pd.isna(mom):
                if mom > 0: long_score += 2
                else: short_score += 2
        
        # ── FACTOR 6: Volume confirmation (0-1 pt) ──
        if v.iloc[i] > v_avg.iloc[i]: 
            long_score += 1; short_score += 1
        
        # ── FACTOR 7: OI proxy continuation (0-1 pt) ──
        if not pd.isna(c_chg10.iloc[i]) and not pd.isna(v_long.iloc[i]):
            p_up = c_chg10.iloc[i] > 0
            vol_up = v_short.iloc[i] > v_long.iloc[i]
            if p_up and vol_up: long_score += 1
            elif not p_up and vol_up: short_score += 1
        
        # ── SIGNAL ──
        if long_score >= min_score and long_score > short_score + 1:
            sigs.append({"idx": i, "direction": "long", "atr": a14.iloc[i]})
        elif short_score >= min_score and short_score > long_score + 1:
            sigs.append({"idx": i, "direction": "short", "atr": a14.iloc[i]})
    
    return sigs


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def print_table(results, title=""):
    results = sorted([r for r in results if r], key=lambda x: x["pf"], reverse=True)
    if not results: return
    print(f"\n  {'Strategy':<50} {'N':>5} {'WR%':>6} {'PF':>5} {'R:R':>5} "
          f"{'Expect':>7} {'P&L':>11} {'MaxDD':>8} {'MCL':>4}")
    print(f"  {'='*50} {'='*5} {'='*6} {'='*5} {'='*5} {'='*7} {'='*11} {'='*8} {'='*4}")
    for r in results:
        mark = " 🏆" if r["pf"] >= 1.5 and r["trades"] >= 15 else(
               " ✅" if r["pf"] >= 1.2 and r["trades"] >= 10 else "")
        print(f"  {r['name']:<50} {r['trades']:>5} {r['wr']:>5.1f}% {r['pf']:>4.2f} "
              f"{r['rr']:>5.2f} {r['exp']:>+6.3f} ${r['pnl']:>+9,} ${r['mdd']:>7,} "
              f"{r['mcl']:>4}{mark}")


if __name__ == "__main__":
    print("=" * 120)
    print("  CRYPTO F&O OPTIMIZED BACKTEST — Round 2")
    print(f"  Capital: ${INITIAL_CAPITAL:,} | Risk: {RISK_PER_TRADE*100}%")
    print("=" * 120)
    
    ASSETS = {"BTC-USD": "BTC", "ETH-USD": "ETH", "SOL-USD": "SOL"}
    
    grand = []
    
    for sym, name in ASSETS.items():
        t0 = time.time()
        
        # Fetch data
        df_1h = yf.download(sym, period="2y", interval="1h", progress=False)
        if isinstance(df_1h.columns, pd.MultiIndex):
            df_1h.columns = df_1h.columns.get_level_values(0)
        df_1h = df_1h.rename(columns=str.lower).dropna()
        if df_1h.index.tz: df_1h.index = df_1h.index.tz_convert("UTC")
        else: df_1h.index = df_1h.index.tz_localize("UTC")
        
        print(f"\n{'='*120}")
        print(f"  {name}: {len(df_1h)} candles (1h, {df_1h.index[0].date()} → {df_1h.index[-1].date()})")
        print(f"{'='*120}")
        
        results = []
        
        # ═══ A: Momentum + Reversion parameter sweep ═══
        print(f"\n  ─── A: Momentum + Reversion Parameter Sweep ───")
        
        param_combos = [
            {"rsi2_lo": 5, "bb_touch": True, "vol_limit": 1.5},
            {"rsi2_lo": 10, "bb_touch": True, "vol_limit": 1.8},
            {"rsi2_lo": 10, "bb_touch": False, "vol_limit": 1.8},
            {"rsi2_lo": 15, "bb_touch": True, "vol_limit": 2.0},
            {"rsi2_lo": 15, "bb_touch": False, "vol_limit": 2.0},
            {"rsi2_lo": 20, "bb_touch": False, "vol_limit": 2.0},
        ]
        rr_combos = [
            (1.0, 2.0, False), (1.0, 3.0, False), (1.5, 3.0, False),
            (1.5, 4.5, False), (1.0, 2.0, True), (1.0, 3.0, True),
            (1.5, 3.0, True), (1.5, 4.5, True), (2.0, 4.0, True),
            (1.0, 4.0, True), (1.0, 5.0, True),
        ]
        
        a_results = []
        for pc in param_combos:
            sigs = strat_mom_rev(df_1h, **pc)
            if len(sigs) < 5: continue
            for sl, tp, trail in rr_combos:
                trades = backtest(df_1h, sigs, sl_mult=sl, tp_mult=tp, trailing=trail)
                tag = f"rsi{pc['rsi2_lo']}_bb{'Y' if pc['bb_touch'] else 'N'}" \
                      f"_v{pc['vol_limit']}"
                rr_tag = f"{'T' if trail else ''}{sl:.0f}:{tp:.0f}"
                r = analyze(trades, f"A.MomRev {tag} [{rr_tag}]")
                if r: a_results.append(r)
        
        a_results.sort(key=lambda x: x["pf"], reverse=True)
        print_table(a_results[:8])
        if a_results: results.extend(a_results[:3])
        
        # ═══ B: OI Proxy sweep ═══
        print(f"\n  ─── B: OI Proxy Sweep ───")
        
        b_results = []
        for lb in [5, 10, 15, 20]:
            for tf in [True, False]:
                for vf in [True, False]:
                    sigs = strat_oi_proxy(df_1h, lookback=lb, vol_filter=vf, trend_filter=tf)
                    if len(sigs) < 5: continue
                    for sl, tp, trail in [(1.5, 4.5, False), (1.0, 3.0, True), 
                                           (1.5, 3.0, True), (1.0, 4.0, True),
                                           (1.5, 4.5, True), (2.0, 6.0, True)]:
                        trades = backtest(df_1h, sigs, sl_mult=sl, tp_mult=tp, trailing=trail)
                        tag = f"lb{lb}_tf{'Y' if tf else 'N'}_vf{'Y' if vf else 'N'}"
                        rr_tag = f"{'T' if trail else ''}{sl:.0f}:{tp:.0f}"
                        r = analyze(trades, f"B.OI {tag} [{rr_tag}]")
                        if r: b_results.append(r)
        
        b_results.sort(key=lambda x: x["pf"], reverse=True)
        print_table(b_results[:8])
        if b_results: results.extend(b_results[:3])
        
        # ═══ C: BB-KC Squeeze sweep ═══
        print(f"\n  ─── C: BB-KC Squeeze Sweep ───")
        
        c_results = []
        for sq_bars in [2, 3, 5]:
            for rf in [True, False]:
                for vc in [True, False]:
                    sigs = strat_squeeze(df_1h, squeeze_bars=sq_bars, rsi_filter=rf, vol_confirm=vc)
                    if len(sigs) < 5: continue
                    for sl, tp, trail in [(1.5, 3.0, False), (1.5, 4.5, False),
                                           (1.0, 3.0, True), (1.5, 4.5, True),
                                           (1.0, 4.0, True)]:
                        trades = backtest(df_1h, sigs, sl_mult=sl, tp_mult=tp, trailing=trail)
                        tag = f"sq{sq_bars}_rf{'Y' if rf else 'N'}_vc{'Y' if vc else 'N'}"
                        rr_tag = f"{'T' if trail else ''}{sl:.0f}:{tp:.0f}"
                        r = analyze(trades, f"C.Squeeze {tag} [{rr_tag}]")
                        if r: c_results.append(r)
        
        c_results.sort(key=lambda x: x["pf"], reverse=True)
        print_table(c_results[:8])
        if c_results: results.extend(c_results[:3])
        
        # ═══ D: Liquidation Cascade sweep ═══
        print(f"\n  ─── D: Liquidation Cascade Sweep ───")
        
        d_results = []
        for vs in [1.5, 2.0, 2.5, 3.0]:
            for rsi_ex in [15, 20, 25]:
                for wait in [1, 2, 3]:
                    sigs = strat_liq_cascade(df_1h, vol_spike=vs, rsi_extreme=rsi_ex, wait_bars=wait)
                    if len(sigs) < 5: continue
                    for sl, tp, trail in [(1.5, 3.0, True), (1.5, 4.5, True),
                                           (1.0, 3.0, True), (1.0, 4.0, True)]:
                        trades = backtest(df_1h, sigs, sl_mult=sl, tp_mult=tp, trailing=trail)
                        tag = f"vs{vs}_rsi{rsi_ex}_w{wait}"
                        rr_tag = f"T{sl:.0f}:{tp:.0f}"
                        r = analyze(trades, f"D.LiqCasc {tag} [{rr_tag}]")
                        if r: d_results.append(r)
        
        d_results.sort(key=lambda x: x["pf"], reverse=True)
        print_table(d_results[:8])
        if d_results: results.extend(d_results[:3])
        
        # ═══ E: Ultra Combined sweep ═══
        print(f"\n  ─── E: ULTRA Combined Sweep ───")
        
        e_results = []
        for ms in [3, 4, 5, 6]:
            sigs = strat_ultra(df_1h, min_score=ms)
            if len(sigs) < 5: continue
            for sl, tp, trail in [(1.0, 2.0, True), (1.0, 3.0, True), (1.5, 3.0, True),
                                   (1.5, 4.5, True), (1.0, 4.0, True), (1.0, 5.0, True),
                                   (2.0, 4.0, True), (1.5, 4.5, False), (1.0, 3.0, False)]:
                trades = backtest(df_1h, sigs, sl_mult=sl, tp_mult=tp, trailing=trail)
                rr_tag = f"{'T' if trail else ''}{sl:.0f}:{tp:.0f}"
                r = analyze(trades, f"E.Ultra ms{ms} [{rr_tag}]")
                if r: e_results.append(r)
        
        e_results.sort(key=lambda x: x["pf"], reverse=True)
        print_table(e_results[:8])
        if e_results: results.extend(e_results[:3])
        
        # ═══ BEST FOR THIS ASSET ═══
        results.sort(key=lambda x: x["pf"] if x["trades"] >= 10 else 0, reverse=True)
        print(f"\n  ★★★ TOP 10 FOR {name} ★★★")
        print_table(results[:10])
        
        for r in results[:10]:
            grand.append({**r, "asset": name})
        
        print(f"\n  ({time.time()-t0:.0f}s)")
    
    # ═══ GRAND FINAL RANKING ═══
    print(f"\n{'='*120}")
    print(f"  🏆🏆🏆 GRAND FINAL RANKING — ALL ASSETS 🏆🏆🏆")
    print(f"{'='*120}")
    
    grand.sort(key=lambda x: x["pf"] if x["trades"] >= 10 else 0, reverse=True)
    
    print(f"\n  {'#':<3} {'Asset':<4} {'Strategy':<50} {'N':>5} {'WR%':>6} {'PF':>5} "
          f"{'P&L':>11} {'R:R':>5} {'Expect':>7} {'MCL':>4}")
    print(f"  {'='*3} {'='*4} {'='*50} {'='*5} {'='*6} {'='*5} {'='*11} {'='*5} {'='*7} {'='*4}")
    
    for i, r in enumerate(grand[:25]):
        mark = "🏆" if i < 3 else ("✅" if r["pf"] >= 1.3 else "")
        print(f"  {i+1:<3} {r['asset']:<4} {r['name']:<50} {r['trades']:>5} "
              f"{r['wr']:>5.1f}% {r['pf']:>4.2f} ${r['pnl']:>+9,} "
              f"{r['rr']:>5.2f} {r['exp']:>+6.3f} {r['mcl']:>4} {mark}")
    
    # ═══ ASSET-SPECIFIC RECOMMENDATION ═══
    print(f"\n{'='*120}")
    print(f"  ASSET-SPECIFIC BEST STRATEGY")
    print(f"{'='*120}")
    
    for asset in ["BTC", "ETH", "SOL"]:
        asset_results = [r for r in grand if r["asset"] == asset and r["trades"] >= 10]
        if asset_results:
            best = max(asset_results, key=lambda x: x["pf"])
            print(f"\n  {asset}: {best['name']}")
            print(f"    Trades={best['trades']} WR={best['wr']}% PF={best['pf']} "
                  f"P&L=${best['pnl']:+,} R:R={best['rr']} MaxDD=${best['mdd']:,}")
    
    print(f"\n{'='*120}")
    print("  DONE")
    print(f"{'='*120}")
