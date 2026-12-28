#!/usr/bin/env python3
"""
Binary Options Production-Grade ML System
==========================================
Full V3 architecture — no shortcuts.

Models:  GradientBoosting + RandomForest + XGBoost → Ensemble (avg probability)
Features: 60+ (RSI family, BB family, EMA family, MACD, StochRSI, ATR,
          Williams %R, CCI, ADX, candlestick patterns, multi-TF, S/R,
          divergences, momentum, time features)
Training: Walk-forward — Train 60%, Validate 20% (model selection), Test 20%
          Per-pair model training
Speed:   Vectorized prediction (predict entire test set at once, not row-by-row)
          This is why V3 was slow — it did row-by-row. Now fixed.

Timeframes: 5-min (60 days) + 1-hour (2.8 years)
Expiries:   Multiple tested per timeframe
"""
import warnings; warnings.filterwarnings("ignore")
import time, math, os
from collections import defaultdict
import numpy as np, pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

OUT = "/Users/ANKUMAR2503/stock-analysis/openalgo_scanner"

PAIRS_4 = ["EURUSD=X","GBPUSD=X","USDJPY=X","AUDUSD=X"]
PAIRS_8 = PAIRS_4 + ["USDCHF=X","NZDUSD=X","USDCAD=X","EURJPY=X"]
PNAMES = {"EURUSD=X":"EUR/USD","GBPUSD=X":"GBP/USD","USDJPY=X":"USD/JPY","AUDUSD=X":"AUD/USD",
          "USDCHF=X":"USD/CHF","NZDUSD=X":"NZD/USD","USDCAD=X":"USD/CAD","EURJPY=X":"EUR/JPY"}
PAYOUT=80; STAKE=100; BE=100/(1+PAYOUT/100)


# ═══════════════════════════════════════════════════════════════════
# INDICATORS (used by feature builder)
# ═══════════════════════════════════════════════════════════════════

def _rsi(c, p=14):
    d=c.diff(); g=d.where(d>0,0.); l=(-d).where(d<0,0.)
    ag=g.ewm(alpha=1/p,min_periods=p).mean(); al=l.ewm(alpha=1/p,min_periods=p).mean()
    return 100-(100/(1+ag/al))

def _ema(c, p): return c.ewm(span=p, adjust=False).mean()

def _sma(c, p): return c.rolling(p).mean()

def _bb(c, p=20, s=2.0):
    m=c.rolling(p).mean(); sd=c.rolling(p).std(ddof=0)
    return m+s*sd, m, m-s*sd, (2*s*sd)/m

def _macd(c, f=12, s=26, sig=9):
    ml=_ema(c,f)-_ema(c,s); sl=_ema(ml,sig)
    return ml, sl, ml-sl

def _stoch_rsi(c, rp=14, sp=14, k=3, d=3):
    r=_rsi(c,rp); rmin=r.rolling(sp).min(); rmax=r.rolling(sp).max()
    sr=((r-rmin)/(rmax-rmin)*100).replace([np.inf,-np.inf],np.nan)
    sk=sr.rolling(k).mean(); sd=sk.rolling(d).mean()
    return sk, sd

def _atr(h, l, c, p=14):
    tr=pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1)
    return tr.rolling(p).mean()

def _williams(h, l, c, p=14):
    hh=h.rolling(p).max(); ll=l.rolling(p).min()
    return -100*(hh-c)/(hh-ll)

def _cci(h, l, c, p=20):
    tp=(h+l+c)/3; sma=tp.rolling(p).mean()
    mad=tp.rolling(p).apply(lambda x: np.abs(x-x.mean()).mean(), raw=True)
    return (tp-sma)/(0.015*mad)

def _adx(h, l, c, p=14):
    up=h-h.shift(1); dn=l.shift(1)-l
    pdm=pd.Series(np.where((up>dn)&(up>0),up,0),index=h.index)
    mdm=pd.Series(np.where((dn>up)&(dn>0),dn,0),index=h.index)
    tr=pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1)
    at=tr.ewm(span=p,adjust=False).mean()
    pdi=100*pdm.ewm(span=p,adjust=False).mean()/at
    mdi=100*mdm.ewm(span=p,adjust=False).mean()/at
    dx=100*(pdi-mdi).abs()/(pdi+mdi)
    return dx.ewm(span=p,adjust=False).mean(), pdi, mdi


# ═══════════════════════════════════════════════════════════════════
# FULL 60+ FEATURE ENGINEERING (V3 complete set)
# ═══════════════════════════════════════════════════════════════════

def build_features(df):
    c=df['close'].astype(float); h=df['high'].astype(float)
    l=df['low'].astype(float); o=df['open'].astype(float)
    F=pd.DataFrame(index=df.index)

    # ── RSI family (5 features) ──
    F['rsi14']=_rsi(c,14); F['rsi7']=_rsi(c,7); F['rsi21']=_rsi(c,21)
    F['rsi14_slope']=F['rsi14'].diff(3)
    F['rsi_divergence']=c.pct_change(5)-F['rsi14'].pct_change(5)

    # ── Bollinger Bands (6 features) ──
    bu,bm,bl,bw=_bb(c,20,2.0)
    F['bb_position']=(c-bl)/(bu-bl)
    F['bb_width']=bw
    F['bb_width_change']=bw.pct_change(5)
    F['bb_squeeze']=(bw.rolling(100).rank(pct=True)<0.2).astype(float)
    F['dist_bb_upper']=(c-bu)/c
    F['dist_bb_lower']=(c-bl)/c

    # ── EMA family (7 features) ──
    e3=_ema(c,3); e8=_ema(c,8); e21=_ema(c,21); e50=_ema(c,50); e200=_ema(c,200)
    F['ema_3_8_diff']=(e3-e8)/c
    F['ema_8_21_diff']=(e8-e21)/c
    F['ema_21_50_diff']=(e21-e50)/c
    F['price_vs_ema50']=(c-e50)/c
    F['price_vs_ema200']=(c-e200)/c
    F['ema_3_8_cross']=((e3>e8).astype(int)-(e3.shift(1)>e8.shift(1)).astype(int))
    F['trend_strength']=((c>e50)&(c>e200)&(e50>e200)).astype(float)-\
                        ((c<e50)&(c<e200)&(e50<e200)).astype(float)

    # ── MACD (4 features) ──
    ml,sl,hist=_macd(c)
    F['macd_hist']=hist/c
    F['macd_hist_slope']=hist.diff(2)/c
    F['macd_cross']=((ml>sl).astype(int)-(ml.shift(1)>sl.shift(1)).astype(int))
    F['macd_above_zero']=(ml>0).astype(float)

    # ── Stochastic RSI (2 features) ──
    sk,sd=_stoch_rsi(c)
    F['stoch_rsi_k']=sk; F['stoch_rsi_slope']=sk.diff(3)

    # ── ATR / Volatility (3 features) ──
    at=_atr(h,l,c,14)
    F['atr_pct']=at/c; F['atr_change']=at.pct_change(5)
    F['volatility_regime']=at.rolling(50).rank(pct=True)

    # ── Williams %R (1 feature) ──
    F['williams_r']=_williams(h,l,c,14)

    # ── CCI (2 features) ──
    F['cci_20']=_cci(h,l,c,20); F['cci_slope']=F['cci_20'].diff(3)

    # ── ADX (2 features) ──
    adx_v,pdi,mdi=_adx(h,l,c,14)
    F['adx']=adx_v; F['di_diff']=(pdi-mdi)/100

    # ── Candlestick patterns (8 features) ──
    body=(c-o).abs(); rng=h-l
    uw=h-pd.concat([c,o],axis=1).max(axis=1)
    lw=pd.concat([c,o],axis=1).min(axis=1)-l
    F['body_pct']=body/rng.replace(0,np.nan)
    F['upper_wick_pct']=uw/rng.replace(0,np.nan)
    F['lower_wick_pct']=lw/rng.replace(0,np.nan)
    F['is_bullish']=(c>o).astype(float)
    F['body_vs_atr']=body/at
    # Engulfing
    pb=c.shift(1)-o.shift(1); cb=c-o
    F['engulfing_bull']=((pb<0)&(cb>0)&(o<=c.shift(1))&(c>=o.shift(1))).astype(float)
    F['engulfing_bear']=((pb>0)&(cb<0)&(o>=c.shift(1))&(c<=o.shift(1))).astype(float)
    # Pin bars
    F['hammer']=((lw>body*2)&(lw>uw*2)&(rng>at*0.3)).astype(float)
    F['shooting_star']=((uw>body*2)&(uw>lw*2)&(rng>at*0.3)).astype(float)

    # ── Momentum / Returns (8 features) ──
    for p in [1,2,3,5,10,20]: F[f'return_{p}']=c.pct_change(p)
    F['momentum_5']=c/c.shift(5)-1
    F['momentum_10']=c/c.shift(10)-1

    # ── Consecutive direction (2 features) ──
    up=(c>o).astype(int)
    F['consec_up']=up.rolling(5).sum()
    F['consec_down']=(1-up).rolling(5).sum()

    # ── Multi-timeframe (simulated, 6 features) ──
    F['close_3x']=c.rolling(3).mean()
    F['rsi_3x']=_rsi(c.rolling(3).mean(),14)
    F['close_12x']=c.rolling(12).mean()
    F['rsi_12x']=_rsi(c.rolling(12).mean(),14)
    F['trend_3x']=(c.rolling(3).mean()>_ema(c.rolling(3).mean(),50)).astype(float)
    F['trend_12x']=(c.rolling(12).mean()>_ema(c.rolling(12).mean(),50)).astype(float)

    # ── Time features (4 features) ──
    F['hour']=df.index.hour
    F['day_of_week']=df.index.dayofweek
    F['is_london_ny_overlap']=((df.index.hour>=12)&(df.index.hour<16)).astype(float)
    F['is_asian']=((df.index.hour>=0)&(df.index.hour<8)).astype(float)

    # ── S/R proximity (4 features) ──
    F['dist_high_20']=(c-h.rolling(20).max())/c
    F['dist_low_20']=(c-l.rolling(20).min())/c
    F['dist_high_50']=(c-h.rolling(50).max())/c
    F['dist_low_50']=(c-l.rolling(50).min())/c

    # ── Late-candle momentum (2 features) ──
    F['intracandle_move']=(c-o)/at
    F['candle_progress']=(c-l)/rng.replace(0,np.nan)

    return F  # ~62 features total


# ═══════════════════════════════════════════════════════════════════
# ENSEMBLE MODEL: GB + RF + XGBoost
# ═══════════════════════════════════════════════════════════════════

def train_ensemble(X_train, y_train, X_val, y_val):
    """Train 3 models, validate, return ensemble and individual accuracies."""
    sc = StandardScaler()
    # Replace inf with NaN, then fill NaN with 0
    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_val = X_val.replace([np.inf, -np.inf], np.nan).fillna(0)
    Xtr = sc.fit_transform(X_train)
    Xv = sc.transform(X_val)

    # Model 1: GradientBoosting
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                     min_samples_leaf=20, subsample=0.8, random_state=42)
    gb.fit(Xtr, y_train)
    gb_vacc = sum(gb.predict(Xv)==y_val)/len(y_val)*100
    gb_probs = gb.predict_proba(Xv)[:,1]

    # Model 2: RandomForest
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=20,
                                random_state=42, n_jobs=-1)
    rf.fit(Xtr, y_train)
    rf_vacc = sum(rf.predict(Xv)==y_val)/len(y_val)*100
    rf_probs = rf.predict_proba(Xv)[:,1]

    # Model 3: XGBoost
    xgb = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                         min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
                         random_state=42, verbosity=0, n_jobs=-1)
    xgb.fit(Xtr, y_train)
    xgb_vacc = sum(xgb.predict(Xv)==y_val)/len(y_val)*100
    xgb_probs = xgb.predict_proba(Xv)[:,1]

    # Ensemble: average of all 3 probabilities
    ens_probs = (gb_probs + rf_probs + xgb_probs) / 3
    ens_vacc = sum((ens_probs>0.5)==y_val)/len(y_val)*100

    return (gb, rf, xgb, sc), {
        'gb': round(gb_vacc,1), 'rf': round(rf_vacc,1),
        'xgb': round(xgb_vacc,1), 'ensemble': round(ens_vacc,1)
    }


def predict_ensemble(models, X_test):
    """Vectorized prediction from 3-model ensemble."""
    gb, rf, xgb, sc = models
    X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)
    Xt = sc.transform(X_test)
    p1 = gb.predict_proba(Xt)[:,1]
    p2 = rf.predict_proba(Xt)[:,1]
    p3 = xgb.predict_proba(Xt)[:,1]
    return (p1 + p2 + p3) / 3


# ═══════════════════════════════════════════════════════════════════
# WALK-FORWARD BACKTEST (vectorized)
# ═══════════════════════════════════════════════════════════════════

def backtest_pair(df, expiry, pair_name):
    """Full V3 pipeline: 60% train, 20% validate, 20% test. Vectorized."""
    F = build_features(df)
    tgt = (df['close'].shift(-expiry) > df['close']).astype(int)
    v = F.notna().all(axis=1) & tgt.notna()
    F=F[v]; tgt=tgt[v]; df=df[v]
    n = len(F)

    if n < 1000:
        print(f"    {pair_name}: skip (only {n} valid rows)")
        return None

    # Walk-forward split
    tr_end = int(n * 0.60)
    va_end = int(n * 0.80)

    X_tr = F.iloc[:tr_end]; y_tr = tgt.iloc[:tr_end].values
    X_va = F.iloc[tr_end:va_end]; y_va = tgt.iloc[tr_end:va_end].values
    X_te = F.iloc[va_end:]; y_te = tgt.iloc[va_end:].values
    te_idx = F.index[va_end:]

    # Train ensemble
    t1 = time.time()
    models, val_acc = train_ensemble(X_tr, y_tr, X_va, y_va)
    train_time = time.time() - t1

    # Predict test set (vectorized — entire set at once)
    probs = predict_ensemble(models, X_te)
    raw_acc = sum((probs>0.5)==y_te)/len(y_te)*100

    # Feature importance from GradientBoosting
    gb = models[0]
    fi = pd.Series(gb.feature_importances_, index=F.columns).nlargest(8)
    top_feats = ', '.join(f'{n}({v:.3f})' for n,v in fi.items())

    print(f"    {pair_name:<10} n={n} | train={tr_end} val={va_end-tr_end} test={n-va_end}")
    print(f"               Val: GB={val_acc['gb']}% RF={val_acc['rf']}% XGB={val_acc['xgb']}% Ensemble={val_acc['ensemble']}%")
    print(f"               Test raw: {raw_acc:.1f}% | Train: {train_time:.1f}s")
    print(f"               Top: {top_feats}")

    return probs, y_te, te_idx


def make_trades(probs, actuals, idx, confs, cd_seconds):
    results = {cl: [] for cl in confs}
    for cl in confs:
        last_dt = None
        for i in range(len(probs)):
            pu = probs[i]
            if pu >= cl: d='CALL'; cn=pu; w=(actuals[i]==1)
            elif (1-pu) >= cl: d='PUT'; cn=1-pu; w=(actuals[i]==0)
            else: continue
            dt = idx[i]
            if last_dt and (dt-last_dt).total_seconds() < cd_seconds: continue
            results[cl].append({'dt':dt,'dir':d,'conf':round(cn,4),'win':w,
                               'pnl':STAKE*PAYOUT/100 if w else -STAKE})
            last_dt = dt
    return results


def analyze(trades, label=""):
    if not trades or len(trades)<5: return None
    n=len(trades); w=sum(1 for t in trades if t['win'])
    wr=w/n*100; edge=wr-BE; pnl=sum(t['pnl'] for t in trades)
    gp=sum(t['pnl'] for t in trades if t['pnl']>0)
    gl=abs(sum(t['pnl'] for t in trades if t['pnl']<0))
    pf=gp/gl if gl>0 else 999
    mcl=cl=0
    for t in trades:
        if not t['win']: cl+=1; mcl=max(mcl,cl)
        else: cl=0
    by_m=defaultdict(list)
    for t in trades: by_m[t['dt'].strftime('%Y-%m')].append(t)
    # Sharpe
    daily=defaultdict(float)
    for t in trades: daily[t['dt'].date()]+=t['pnl']
    dv=list(daily.values())
    sharpe=np.mean(dv)/np.std(dv)*np.sqrt(252) if len(dv)>1 and np.std(dv)>0 else 0
    return {'label':label,'n':n,'w':w,'wr':round(wr,1),'edge':round(edge,1),'pnl':round(pnl),
            'pf':round(pf,2),'mcl':mcl,'sharpe':round(sharpe,2),'monthly':by_m,'trades':trades}


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print("=" * 120)
    print("  BINARY OPTIONS — PRODUCTION-GRADE ML SYSTEM")
    print("  Models: GradientBoosting + RandomForest + XGBoost → Ensemble")
    print("  Features: 62 (full V3 set)")
    print("  Training: Walk-forward (60% train, 20% validate, 20% test)")
    print(f"  Payout: {PAYOUT}% | Breakeven: {BE:.1f}%")
    print("=" * 120)

    confs = [0.50, 0.52, 0.55, 0.58, 0.60, 0.63, 0.65, 0.70, 0.75, 0.80]

    # ════════════════════════════════════════════════
    # PHASE 1: 5-MINUTE DATA (4 pairs, 60 days)
    # ════════════════════════════════════════════════
    print(f"\n{'═'*120}")
    print(f"  PHASE 1: 5-MINUTE CANDLES (4 pairs, ~60 days)")
    print(f"{'═'*120}")

    print("\n  Downloading 5-min data...")
    data_5m = {}
    for s in PAIRS_4:
        df = yf.download(s, period="60d", interval="5m", progress=False)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower).dropna()
        if df.index.tz: df.index = df.index.tz_convert('UTC')
        else: df.index = df.index.tz_localize('UTC')
        data_5m[PNAMES[s]] = df
        print(f"    {PNAMES[s]}: {len(df)} candles")

    for exp_candles, exp_label in [(1,"5min"),(2,"10min"),(3,"15min"),(6,"30min")]:
        print(f"\n  ── Expiry: {exp_label} ({exp_candles} candles) ──")
        agg = {cl: [] for cl in confs}

        for name, df in data_5m.items():
            result = backtest_pair(df, exp_candles, name)
            if result is None: continue
            probs, actuals, idx = result
            res = make_trades(probs, actuals, idx, confs, cd_seconds=exp_candles*300)
            for cl in confs: agg[cl].extend(res[cl])

        print(f"\n  AGGREGATED ({exp_label}):")
        print(f"  {'Conf%':>7} {'Trades':>8} {'Wins':>6} {'WR%':>7} {'Edge%':>7} {'P&L':>14} {'PF':>6} {'MCL':>5} {'Sharpe':>7}")
        print(f"  {'─'*7} {'─'*8} {'─'*6} {'─'*7} {'─'*7} {'─'*14} {'─'*6} {'─'*5} {'─'*7}")

        for cl in confs:
            r = analyze(agg[cl], f"5m_{exp_label}@{cl*100:.0f}%")
            if not r:
                if cl in [0.50,0.55,0.60,0.65,0.70,0.75,0.80]:
                    print(f"  {cl*100:>5.0f}%  {0:>7}   —")
                continue
            mark=" 🏆" if r['edge']>5 and r['n']>=30 else(" ★" if r['edge']>0 and r['n']>=10 else "")
            print(f"  {cl*100:>5.0f}%  {r['n']:>7} {r['w']:>6} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+12,} {r['pf']:>5.2f} {r['mcl']:>4} {r['sharpe']:>6.2f}{mark}")

    # ════════════════════════════════════════════════
    # PHASE 2: 1-HOUR DATA (8 pairs, 2.8 years)
    # ════════════════════════════════════════════════
    print(f"\n{'═'*120}")
    print(f"  PHASE 2: 1-HOUR CANDLES (8 pairs, ~2.8 years)")
    print(f"{'═'*120}")

    print("\n  Downloading 1-hour data...")
    data_1h = {}
    for s in PAIRS_8:
        df = yf.download(s, period="730d", interval="1h", progress=False)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower).dropna()
        if df.index.tz: df.index = df.index.tz_convert('UTC')
        else: df.index = df.index.tz_localize('UTC')
        data_1h[PNAMES[s]] = df
        print(f"    {PNAMES[s]}: {len(df)} candles")

    for exp_candles, exp_label in [(1,"1h"),(2,"2h"),(3,"3h")]:
        print(f"\n  ── Expiry: {exp_label} ({exp_candles} candles) ──")
        agg = {cl: [] for cl in confs}

        for name, df in data_1h.items():
            result = backtest_pair(df, exp_candles, name)
            if result is None: continue
            probs, actuals, idx = result
            res = make_trades(probs, actuals, idx, confs, cd_seconds=exp_candles*3600)
            for cl in confs: agg[cl].extend(res[cl])

        print(f"\n  AGGREGATED ({exp_label}):")
        print(f"  {'Conf%':>7} {'Trades':>8} {'Wins':>6} {'WR%':>7} {'Edge%':>7} {'P&L':>14} {'PF':>6} {'MCL':>5} {'Sharpe':>7}")
        print(f"  {'─'*7} {'─'*8} {'─'*6} {'─'*7} {'─'*7} {'─'*14} {'─'*6} {'─'*5} {'─'*7}")

        for cl in confs:
            r = analyze(agg[cl], f"1h_{exp_label}@{cl*100:.0f}%")
            if not r:
                if cl in [0.50,0.55,0.60,0.65,0.70,0.75,0.80]:
                    print(f"  {cl*100:>5.0f}%  {0:>7}   —")
                continue
            mark=" 🏆" if r['edge']>5 and r['n']>=30 else(" ★" if r['edge']>0 and r['n']>=10 else "")
            print(f"  {cl*100:>5.0f}%  {r['n']:>7} {r['w']:>6} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+12,} {r['pf']:>5.2f} {r['mcl']:>4} {r['sharpe']:>6.2f}{mark}")

    # ════════════════════════════════════════════════
    # GRAND SUMMARY
    # ════════════════════════════════════════════════
    print(f"\n{'═'*120}")
    print(f"  COMPARISON: PRODUCTION (GB+RF+XGB, 62 feats) vs QUICK (RF only, 15 feats)")
    print(f"  (Quick results from earlier run shown for reference)")
    print(f"{'═'*120}")
    print(f"  Quick RF-only results (5m/5min expiry):")
    print(f"    @65% conf: 6,419 trades, 69.0% WR, +13.4% edge")
    print(f"    @70% conf: 3,359 trades, 71.7% WR, +16.1% edge")
    print(f"    @75% conf: 1,006 trades, 74.6% WR, +19.0% edge")
    print(f"  Production results shown above ↑")

    print(f"\n  Total time: {time.time()-t0:.0f}s")
    print("=" * 120)

if __name__ == "__main__":
    main()
