#!/usr/bin/env python3
"""
Binary Options — Short Timeframe Backtest (5min, 15min, 1h)
============================================================
Tests the ML strategy on shorter candle intervals.
yfinance limits: 5min/15min = 60 days max, 1h = 730 days.
We also re-test the V3-style model (more features, GradientBoosting)
to see if the 74% result holds on fresh data.
"""
import warnings; warnings.filterwarnings("ignore")
import time, math, os
from collections import defaultdict
import numpy as np, pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

OUT = "/Users/ANKUMAR2503/stock-analysis/openalgo_scanner"

SYMS = ["EURUSD=X","GBPUSD=X","USDJPY=X","AUDUSD=X"]
NAMES = {"EURUSD=X":"EUR/USD","GBPUSD=X":"GBP/USD","USDJPY=X":"USD/JPY","AUDUSD=X":"AUD/USD"}
PAYOUT=80; STAKE=100; BE=100/(1+PAYOUT/100)

def download(interval, period):
    data = {}
    for s in SYMS:
        df = yf.download(s, period=period, interval=interval, progress=False)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower).dropna()
        if df.index.tz: df.index = df.index.tz_convert('UTC')
        else: df.index = df.index.tz_localize('UTC')
        data[NAMES[s]] = df
    return data

def _rsi(c, p=14):
    d=c.diff(); g=d.where(d>0,0.); l=(-d).where(d<0,0.)
    ag=g.ewm(alpha=1/p,min_periods=p).mean(); al=l.ewm(alpha=1/p,min_periods=p).mean()
    return 100-(100/(1+ag/al))
def _ema(c,p): return c.ewm(span=p,adjust=False).mean()

def build_feats(df):
    c=df['close'].astype(float); h=df['high'].astype(float)
    l=df['low'].astype(float); o=df['open'].astype(float)
    F=pd.DataFrame(index=df.index)
    # RSI
    F['rsi14']=_rsi(c,14); F['rsi7']=_rsi(c,7); F['rsi_s']=F['rsi14'].diff(3)
    F['rsi_div']=c.pct_change(5)-F['rsi14'].pct_change(5)
    # BB
    m=c.rolling(20).mean(); sd=c.rolling(20).std(ddof=0)
    bu=m+2*sd; bl=m-2*sd
    F['bb_pos']=(c-bl)/(bu-bl); F['bb_w']=(4*sd)/m
    F['bb_wc']=F['bb_w'].pct_change(5)
    F['bb_sq']=(F['bb_w'].rolling(100).rank(pct=True)<0.2).astype(float)
    F['d_bbu']=(c-bu)/c; F['d_bbl']=(c-bl)/c
    # EMA
    e3=_ema(c,3); e8=_ema(c,8); e50=_ema(c,50); e200=_ema(c,200)
    F['ema38']=(e3-e8)/c; F['px_e50']=(c-e50)/c; F['px_e200']=(c-e200)/c
    F['e38x']=((e3>e8).astype(int)-(e3.shift(1)>e8.shift(1)).astype(int))
    F['trend']=((c>e50)&(c>e200)).astype(float)-((c<e50)&(c<e200)).astype(float)
    # MACD
    ml=_ema(c,12)-_ema(c,26); sl=_ema(ml,9)
    F['macd_h']=(ml-sl)/c; F['macd_hs']=(ml-sl).diff(2)/c
    F['macd_x']=((ml>sl).astype(int)-(ml.shift(1)>sl.shift(1)).astype(int))
    # StochRSI
    r=_rsi(c,14); rmin=r.rolling(14).min(); rmax=r.rolling(14).max()
    F['stoch']=((r-rmin)/(rmax-rmin)*100).replace([np.inf,-np.inf],np.nan).rolling(3).mean()
    F['stoch_s']=F['stoch'].diff(3)
    # ATR/Vol
    tr=pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1)
    at=tr.rolling(14).mean()
    F['atr']=at/c; F['atr_c']=at.pct_change(5); F['vol_r']=at.rolling(50).rank(pct=True)
    # Candle
    body=(c-o).abs(); rng=h-l
    F['body_p']=body/rng.replace(0,np.nan); F['bull']=(c>o).astype(float)
    F['body_a']=body/at; F['intra']=(c-o)/at
    uw=h-pd.concat([c,o],axis=1).max(axis=1); lw=pd.concat([c,o],axis=1).min(axis=1)-l
    F['uw']=uw/rng.replace(0,np.nan); F['lw']=lw/rng.replace(0,np.nan)
    # Engulfing
    pb=c.shift(1)-o.shift(1); cb=c-o
    F['eng_b']=((pb<0)&(cb>0)&(o<=c.shift(1))&(c>=o.shift(1))).astype(float)
    F['eng_s']=((pb>0)&(cb<0)&(o>=c.shift(1))&(c<=o.shift(1))).astype(float)
    # Returns
    for p in [1,2,3,5,10,20]: F[f'r{p}']=c.pct_change(p)
    F['c_up']=(c>o).astype(int).rolling(5).sum()
    # Multi-TF simulation
    F['close_3x']=c.rolling(3).mean(); F['rsi_3x']=_rsi(c.rolling(3).mean(),14)
    F['close_12x']=c.rolling(12).mean(); F['rsi_12x']=_rsi(c.rolling(12).mean(),14)
    # S/R
    F['dhi20']=(c-h.rolling(20).max())/c; F['dlo20']=(c-l.rolling(20).min())/c
    F['dhi50']=(c-h.rolling(50).max())/c; F['dlo50']=(c-l.rolling(50).min())/c
    # Time
    F['hour']=df.index.hour; F['dow']=df.index.dayofweek
    F['overlap']=((df.index.hour>=12)&(df.index.hour<16)).astype(float)
    F['candle_prog']=(c-l)/rng.replace(0,np.nan)
    return F

def run_pair(df, expiry_candles, use_gb=False):
    F = build_feats(df)
    tgt = (df['close'].shift(-expiry_candles) > df['close']).astype(int)
    v = F.notna().all(axis=1) & tgt.notna()
    F=F[v]; tgt=tgt[v]; df=df[v]
    n=len(F)
    if n < 1000: return None
    split=int(n*0.5)
    Xtr,ytr=F.iloc[:split],tgt.iloc[:split]
    Xte,yte=F.iloc[split:],tgt.iloc[split:]
    sc=StandardScaler(); Xtr_s=sc.fit_transform(Xtr); Xte_s=sc.transform(Xte)

    if use_gb:
        model=GradientBoostingClassifier(n_estimators=200,max_depth=4,learning_rate=0.05,
                                         min_samples_leaf=20,subsample=0.8,random_state=42)
    else:
        model=RandomForestClassifier(n_estimators=150,max_depth=5,min_samples_leaf=20,
                                     random_state=42,n_jobs=-1)
    model.fit(Xtr_s,ytr)
    probs=model.predict_proba(Xte_s)[:,1]
    raw_acc=sum((probs>0.5)==yte.values)/len(yte)*100
    return probs, yte.values, Xte.index, raw_acc, model

def make_trades(probs, actuals, idx, confs, cooldown_seconds):
    results={cl:[] for cl in confs}
    for cl in confs:
        last_dt=None
        for i in range(len(probs)):
            pu=probs[i]
            if pu>=cl: d='CALL'; w=(actuals[i]==1)
            elif (1-pu)>=cl: d='PUT'; w=(actuals[i]==0)
            else: continue
            dt=idx[i]
            if last_dt and (dt-last_dt).total_seconds()<cooldown_seconds: continue
            results[cl].append({'dt':dt,'dir':d,'conf':max(pu,1-pu),'win':w,
                               'pnl':STAKE*PAYOUT/100 if w else -STAKE})
            last_dt=dt
    return results

def analyze(trades):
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
    return {'n':n,'w':w,'wr':round(wr,1),'edge':round(edge,1),'pnl':round(pnl),
            'pf':round(pf,2),'mcl':mcl,'monthly':by_m,'trades':trades}

def main():
    t0=time.time()
    print("="*120)
    print("  BINARY OPTIONS — SHORT TIMEFRAME BACKTEST (5min, 15min, 1h)")
    print(f"  4 pairs | Payout {PAYOUT}% | BE {BE:.1f}%")
    print("  Uses V3 feature set (50+ features) + GradientBoosting for accuracy")
    print("="*120)

    # Timeframe configs: (interval, period, expiry_candles_to_test, cooldown_seconds, label)
    timeframes = [
        ("5m",  "60d", [1,2,3,4,6],  300,  "5-min candles (~60 days)"),
        ("15m", "60d", [1,2,3,4],    900,  "15-min candles (~60 days)"),
        ("1h",  "730d",[1,2,3,4],    3600, "1-hour candles (~2.8 years)"),
    ]

    confs = [0.50, 0.52, 0.55, 0.58, 0.60, 0.63, 0.65, 0.70, 0.75, 0.80]

    all_results = []  # For final ranking

    for interval, period, expiries, cd_sec, label in timeframes:
        print(f"\n{'═'*120}")
        print(f"  TIMEFRAME: {label} (interval={interval})")
        print(f"{'═'*120}")

        data = download(interval, period)
        for name, df in data.items():
            print(f"    {name}: {len(df)} candles ({df.index[0].date()} → {df.index[-1].date()})")

        for exp in expiries:
            # Calculate expiry in real time
            if interval == "5m": exp_min = exp * 5
            elif interval == "15m": exp_min = exp * 15
            else: exp_min = exp * 60

            print(f"\n  ── Expiry: {exp_min} min ({exp} candles) ──")
            agg = {cl: [] for cl in confs}

            for name, df in data.items():
                result = run_pair(df, exp, use_gb=True)
                if result is None:
                    print(f"    {name}: insufficient data"); continue
                probs, actuals, idx, raw_acc, model = result
                trades_by_conf = make_trades(probs, actuals, idx, confs, cd_sec)
                for cl in confs:
                    agg[cl].extend(trades_by_conf[cl])

                # Quick report
                r65 = analyze(trades_by_conf[0.65])
                r70 = analyze(trades_by_conf[0.70])
                n65 = r65['n'] if r65 else 0
                wr65 = f"{r65['wr']}%" if r65 else "—"
                n70 = r70['n'] if r70 else 0
                wr70 = f"{r70['wr']}%" if r70 else "—"
                print(f"    {name:<10} raw={raw_acc:.1f}%  @65%: {n65}tr,{wr65}  @70%: {n70}tr,{wr70}")

            # Aggregated results
            print(f"\n  {'Conf%':>7} {'Trades':>8} {'Wins':>6} {'WR%':>7} {'Edge%':>7} {'P&L':>14} {'PF':>6} {'MCL':>5}")
            print(f"  {'─'*7} {'─'*8} {'─'*6} {'─'*7} {'─'*7} {'─'*14} {'─'*6} {'─'*5}")

            for cl in confs:
                r = analyze(agg[cl])
                if not r:
                    if cl in [0.50,0.55,0.60,0.65,0.70,0.75]:
                        print(f"  {cl*100:>5.0f}%  {0:>7}   —")
                    continue
                mark = " 🏆" if r['edge']>5 and r['n']>=30 else(" ★" if r['edge']>0 and r['n']>=10 else "")
                print(f"  {cl*100:>5.0f}%  {r['n']:>7} {r['w']:>6} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+12,} {r['pf']:>5.2f} {r['mcl']:>4}{mark}")
                all_results.append({'tf':interval,'exp_min':exp_min,'conf':cl,
                                   'n':r['n'],'wr':r['wr'],'edge':r['edge'],
                                   'pnl':r['pnl'],'pf':r['pf'],'mcl':r['mcl']})

    # ─── GRAND RANKING across all timeframes ───
    print(f"\n{'═'*120}")
    print(f"  GRAND RANKING — ALL TIMEFRAMES × EXPIRIES × CONFIDENCES")
    print(f"{'═'*120}")
    df_all = pd.DataFrame(all_results)
    df_pos = df_all[(df_all['edge']>0) & (df_all['n']>=10)].copy()
    df_pos['score'] = df_pos['edge'] * np.sqrt(np.minimum(df_pos['n'], 500)) / np.sqrt(500)
    df_pos = df_pos.sort_values('score', ascending=False)

    print(f"\n  {'#':>3} {'TF':>5} {'Expiry':>8} {'Conf%':>7} {'Trades':>8} {'WR%':>7} {'Edge%':>7} {'P&L':>14} {'PF':>6}")
    print(f"  {'─'*3} {'─'*5} {'─'*8} {'─'*7} {'─'*8} {'─'*7} {'─'*7} {'─'*14} {'─'*6}")

    for i, (_, row) in enumerate(df_pos.head(20).iterrows(), 1):
        ic = "🏆" if i<=3 else "  "
        print(f"  {ic}{i:>2} {row['tf']:>5} {row['exp_min']:>5}min {row['conf']*100:>5.0f}%  {row['n']:>7} {row['wr']:>6.1f}% {row['edge']:>+6.1f}% ${row['pnl']:>+12,} {row['pf']:>5.2f}")

    # ─── Best per timeframe ───
    print(f"\n{'═'*120}")
    print(f"  BEST PER TIMEFRAME")
    print(f"{'═'*120}")
    for tf_name in ['5m','15m','1h']:
        sub = df_pos[df_pos['tf']==tf_name]
        if sub.empty:
            sub2 = df_all[(df_all['tf']==tf_name) & (df_all['n']>=10)].sort_values('edge', ascending=False)
            if not sub2.empty:
                r = sub2.iloc[0]
                print(f"  {tf_name:>5}: Best edge={r['edge']:+.1f}% @ {r['exp_min']}min exp, ≥{r['conf']*100:.0f}% conf | {r['n']} trades, {r['wr']}% WR (NEGATIVE EDGE)")
            continue
        best = sub.iloc[0]
        print(f"  {tf_name:>5}: Edge={best['edge']:+.1f}% @ {best['exp_min']}min exp, ≥{best['conf']*100:.0f}% conf | {best['n']} trades, {best['wr']}% WR, ${best['pnl']:+,} P&L, PF={best['pf']}")

    # Save
    pd.DataFrame(all_results).to_csv(f"{OUT}/binary_all_timeframes.csv", index=False)
    print(f"\n  Saved: binary_all_timeframes.csv | Time: {time.time()-t0:.0f}s")
    print("="*120)

if __name__=="__main__": main()
