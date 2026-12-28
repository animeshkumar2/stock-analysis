#!/usr/bin/env python3
"""
Binary Options Large-Scale ML Backtest — Chunked & Fast
========================================================
Step 1: Download all data and save to parquet
Step 2: Process each pair independently with lightweight model
Step 3: Aggregate results
"""
import warnings; warnings.filterwarnings("ignore")
import sys, time, math, os, json
from collections import defaultdict
import numpy as np, pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

OUT = "/Users/ANKUMAR2503/stock-analysis/openalgo_scanner"
CACHE = f"{OUT}/fx_cache"
os.makedirs(CACHE, exist_ok=True)

PAIRS = ["EURUSD=X","GBPUSD=X","USDJPY=X","AUDUSD=X","USDCHF=X","NZDUSD=X","USDCAD=X","EURJPY=X"]
PAIR_NAMES = {"EURUSD=X":"EUR/USD","GBPUSD=X":"GBP/USD","USDJPY=X":"USD/JPY","AUDUSD=X":"AUD/USD",
              "USDCHF=X":"USD/CHF","NZDUSD=X":"NZD/USD","USDCAD=X":"USD/CAD","EURJPY=X":"EUR/JPY"}
PAYOUT = 80
STAKE = 100
BE_WR = 100 / (1 + PAYOUT / 100)

# ─── Step 1: Download ───
def download_all():
    print("  Downloading 1-hour data (2+ years)...")
    for sym in PAIRS:
        path = f"{CACHE}/{sym.replace('=','_')}_1h.csv"
        if os.path.exists(path):
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            print(f"    {PAIR_NAMES[sym]}: {len(df)} candles (cached)")
            continue
        df = yf.download(sym, period="730d", interval="1h", progress=False)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower).dropna()
        if df.index.tz is not None: df.index = df.index.tz_convert('UTC')
        else: df.index = df.index.tz_localize('UTC')
        df.to_csv(path)
        print(f"    {PAIR_NAMES[sym]}: {len(df)} candles (downloaded)")

def load_pair(sym):
    path = f"{CACHE}/{sym.replace('=','_')}_1h.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.index.tz is None: df.index = df.index.tz_localize('UTC')
    return df

# ─── Features (lighter set: 35 features for speed) ───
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
    F['rsi14']=_rsi(c,14); F['rsi7']=_rsi(c,7)
    F['rsi_slope']=F['rsi14'].diff(3)
    # BB
    m=c.rolling(20).mean(); sd=c.rolling(20).std(ddof=0)
    bu=m+2*sd; bl=m-2*sd; bw=(bu-bl)/m
    F['bb_pos']=(c-bl)/(bu-bl); F['bb_w']=bw
    F['bb_sq']=(bw.rolling(100).rank(pct=True)<0.2).astype(float)
    # EMA
    e3=_ema(c,3); e8=_ema(c,8); e50=_ema(c,50); e200=_ema(c,200)
    F['ema38']=(e3-e8)/c; F['px_e50']=(c-e50)/c; F['px_e200']=(c-e200)/c
    F['trend']=((c>e50)&(c>e200)).astype(float)-((c<e50)&(c<e200)).astype(float)
    # MACD
    ml=_ema(c,12)-_ema(c,26); sl=_ema(ml,9)
    F['macd_h']=(ml-sl)/c; F['macd_s']=(ml-sl).diff(2)/c
    # Stoch RSI
    r=_rsi(c,14); rmin=r.rolling(14).min(); rmax=r.rolling(14).max()
    F['stoch']=((r-rmin)/(rmax-rmin)*100).replace([np.inf,-np.inf],np.nan).rolling(3).mean()
    # ATR
    tr=pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1)
    at=tr.rolling(14).mean()
    F['atr_pct']=at/c; F['vol_reg']=at.rolling(50).rank(pct=True)
    # Candle
    body=(c-o).abs(); rng=h-l
    F['body_pct']=body/rng.replace(0,np.nan)
    F['is_bull']=(c>o).astype(float); F['body_atr']=body/at
    F['intra']=(c-o)/at
    # Returns
    for p in [1,3,5,10,20]: F[f'ret{p}']=c.pct_change(p)
    # S/R
    F['dhi20']=(c-h.rolling(20).max())/c; F['dlo20']=(c-l.rolling(20).min())/c
    # Time
    F['hour']=df.index.hour; F['dow']=df.index.dayofweek
    F['overlap']=((df.index.hour>=12)&(df.index.hour<16)).astype(float)
    return F

# ─── Single pair walk-forward ───
def backtest_pair(sym, expiry_candles, conf_levels):
    df = load_pair(sym)
    feats = build_feats(df)
    future = df['close'].shift(-expiry_candles)
    target = (future > df['close']).astype(int)
    v = feats.notna().all(axis=1) & target.notna()
    feats=feats[v]; target=target[v]; df=df[v]
    n=len(feats)

    # Walk forward: train on first 50%, test rest, retrain every 1000 candles
    TRAIN_INIT=int(n*0.50); RETRAIN=1000
    results = {cl:[] for cl in conf_levels}
    model=None; scaler=None; last_tr=0

    for i in range(TRAIN_INIT, n):
        if model is None or (i-last_tr)>=RETRAIN:
            Xtr=feats.iloc[:i]; ytr=target.iloc[:i]
            vv=Xtr.notna().all(axis=1)&ytr.notna()
            Xtr=Xtr[vv]; ytr=ytr[vv]
            if len(Xtr)<500: continue
            scaler=StandardScaler(); Xs=scaler.fit_transform(Xtr)
            model=GradientBoostingClassifier(n_estimators=100,max_depth=3,learning_rate=0.05,
                                             min_samples_leaf=30,subsample=0.8,random_state=42)
            model.fit(Xs,ytr); last_tr=i

        row=feats.iloc[i:i+1]
        if row.isna().any().any(): continue
        xs=scaler.transform(row)
        pu=model.predict_proba(xs)[0][1]

        for cl in conf_levels:
            if pu>=cl:
                w=(target.iloc[i]==1)
                results[cl].append({'dt':df.index[i],'dir':'CALL','conf':pu,'win':w,'pnl':STAKE*PAYOUT/100 if w else -STAKE})
            elif (1-pu)>=cl:
                w=(target.iloc[i]==0)
                results[cl].append({'dt':df.index[i],'dir':'PUT','conf':1-pu,'win':w,'pnl':STAKE*PAYOUT/100 if w else -STAKE})

    # Apply cooldown (min 2h between trades)
    for cl in conf_levels:
        ts=results[cl]
        if len(ts)<2: continue
        filt=[ts[0]]
        for t in ts[1:]:
            if (t['dt']-filt[-1]['dt']).total_seconds()>=expiry_candles*3600:
                filt.append(t)
        results[cl]=filt

    return results

def stats(trades):
    if not trades: return None
    n=len(trades); w=sum(1 for t in trades if t['win'])
    wr=w/n*100; edge=wr-BE_WR; pnl=sum(t['pnl'] for t in trades)
    gp=sum(t['pnl'] for t in trades if t['pnl']>0)
    gl=abs(sum(t['pnl'] for t in trades if t['pnl']<0))
    pf=gp/gl if gl>0 else 999
    mcl=cl=0
    for t in trades:
        if not t['win']: cl+=1; mcl=max(mcl,cl)
        else: cl=0
    eq=[10000]
    for t in trades: eq.append(eq[-1]+t['pnl'])
    ea=np.array(eq); pk=np.maximum.accumulate(ea); mdd=((ea-pk)/pk*100).min()
    by_m=defaultdict(list)
    for t in trades: by_m[t['dt'].strftime('%Y-%m')].append(t)
    return {'n':n,'w':w,'wr':round(wr,1),'edge':round(edge,1),'pnl':round(pnl),'pf':round(pf,2),
            'mcl':mcl,'mdd':round(mdd,1),'monthly':by_m,'trades':trades,'eq':eq}

# ─── Main ───
def main():
    t0=time.time()
    print("="*120)
    print("  BINARY OPTIONS — LARGE SCALE ML BACKTEST (CHUNKED)")
    print(f"  8 pairs | 1-hour data | ~2.8 years | Payout {PAYOUT}% | Breakeven {BE_WR:.1f}%")
    print("="*120)

    download_all()

    # Test multiple expiry lengths (in hourly candles)
    expiries = {'1h':1, '2h':2, '3h':3, '4h':4}
    conf_levels = [0.50,0.55,0.58,0.60,0.63,0.65,0.70,0.75]

    grand = {}  # (expiry_label, conf) -> aggregated trades

    for exp_label, exp_candles in expiries.items():
        print(f"\n{'═'*120}")
        print(f"  EXPIRY: {exp_label} ({exp_candles} candle{'s' if exp_candles>1 else ''})")
        print(f"{'═'*120}")

        agg = {cl:[] for cl in conf_levels}

        for sym in PAIRS:
            name = PAIR_NAMES[sym]
            print(f"    Processing {name}...", end="", flush=True)
            pt = time.time()
            res = backtest_pair(sym, exp_candles, conf_levels)
            for cl in conf_levels:
                agg[cl].extend(res[cl])
            print(f" done ({time.time()-pt:.0f}s)")

        # Print results for this expiry
        print(f"\n  {'Conf%':>7} {'Trades':>8} {'Wins':>6} {'WR%':>7} {'Edge%':>7} {'P&L':>14} {'PF':>6} {'MDD%':>7} {'MCL':>5}")
        print(f"  {'─'*7} {'─'*8} {'─'*6} {'─'*7} {'─'*7} {'─'*14} {'─'*6} {'─'*7} {'─'*5}")

        for cl in conf_levels:
            r = stats(agg[cl])
            if not r:
                print(f"  {cl*100:>5.0f}%  {0:>7}   —"); continue
            mark = " 🏆" if r['edge']>5 and r['n']>=50 else (" ★" if r['edge']>0 and r['n']>=20 else "")
            print(f"  {cl*100:>5.0f}%  {r['n']:>7} {r['w']:>6} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+12,} {r['pf']:>5.2f} {r['mdd']:>6.1f}% {r['mcl']:>4}{mark}")
            grand[(exp_label, cl)] = r

    # ─── GRAND RANKING ───
    print(f"\n{'═'*120}")
    print(f"  GRAND RANKING — ALL EXPIRY × CONFIDENCE COMBOS (sorted by edge × volume)")
    print(f"{'═'*120}")
    scored = []
    for (el,cl),r in grand.items():
        if r and r['n']>=20:
            sc = r['edge']*min(r['n'],500)/500
            scored.append((el,cl,r,sc))
    scored.sort(key=lambda x:-x[3])

    print(f"  {'#':>3} {'Expiry':>7} {'Conf%':>7} {'Trades':>8} {'WR%':>7} {'Edge%':>7} {'P&L':>14} {'PF':>6} {'MDD%':>7} {'MCL':>5}")
    print(f"  {'─'*3} {'─'*7} {'─'*7} {'─'*8} {'─'*7} {'─'*7} {'─'*14} {'─'*6} {'─'*7} {'─'*5}")

    for i,(el,cl,r,sc) in enumerate(scored[:20],1):
        icon = "🏆" if i<=3 and r['edge']>0 else "  "
        print(f"  {icon}{i:>2} {el:>7} {cl*100:>5.0f}%  {r['n']:>7} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+12,} {r['pf']:>5.2f} {r['mdd']:>6.1f}% {r['mcl']:>4}")

    # ─── BEST STRATEGY DETAIL ───
    if scored and scored[0][3]>0:
        el,cl,r,_ = scored[0]
        print(f"\n{'═'*120}")
        print(f"  🏆 BEST STRATEGY")
        print(f"{'═'*120}")
        print(f"  Expiry:      {el}")
        print(f"  Confidence:  ≥{cl*100:.0f}%")
        print(f"  Win Rate:    {r['wr']}%")
        print(f"  Edge:        {r['edge']:+.1f}%")
        print(f"  Trades:      {r['n']} over ~2.8 years")
        print(f"  Net P&L:     ${r['pnl']:+,}")
        print(f"  PF:          {r['pf']}")
        print(f"  Max DD:      {r['mdd']}%")
        print(f"  Max Consec L:{r['mcl']}")

        # Monthly P&L
        print(f"\n  MONTHLY P&L:")
        print(f"  {'Month':<10} {'Tr':>5} {'Win':>5} {'WR%':>7} {'P&L':>12} {'CumPnL':>12}")
        cum=0; wm=0; tm=0
        for mo in sorted(r['monthly'].keys()):
            mt=r['monthly'][mo]; w=sum(1 for t in mt if t['win'])
            p=sum(t['pnl'] for t in mt); cum+=p; tm+=1
            if p>0: wm+=1
            print(f"  {mo:<10} {len(mt):>5} {w:>5} {w/len(mt)*100:>6.1f}% ${p:>+10,} ${cum:>+10,} {'✓' if p>0 else '✗'}")
        print(f"  Profitable months: {wm}/{tm} ({wm/tm*100:.0f}%)")

        # Money management
        trades=sorted(r['trades'],key=lambda t:t['dt'])
        days=(trades[-1]['dt']-trades[0]['dt']).days if len(trades)>1 else 1
        yrs=days/365.25
        print(f"\n  MONEY MANAGEMENT ($1,000 start, {r['n']} trades over {days} days)")
        print(f"  {'Risk%':>7} {'Final $':>12} {'Return':>10} {'MDD':>8} {'CAGR':>8}")
        for rk in [0.5,1,2,3,5]:
            cap=1000; pk=1000; md=0
            for t in trades:
                sz=cap*rk/100
                if t['win']: cap+=sz*PAYOUT/100
                else: cap-=sz
                if cap<=0: cap=0; break
                pk=max(pk,cap); md=max(md,(pk-cap)/pk*100)
            cagr=((cap/1000)**(1/yrs)-1)*100 if yrs>0 and cap>0 else 0
            print(f"  {rk:>5.1f}%  ${cap:>10,.2f}  {(cap/1000-1)*100:>+8.1f}%  {md:>6.1f}%  {cagr:>+6.1f}%")

        # Statistical significance
        n=r['n']; wr_dec=r['wr']/100
        se=math.sqrt(wr_dec*(1-wr_dec)/n)
        z=(wr_dec-BE_WR/100)/se if se>0 else 0
        pv=1-0.5*(1+math.erf(z/math.sqrt(2))) if z>0 else 1
        print(f"\n  STATISTICAL TEST:")
        print(f"  Z-score: {z:.2f} | p-value: {pv:.4f} | 95% CI: [{(wr_dec-1.96*se)*100:.1f}%, {(wr_dec+1.96*se)*100:.1f}%]")
        print(f"  {'✓ STATISTICALLY SIGNIFICANT' if pv<0.05 else '✗ NOT statistically significant (need more data or higher edge)'}")

    # Save
    rows=[]
    for (el,cl),r in grand.items():
        if r: rows.append({'expiry':el,'confidence':cl,'trades':r['n'],'wr':r['wr'],'edge':r['edge'],
                          'pnl':r['pnl'],'pf':r['pf'],'mdd':r['mdd'],'mcl':r['mcl']})
    pd.DataFrame(rows).to_csv(f"{OUT}/binary_largescale_results.csv",index=False)
    print(f"\n  Saved: binary_largescale_results.csv | Time: {time.time()-t0:.0f}s")
    print("="*120)

if __name__=="__main__":
    main()
