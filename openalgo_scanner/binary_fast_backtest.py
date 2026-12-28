#!/usr/bin/env python3
"""
Binary Options Fast Large-Scale Backtest
========================================
SPEED FIX: Train once per pair (not rolling), use RandomForest (parallel),
20 features (not 60), vectorized prediction (not row-by-row).

8 pairs × 1H data × 4 expiries. Should run in ~2-3 minutes total.
"""
import warnings; warnings.filterwarnings("ignore")
import time, math, os
from collections import defaultdict
import numpy as np, pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

OUT = "/Users/ANKUMAR2503/stock-analysis/openalgo_scanner"
CACHE = f"{OUT}/fx_cache"; os.makedirs(CACHE, exist_ok=True)

SYMS = ["EURUSD=X","GBPUSD=X","USDJPY=X","AUDUSD=X","USDCHF=X","NZDUSD=X","USDCAD=X","EURJPY=X"]
NAMES = {"EURUSD=X":"EUR/USD","GBPUSD=X":"GBP/USD","USDJPY=X":"USD/JPY","AUDUSD=X":"AUD/USD",
         "USDCHF=X":"USD/CHF","NZDUSD=X":"NZD/USD","USDCAD=X":"USD/CAD","EURJPY=X":"EUR/JPY"}
PAYOUT=80; STAKE=100; BE=100/(1+PAYOUT/100)

def download():
    print("  Downloading data...")
    for s in SYMS:
        p=f"{CACHE}/{s.replace('=','_')}.csv"
        if os.path.exists(p):
            print(f"    {NAMES[s]}: cached"); continue
        df=yf.download(s,period="730d",interval="1h",progress=False)
        if isinstance(df.columns,pd.MultiIndex): df.columns=df.columns.get_level_values(0)
        df=df.rename(columns=str.lower).dropna()
        if df.index.tz: df.index=df.index.tz_convert('UTC')
        else: df.index=df.index.tz_localize('UTC')
        df.to_csv(p); print(f"    {NAMES[s]}: {len(df)} candles")

def load(s):
    df=pd.read_csv(f"{CACHE}/{s.replace('=','_')}.csv",index_col=0,parse_dates=True)
    if df.index.tz is None: df.index=df.index.tz_localize('UTC')
    return df

def feats(df):
    """20 high-impact features only — speed over quantity."""
    c=df['close'].astype(float); h=df['high'].astype(float)
    l=df['low'].astype(float); o=df['open'].astype(float)
    F=pd.DataFrame(index=df.index)
    # RSI
    d=c.diff(); g=d.where(d>0,0.); lo=(-d).where(d<0,0.)
    ag=g.ewm(alpha=1/14,min_periods=14).mean(); al=lo.ewm(alpha=1/14,min_periods=14).mean()
    F['rsi']=100-(100/(1+ag/al)); F['rsi_s']=F['rsi'].diff(3)
    # BB
    m=c.rolling(20).mean(); sd=c.rolling(20).std(ddof=0)
    F['bb_pos']=(c-(m-2*sd))/((m+2*sd)-(m-2*sd))
    F['bb_w']=(4*sd)/m
    # EMA
    e8=c.ewm(span=8,adjust=False).mean(); e50=c.ewm(span=50,adjust=False).mean()
    F['ema8_50']=(e8-e50)/c; F['px_e50']=(c-e50)/c
    # MACD hist
    ml=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    sl=ml.ewm(span=9,adjust=False).mean()
    F['macd_h']=(ml-sl)/c
    # ATR
    tr=pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1)
    at=tr.rolling(14).mean()
    F['atr']=at/c; F['vol']=at.rolling(50).rank(pct=True)
    # Candle
    F['bull']=(c>o).astype(float); F['intra']=(c-o)/at
    # Returns
    F['r1']=c.pct_change(1); F['r3']=c.pct_change(3); F['r5']=c.pct_change(5); F['r10']=c.pct_change(10)
    # S/R
    F['dhi']=(c-h.rolling(20).max())/c; F['dlo']=(c-l.rolling(20).min())/c
    # Time
    F['hour']=df.index.hour; F['overlap']=((df.index.hour>=12)&(df.index.hour<16)).astype(float)
    return F

def run_pair(sym, expiry):
    """Train on first 50%, predict on last 50% — vectorized."""
    df=load(sym); F=feats(df)
    tgt=(df['close'].shift(-expiry)>df['close']).astype(int)
    v=F.notna().all(axis=1)&tgt.notna(); F=F[v]; tgt=tgt[v]; df=df[v]
    n=len(F); split=int(n*0.5)
    Xtr,ytr=F.iloc[:split],tgt.iloc[:split]
    Xte,yte=F.iloc[split:],tgt.iloc[split:]
    # Train
    sc=StandardScaler(); Xtr_s=sc.fit_transform(Xtr); Xte_s=sc.transform(Xte)
    rf=RandomForestClassifier(n_estimators=100,max_depth=5,min_samples_leaf=30,random_state=42,n_jobs=-1)
    rf.fit(Xtr_s,ytr)
    # Predict ALL test at once (vectorized, fast)
    probs=rf.predict_proba(Xte_s)[:,1]
    return probs, yte.values, Xte.index, df.iloc[split:]

def make_trades(probs, actuals, idx, conf_levels):
    """Build trade lists per confidence level with cooldown."""
    results={cl:[] for cl in conf_levels}
    for cl in conf_levels:
        last_dt=None
        for i in range(len(probs)):
            pu=probs[i]
            if pu>=cl: d='CALL'; cn=pu; w=(actuals[i]==1)
            elif (1-pu)>=cl: d='PUT'; cn=1-pu; w=(actuals[i]==0)
            else: continue
            dt=idx[i]
            if last_dt and (dt-last_dt).total_seconds()<7200: continue  # 2h cooldown
            results[cl].append({'dt':dt,'dir':d,'conf':cn,'win':w,
                               'pnl':STAKE*PAYOUT/100 if w else -STAKE})
            last_dt=dt
    return results

def analyze(trades):
    if not trades: return None
    n=len(trades); w=sum(1 for t in trades if t['win'])
    wr=w/n*100; edge=wr-BE; pnl=sum(t['pnl'] for t in trades)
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
    return {'n':n,'w':w,'wr':round(wr,1),'edge':round(edge,1),'pnl':round(pnl),
            'pf':round(pf,2),'mcl':mcl,'mdd':round(mdd,1),'monthly':by_m,'trades':trades}

def main():
    t0=time.time()
    print("="*120)
    print("  BINARY OPTIONS — FAST LARGE-SCALE ML BACKTEST")
    print(f"  8 pairs | 1H data | ~2.8 years | Train 50% → Test 50% | Payout {PAYOUT}% | BE {BE:.1f}%")
    print("="*120)
    download()

    expiries={'1h':1,'2h':2,'3h':3,'4h':4}
    confs=[0.50,0.52,0.55,0.58,0.60,0.63,0.65,0.70,0.75,0.80]
    grand={}

    for elabel,ecandles in expiries.items():
        print(f"\n{'═'*120}")
        print(f"  EXPIRY: {elabel}")
        print(f"{'═'*120}")
        agg={cl:[] for cl in confs}
        for sym in SYMS:
            nm=NAMES[sym]; t1=time.time()
            probs,actuals,idx,_=run_pair(sym,ecandles)
            res=make_trades(probs,actuals,idx,confs)
            for cl in confs: agg[cl].extend(res[cl])
            # Quick stats at 65%
            r65=analyze(res[0.65])
            wr65=f"{r65['wr']}%" if r65 else "—"
            n65=r65['n'] if r65 else 0
            print(f"    {nm:<10} raw_acc={sum(actuals==(probs>0.5).astype(int))/len(actuals)*100:.1f}%  @65%: {n65} trades, WR={wr65}  ({time.time()-t1:.1f}s)")

        print(f"\n  {'Conf%':>7} {'Trades':>8} {'Wins':>6} {'WR%':>7} {'Edge%':>7} {'P&L':>14} {'PF':>6} {'MDD%':>7} {'MCL':>5}")
        print(f"  {'─'*7} {'─'*8} {'─'*6} {'─'*7} {'─'*7} {'─'*14} {'─'*6} {'─'*7} {'─'*5}")
        for cl in confs:
            r=analyze(agg[cl])
            if not r: print(f"  {cl*100:>5.0f}%  {0:>7}   —"); continue
            mark=" 🏆" if r['edge']>5 and r['n']>=50 else(" ★" if r['edge']>0 and r['n']>=20 else "")
            print(f"  {cl*100:>5.0f}%  {r['n']:>7} {r['w']:>6} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+12,} {r['pf']:>5.2f} {r['mdd']:>6.1f}% {r['mcl']:>4}{mark}")
            grand[(elabel,cl)]=r

    # GRAND RANKING
    print(f"\n{'═'*120}")
    print(f"  GRAND RANKING (top 15, sorted by edge × sqrt(trades))")
    print(f"{'═'*120}")
    scored=[]
    for (el,cl),r in grand.items():
        if r and r['n']>=20:
            scored.append((el,cl,r, r['edge']*math.sqrt(min(r['n'],1000))/math.sqrt(1000)))
    scored.sort(key=lambda x:-x[3])

    print(f"  {'#':>3} {'Expiry':>7} {'Conf%':>7} {'Trades':>8} {'WR%':>7} {'Edge%':>7} {'P&L':>14} {'PF':>6} {'MDD%':>7}")
    print(f"  {'─'*3} {'─'*7} {'─'*7} {'─'*8} {'─'*7} {'─'*7} {'─'*14} {'─'*6} {'─'*7}")
    for i,(el,cl,r,_) in enumerate(scored[:15],1):
        ic="🏆" if i<=3 and r['edge']>0 else "  "
        print(f"  {ic}{i:>2} {el:>7} {cl*100:>5.0f}%  {r['n']:>7} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+12,} {r['pf']:>5.2f} {r['mdd']:>6.1f}%")

    # BEST STRATEGY DETAIL
    if scored and scored[0][3]>0:
        el,cl,r,_=scored[0]
        trades=sorted(r['trades'],key=lambda t:t['dt'])
        days=(trades[-1]['dt']-trades[0]['dt']).days if len(trades)>1 else 1
        yrs=days/365.25

        print(f"\n{'═'*120}")
        print(f"  🏆 BEST STRATEGY: {el} expiry, ≥{cl*100:.0f}% confidence")
        print(f"{'═'*120}")
        print(f"  Win Rate:    {r['wr']}% | Edge: {r['edge']:+.1f}% | Trades: {r['n']} | PF: {r['pf']} | MDD: {r['mdd']}%")
        print(f"  Period:      {trades[0]['dt'].date()} → {trades[-1]['dt'].date()} ({days} days)")
        print(f"  Net P&L:     ${r['pnl']:+,} (at $100/trade)")

        # Monthly
        print(f"\n  {'Month':<10} {'Tr':>5} {'W':>4} {'WR%':>7} {'P&L':>12} {'Cum':>12}")
        cum=0; wm=0; tm=0
        for mo in sorted(r['monthly'].keys()):
            mt=r['monthly'][mo]; w=sum(1 for t in mt if t['win'])
            p=sum(t['pnl'] for t in mt); cum+=p; tm+=1
            if p>0: wm+=1
            print(f"  {mo:<10} {len(mt):>5} {w:>4} {w/len(mt)*100:>6.1f}% ${p:>+10,} ${cum:>+10,} {'✓' if p>0 else '✗'}")
        print(f"  Win months: {wm}/{tm} ({wm/tm*100:.0f}%)")

        # Money mgmt
        print(f"\n  MONEY MANAGEMENT ($1,000 start)")
        print(f"  {'Risk%':>7} {'Final$':>12} {'Return':>10} {'MDD':>8} {'CAGR':>8}")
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

        # Stat test
        n=r['n']; wr_d=r['wr']/100
        se=math.sqrt(wr_d*(1-wr_d)/n)
        z=(wr_d-BE/100)/se if se>0 else 0
        pv=1-0.5*(1+math.erf(z/math.sqrt(2))) if z>0 else 1
        print(f"\n  STAT TEST: Z={z:.2f} | p={pv:.4f} | 95%CI=[{(wr_d-1.96*se)*100:.1f}%,{(wr_d+1.96*se)*100:.1f}%]")
        print(f"  {'✓ SIGNIFICANT (p<0.05)' if pv<0.05 else '✗ NOT significant'}")

    # Save
    rows=[]
    for (el,cl),r in grand.items():
        if r: rows.append({'expiry':el,'conf':cl,'trades':r['n'],'wr':r['wr'],'edge':r['edge'],
                          'pnl':r['pnl'],'pf':r['pf'],'mdd':r['mdd'],'mcl':r['mcl']})
    pd.DataFrame(rows).to_csv(f"{OUT}/binary_largescale_results.csv",index=False)
    if scored and scored[0][3]>0:
        pd.DataFrame(scored[0][2]['trades']).to_csv(f"{OUT}/binary_largescale_best_trades.csv",index=False)
    print(f"\n  Total time: {time.time()-t0:.0f}s")
    print("="*120)

if __name__=="__main__": main()
