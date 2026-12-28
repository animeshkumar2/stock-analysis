#!/usr/bin/env python3
"""Ultra-fast multi-TF binary backtest. RF only, 15 features, vectorized."""
import warnings; warnings.filterwarnings("ignore")
import time, math, numpy as np, pandas as pd, yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

PAYOUT=80; STAKE=100; BE=100/(1+PAYOUT/100)

def dl(sym, interval, period):
    df=yf.download(sym,period=period,interval=interval,progress=False)
    if isinstance(df.columns,pd.MultiIndex): df.columns=df.columns.get_level_values(0)
    df=df.rename(columns=str.lower).dropna()
    return df

def feats(df):
    c=df['close'].astype(float); o=df['open'].astype(float)
    h=df['high'].astype(float); l=df['low'].astype(float)
    F=pd.DataFrame(index=df.index)
    d=c.diff(); g=d.where(d>0,0.); lo=(-d).where(d<0,0.)
    ag=g.ewm(alpha=1/14,min_periods=14).mean(); al=lo.ewm(alpha=1/14,min_periods=14).mean()
    F['rsi']=100-(100/(1+ag/al)); F['rsi_s']=F['rsi'].diff(3)
    m=c.rolling(20).mean(); sd=c.rolling(20).std(ddof=0)
    F['bb_pos']=(c-(m-2*sd))/((m+2*sd)-(m-2*sd))
    e8=c.ewm(span=8,adjust=False).mean(); e50=c.ewm(span=50,adjust=False).mean()
    F['ema']=(e8-e50)/c; F['px50']=(c-e50)/c
    ml=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    F['macd']=(ml-ml.ewm(span=9,adjust=False).mean())/c
    tr=pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1)
    at=tr.rolling(14).mean(); F['atr']=at/c
    F['bull']=(c>o).astype(float); F['intra']=(c-o)/at
    for p in [1,3,5,10]: F[f'r{p}']=c.pct_change(p)
    F['dhi']=(c-h.rolling(20).max())/c; F['dlo']=(c-l.rolling(20).min())/c
    F['hour']=df.index.hour
    return F

def run(df, exp):
    F=feats(df); tgt=(df['close'].shift(-exp)>df['close']).astype(int)
    v=F.notna().all(axis=1)&tgt.notna(); F=F[v]; tgt=tgt[v]
    n=len(F);
    if n<500: return None
    sp=int(n*0.5)
    sc=StandardScaler(); Xs=sc.fit_transform(F.iloc[:sp]); Xt=sc.transform(F.iloc[sp:])
    rf=RandomForestClassifier(n_estimators=80,max_depth=4,min_samples_leaf=30,random_state=42,n_jobs=-1)
    rf.fit(Xs,tgt.iloc[:sp].values)
    probs=rf.predict_proba(Xt)[:,1]
    return probs, tgt.iloc[sp:].values, F.index[sp:]

def score(probs, actuals, idx, confs, cd_sec):
    res={}
    for cl in confs:
        ts=[]; last=None
        for i in range(len(probs)):
            pu=probs[i]
            if pu>=cl: w=(actuals[i]==1)
            elif (1-pu)>=cl: w=(actuals[i]==0)
            else: continue
            dt=idx[i]
            if last and hasattr(dt,'timestamp') and hasattr(last,'timestamp'):
                if (dt-last).total_seconds()<cd_sec: continue
            elif last and i>0:
                if (idx[i]-idx[i-1]).total_seconds()*2<cd_sec: continue
            ts.append(w); last=dt
        if len(ts)<5: res[cl]=(0,0,0,0,0); continue
        n=len(ts); w=sum(ts); wr=w/n*100; edge=wr-BE
        pnl=w*STAKE*PAYOUT/100-(n-w)*STAKE
        gp=w*STAKE*PAYOUT/100; gl=(n-w)*STAKE
        pf=gp/gl if gl>0 else 999
        res[cl]=(n,w,round(wr,1),round(edge,1),round(pnl))
    return res

def main():
    t0=time.time()
    print("="*110)
    print("  BINARY OPTIONS — MULTI-TIMEFRAME QUICK BACKTEST")
    print(f"  Payout {PAYOUT}% | Breakeven {BE:.1f}% | RF(80 trees) | 15 features")
    print("="*110)

    configs=[
        ("5m","60d", [1,2,3,4,6], 300, "5-MIN"),
        ("15m","60d",[1,2,3,4], 900, "15-MIN"),
        ("1h","730d",[1,2,3], 3600, "1-HOUR"),
    ]
    pairs=["EURUSD=X","GBPUSD=X","USDJPY=X","AUDUSD=X"]
    pnames={"EURUSD=X":"EUR/USD","GBPUSD=X":"GBP/USD","USDJPY=X":"USD/JPY","AUDUSD=X":"AUD/USD"}
    confs=[0.50,0.55,0.58,0.60,0.63,0.65,0.70,0.75,0.80]

    all_rows=[]

    for interval,period,expiries,cd,tf_label in configs:
        print(f"\n{'═'*110}")
        print(f"  {tf_label} CANDLES (interval={interval}, {period} history)")
        print(f"{'═'*110}")

        # Download all pairs for this interval
        data={}
        for s in pairs:
            df=dl(s,interval,period); data[pnames[s]]=df
            print(f"    {pnames[s]}: {len(df)} candles",flush=True)

        for exp in expiries:
            if interval=="5m": em=exp*5
            elif interval=="15m": em=exp*15
            else: em=exp*60

            agg={cl:(0,0) for cl in confs}  # (total_n, total_wins)

            for s in pairs:
                nm=pnames[s]; t1=time.time()
                result=run(data[nm],exp)
                if result is None: continue
                probs,actuals,idx=result
                res=score(probs,actuals,idx,confs,cd)
                for cl in confs:
                    n,w,_,_,_=res[cl]
                    on,ow=agg[cl]; agg[cl]=(on+n,ow+w)

            # Print aggregated
            print(f"\n  Expiry {em}min ({exp} candles):")
            print(f"  {'Conf%':>7} {'Trades':>8} {'Wins':>6} {'WR%':>7} {'Edge%':>7} {'P&L':>12} {'PF':>6}")
            print(f"  {'─'*7} {'─'*8} {'─'*6} {'─'*7} {'─'*7} {'─'*12} {'─'*6}")

            for cl in confs:
                n,w=agg[cl]
                if n<5:
                    if cl in [0.50,0.55,0.60,0.65,0.70]: print(f"  {cl*100:>5.0f}%  {n:>7}   —")
                    continue
                wr=w/n*100; edge=wr-BE
                pnl=w*STAKE*PAYOUT/100-(n-w)*STAKE
                gp=w*STAKE*PAYOUT/100; gl=(n-w)*STAKE; pf=gp/gl if gl>0 else 999
                mark=" 🏆" if edge>5 and n>=20 else(" ★" if edge>0 and n>=10 else "")
                print(f"  {cl*100:>5.0f}%  {n:>7} {w:>6} {wr:>6.1f}% {edge:>+6.1f}% ${pnl:>+10,.0f} {pf:>5.2f}{mark}")
                all_rows.append({'tf':interval,'exp_min':em,'conf':cl,'n':n,'wr':round(wr,1),'edge':round(edge,1),'pnl':round(pnl),'pf':round(pf,2)})

    # GRAND RANKING
    print(f"\n{'═'*110}")
    print(f"  GRAND RANKING — ALL TIMEFRAMES (positive edge, ≥10 trades)")
    print(f"{'═'*110}")
    df_all=pd.DataFrame(all_rows)
    pos=df_all[(df_all['edge']>0)&(df_all['n']>=10)].copy()
    if len(pos)==0:
        print("  No positive edge combos found.")
    else:
        pos['sc']=pos['edge']*np.sqrt(np.minimum(pos['n'],500))/np.sqrt(500)
        pos=pos.sort_values('sc',ascending=False)
        print(f"  {'#':>3} {'TF':>5} {'Expiry':>8} {'Conf%':>7} {'Trades':>8} {'WR%':>7} {'Edge%':>7} {'P&L':>12} {'PF':>6}")
        print(f"  {'─'*3} {'─'*5} {'─'*8} {'─'*7} {'─'*8} {'─'*7} {'─'*7} {'─'*12} {'─'*6}")
        for i,(_,r) in enumerate(pos.head(20).iterrows(),1):
            ic="🏆" if i<=3 else "  "
            print(f"  {ic}{i:>2} {r['tf']:>5} {r['exp_min']:>5}min {r['conf']*100:>5.0f}%  {r['n']:>7} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+10,.0f} {r['pf']:>5.2f}")

    # Best per TF
    print(f"\n  BEST PER TIMEFRAME:")
    for tf in ['5m','15m','1h']:
        sub=df_all[(df_all['tf']==tf)&(df_all['n']>=10)].sort_values('edge',ascending=False)
        if sub.empty: print(f"  {tf:>5}: no data"); continue
        b=sub.iloc[0]
        status="✓ PROFITABLE" if b['edge']>0 else "✗ negative edge"
        print(f"  {tf:>5}: {b['exp_min']}min exp, ≥{b['conf']*100:.0f}% conf → {b['wr']}% WR, {b['edge']:+.1f}% edge, {b['n']} trades, ${b['pnl']:+,} P&L [{status}]")

    df_all.to_csv(f"{OUT}/binary_all_timeframes.csv",index=False)
    print(f"\n  Time: {time.time()-t0:.0f}s")
    print("="*110)

OUT="/Users/ANKUMAR2503/stock-analysis/openalgo_scanner"
if __name__=="__main__": main()
