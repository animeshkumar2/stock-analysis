#!/usr/bin/env python3
"""Backtest on server — exact deployed logic with API fallback."""
import sys, time, json, numpy as np, pandas as pd, sqlite3, duckdb, requests
from datetime import datetime, timedelta
from collections import defaultdict

HOST = "http://127.0.0.1:5000"
NORMAL_SIZE=20000;HC_SIZE=60000;MAX_POS=5;SL_PCT=-5.0;HOLD_DAYS=5
MOM_LOOKBACK=126;TOP_N=30;TOP_N_HIGH=10;MIN_AVG_VOL=200000;MIN_PRICE=10;MIN_VOLUME=100000
BB_PERIOD=20;BB_STD=1.5;FEES_PCT=0.00111;FIXED_FEES=20;INIT_CASH=100000
START="2026-10-27";END="2026-11-25"

sess = requests.Session()
csrf = json.loads(sess.get(f"{HOST}/auth/csrf-token").text)["csrf_token"]
sess.post(f"{HOST}/auth/login", data={"username":"Animesh","password":"Welcome@2027"}, headers={"X-CSRFToken":csrf})

conn = sqlite3.connect("/opt/openalgo/db/openalgo.db")
symbols = sorted([r[0] for r in conn.execute("SELECT DISTINCT symbol FROM symtoken WHERE exchange='NSE' AND instrumenttype='EQ'").fetchall()])
conn.close()
print(f"{len(symbols)} NSE equities", flush=True)

from openalgo import ta
ddb = duckdb.connect("/opt/openalgo/db/historify.duckdb", read_only=True)

def get_history(symbol, days_back=300):
    end_dt = datetime.now(); start_dt = end_dt - timedelta(days=days_back)
    start_ts = int(start_dt.timestamp()); end_ts = int(end_dt.timestamp())
    try:
        rows = ddb.execute("SELECT timestamp,open,high,low,close,volume FROM market_data WHERE symbol=? AND exchange='NSE' AND interval='D' AND timestamp>=? AND timestamp<=? ORDER BY timestamp", [symbol,start_ts,end_ts]).fetchdf()
        if len(rows) >= 30:
            rows["date"] = pd.to_datetime(rows["timestamp"], unit="s")
            df = rows.set_index("date")[["open","high","low","close","volume"]].sort_index()
            for c in ["open","high","low","close"]: df[c]=df[c].astype(float)
            df["volume"]=df["volume"].astype(int)
            return df
    except: pass
    try:
        csrf2 = json.loads(sess.get(f"{HOST}/auth/csrf-token").text)["csrf_token"]
        r = sess.post(f"{HOST}/api/v1/history", json={"symbol":symbol,"exchange":"NSE","interval":"D","start_date":start_dt.strftime("%Y-%m-%d"),"end_date":end_dt.strftime("%Y-%m-%d")}, headers={"X-CSRFToken":csrf2})
        data = r.json()
        if data.get("status")=="success" and data.get("data"):
            df = pd.DataFrame(data["data"])
            df["date"] = pd.to_datetime(df["timestamp"], unit="s")
            df = df.set_index("date")[["open","high","low","close","volume"]].sort_index()
            for c in ["open","high","low","close"]: df[c]=df[c].astype(float)
            df["volume"]=df["volume"].astype(int)
            if len(df) >= 30: return df
    except: pass
    return None

print("Loading data (DuckDB + API fallback)...", flush=True)
t0=time.time(); daily={}; n=0
for sym in symbols:
    df = get_history(sym, days_back=200)
    if df is None or len(df) < MOM_LOOKBACK+10: continue
    daily[sym]=df; n+=1
    if n%100==0: print(f"  [{n}] {len(daily)} loaded...", flush=True)
print(f"  Loaded {len(daily)} stocks ({time.time()-t0:.0f}s)")

daily_bb={}
for sym,df in daily.items():
    ma=df["close"].rolling(BB_PERIOD).mean(); std=df["close"].rolling(BB_PERIOD).std(ddof=0)
    daily_bb[sym]=ma+BB_STD*std

ref=daily.get("RELIANCE",list(daily.values())[0])
dates=ref.index[(ref.index>=START)&(ref.index<=END)]
capital=INIT_CASH;positions=[];trades=[];skipped=0;last_refresh=None;top30=[];top10=set()

def count_td(e,c):
    d=e+timedelta(days=1);td=0
    while d<=c:
        if d.weekday()<5:td+=1
        d+=timedelta(days=1)
    return td

for date in dates:
    ds=date.strftime("%Y-%m-%d")
    if ds!=last_refresh:
        last_refresh=ds;scores=[]
        for sym,df in daily.items():
            if date not in df.index:continue
            loc=df.index.get_loc(date)
            if loc<MOM_LOOKBACK:continue
            p=float(df["close"].iloc[loc]);pp=float(df["close"].iloc[loc-MOM_LOOKBACK])
            av=df["volume"].iloc[max(0,loc-20):loc].mean()
            if pp>0 and p>=MIN_PRICE and av>=MIN_AVG_VOL:scores.append((sym,(p/pp-1)*100))
        scores.sort(key=lambda x:-x[1])
        top30=[s for s,_ in scores[:TOP_N]];top10=set(s for s,_ in scores[:TOP_N_HIGH])
    for pos in positions[:]:
        df=daily[pos["s"]];
        if date not in df.index:continue
        loc=df.index.get_loc(date);sl=pos["e"]*(1+SL_PCT/100)
        td=count_td(datetime.strptime(pos["d"],"%Y-%m-%d"),datetime.strptime(ds,"%Y-%m-%d"))
        exited=False
        if float(df["low"].iloc[loc])<=sl:ep=sl;reason="SL_HIT";exited=True
        elif td>=HOLD_DAYS:ep=float(df["close"].iloc[loc]);reason="TIME_EXIT";exited=True
        if exited:
            ec=pos["e"]*FEES_PCT+FIXED_FEES;xc=ep*FEES_PCT+FIXED_FEES;pnl=pos["q"]*(ep-pos["e"])-ec-xc
            trades.append({"entry_date":pos["d"],"exit_date":ds,"symbol":pos["s"],"entry_price":pos["e"],
                "exit_price":round(ep,2),"qty":pos["q"],"invested":pos["i"],"tier":"NORMAL",
                "pnl_pct":round((ep-pos["e"])/pos["e"]*100,2),"pnl_rs":round(pnl),"days_held":td,"exit_reason":reason})
            capital+=pos["q"]*ep-xc;positions.remove(pos)
    if len(positions)>=MAX_POS:continue
    held={p["s"] for p in positions}
    for sym in top30:
        if sym in held or len(positions)>=MAX_POS:continue
        df=daily.get(sym);
        if df is None or date not in df.index:continue
        loc=df.index.get_loc(date)
        if loc<BB_PERIOD+2:continue
        bb_s=daily_bb.get(sym);
        if bb_s is None:continue
        bb_t=float(bb_s.iloc[loc]);bb_p=float(bb_s.iloc[loc-1])
        if np.isnan(bb_t) or np.isnan(bb_p):continue
        cl_t=float(df["close"].iloc[loc]);cl_p=float(df["close"].iloc[loc-1])
        vol=int(df["volume"].iloc[loc])
        if vol<MIN_VOLUME or cl_p>bb_p or cl_t<=bb_t:continue
        qty=max(1,int(NORMAL_SIZE/cl_t));cost=qty*cl_t+cl_t*FEES_PCT+FIXED_FEES
        if cost>capital:skipped+=1;continue
        capital-=cost
        positions.append({"s":sym,"e":round(cl_t,2),"q":qty,"i":round(qty*cl_t,2),"d":ds})
for pos in positions[:]:
    df=daily[pos["s"]];ep=float(df["close"].iloc[-1])
    td=count_td(datetime.strptime(pos["d"],"%Y-%m-%d"),df.index[-1].to_pydatetime().replace(tzinfo=None))
    ec=pos["e"]*FEES_PCT+FIXED_FEES;xc=ep*FEES_PCT+FIXED_FEES;pnl=pos["q"]*(ep-pos["e"])-ec-xc
    trades.append({"entry_date":pos["d"],"exit_date":df.index[-1].strftime("%Y-%m-%d"),"symbol":pos["s"],
        "entry_price":pos["e"],"exit_price":round(ep,2),"qty":pos["q"],"invested":pos["i"],"tier":"NORMAL",
        "pnl_pct":round((ep-pos["e"])/pos["e"]*100,2),"pnl_rs":round(pnl),"days_held":td,"exit_reason":"STILL_OPEN"})
    capital+=pos["q"]*ep-xc

ddb.close()
closed=[t for t in trades if t["exit_reason"]!="STILL_OPEN"]
still_open=[t for t in trades if t["exit_reason"]=="STILL_OPEN"]
print(f"\nBACKTEST (Oct 27-Nov 25, server DuckDB+API, {len(daily)} stocks):")
print("="*110)
for i,t in enumerate(trades,1):
    icon="+" if t["pnl_rs"]>0 else "-"
    so=" *OPEN*" if t["exit_reason"]=="STILL_OPEN" else ""
    print(f"  {i:>2} {icon} {t['symbol']:14s} {t['entry_date']} Rs{t['entry_price']:>8.2f} -> {t['exit_date']} Rs{t['exit_price']:>8.2f} {t['pnl_pct']:>+6.1f}% Rs{t['pnl_rs']:>+8,} {t['exit_reason']}{so}")
print(f"\nClosed: {len(closed)} Rs{sum(t['pnl_rs'] for t in closed):+,} | Open: {len(still_open)} | Total: Rs{sum(t['pnl_rs'] for t in trades):+,}")
print(f"Stocks: {len(daily)} | Time: {time.time()-t0:.0f}s")
paper_syms=set(["UNITEDPOLY","KRISHANA","AAATECH","KESORAMIND","MBAPL","DIACABS","ARIS","MGEL","KOPRAN","ESAFSFB","AARTIPHARM","SIGACHI"])
bt_syms=set(t["symbol"] for t in trades)
print(f"\nPaper stocks in backtest: {paper_syms & bt_syms}")
print(f"Paper stocks NOT in backtest: {paper_syms - bt_syms}")
