"""
BTST Momentum + BB — Two Entry Modes Compared
=================================================================
Exact replica of deployed strategy with TWO entry approaches:

MODE A (INTRADAY): What the deployed strategy does
  - Yesterday close < BB threshold
  - Today's HIGH >= BB threshold → ENTRY at BB level (limit order)
  - Many false breakouts (high touches BB but close falls back)

MODE B (CLOSE CONFIRMED): Alternative approach
  - Yesterday close < BB threshold  
  - Today's CLOSE > BB threshold → confirmed breakout
  - ENTRY at today's CLOSE price (scanner catches at 3:25 PM)
  - Fewer false breakouts, but higher entry price

Both use SAME: momentum ranking, sizing tiers, SL, hold period, fees
"""
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from openalgo import api, ta

API_KEY = os.environ.get("OPENALGO_API_KEY", "")
HOST = "http://127.0.0.1:5000"
EXCHANGE = "NSE"

INIT_CASH = 100_000
NORMAL_SIZE = 20_000
HIGH_CONV_SIZE = 60_000
MAX_POSITIONS = 5
SL_PCT = -5.0
HOLD_DAYS = 5

MOM_LOOKBACK = 126
TOP_N = 30
TOP_N_HIGH = 10
MIN_AVG_VOL = 200_000
MIN_PRICE = 10
MIN_VOLUME = 100_000

BB_PERIOD = 20
BB_STD = 1.5

FEES_PCT = 0.00111
FIXED_FEES = 20

START = "2026-01-01"
END = "2026-10-16"

OUTPUT = Path("/Users/ANKUMAR2503/stock-analysis/openalgo_scanner")
client = api(api_key=API_KEY, host=HOST)


def load_data():
    instruments = client.instruments(exchange=EXCHANGE)
    equities = instruments[instruments["lotsize"] == 1]
    symbols = sorted([s for s in equities["symbol"].tolist() if not s[0].isdigit() and "-" not in s])

    daily, weekly = {}, {}
    n = 0
    for sym in symbols:
        try:
            d = client.history(symbol=sym, exchange=EXCHANGE, interval="D",
                               start_date="2023-01-01", end_date="2026-10-17", source="db")
            if isinstance(d, pd.DataFrame) and not d.empty and len(d) >= MOM_LOOKBACK + 30:
                d.index = pd.to_datetime(d.index)
                if d.index.tz: d.index = d.index.tz_convert(None)
                d = d.sort_index()
                for c in ["open","high","low","close"]: d[c] = d[c].astype(float)
                d["volume"] = d["volume"].astype(int)
                daily[sym] = d

                w = client.history(symbol=sym, exchange=EXCHANGE, interval="W",
                                   start_date="2023-01-01", end_date="2026-10-17", source="db")
                if isinstance(w, pd.DataFrame) and not w.empty and len(w) >= BB_PERIOD + 2:
                    w.index = pd.to_datetime(w.index)
                    if w.index.tz: w.index = w.index.tz_convert(None)
                    w = w.sort_index()
                    w["close"] = w["close"].astype(float)
                    weekly[sym] = w
                n += 1
        except: pass
        if n % 200 == 0 and n > 0: print(f"  [{n}]...", flush=True)

    print(f"  Loaded {len(daily)} daily, {len(weekly)} weekly")
    return daily, weekly


def weekly_bb_cross(wdf, as_of):
    if wdf is None or len(wdf) < BB_PERIOD + 2: return False
    w = wdf[wdf.index <= as_of]
    if len(w) < BB_PERIOD + 2: return False
    u, _, _ = ta.bbands(w["close"], period=BB_PERIOD, std_dev=BB_STD)
    if u is None or len(u) < 2: return False
    if np.isnan(float(u.iloc[-1])) or np.isnan(float(u.iloc[-2])): return False
    return float(w["close"].iloc[-1]) > float(u.iloc[-1]) and float(w["close"].iloc[-2]) <= float(u.iloc[-2])


def run_mode(daily, weekly, mode):
    """Run backtest in MODE A (intraday) or MODE B (close confirmed)."""
    ref = daily.get("RELIANCE", list(daily.values())[0])
    dates = ref.index[(ref.index >= START) & (ref.index <= END)]

    capital = INIT_CASH
    positions = []
    trades = []
    skipped = 0
    last_month = None
    top30 = set()
    top10 = set()

    for date in dates:
        ds = date.strftime("%Y-%m-%d")
        month = ds[:7]

        # Monthly ranking refresh
        if month != last_month:
            last_month = month
            scores = []
            for sym, df in daily.items():
                if date not in df.index: continue
                loc = df.index.get_loc(date)
                if loc < MOM_LOOKBACK: continue
                p = float(df["close"].iloc[loc])
                pp = float(df["close"].iloc[loc - MOM_LOOKBACK])
                av = df["volume"].iloc[max(0,loc-20):loc].mean()
                if pp > 0 and p >= MIN_PRICE and av >= MIN_AVG_VOL:
                    scores.append((sym, (p/pp - 1)*100))
            scores.sort(key=lambda x: -x[1])
            top30 = [s for s, _ in scores[:TOP_N]]  # sorted list, highest momentum first (matches deployed strategy)
            top10 = set(s for s, _ in scores[:TOP_N_HIGH])

        # Check exits
        for pos in positions[:]:
            df = daily[pos["sym"]]
            if date not in df.index: continue
            loc = df.index.get_loc(date)
            td = loc - pos["iloc"]
            sl = pos["entry"] * (1 + SL_PCT/100)

            exited = False
            if float(df["low"].iloc[loc]) <= sl:
                ep = sl; reason = "SL_HIT"; exited = True
            elif td >= HOLD_DAYS:
                ep = float(df["close"].iloc[loc]); reason = "TIME_EXIT"; exited = True

            if exited:
                ec = pos["entry"]*FEES_PCT+FIXED_FEES
                xc = ep*FEES_PCT+FIXED_FEES
                pnl = pos["qty"]*(ep - pos["entry"]) - ec - xc
                trades.append({
                    "entry_date": pos["edate"], "exit_date": ds, "symbol": pos["sym"],
                    "entry_price": pos["entry"], "exit_price": round(ep,2),
                    "qty": pos["qty"], "invested": pos["invested"], "tier": pos["tier"],
                    "pnl_pct": round((ep-pos["entry"])/pos["entry"]*100, 2),
                    "pnl_rs": round(pnl), "days_held": td, "exit_reason": reason,
                    "fees": round(ec+xc, 2),
                })
                capital += pos["qty"]*ep - xc
                positions.remove(pos)

        # New entries
        if len(positions) >= MAX_POSITIONS: continue
        held = {p["sym"] for p in positions}

        for sym in top30:
            if sym in held or len(positions) >= MAX_POSITIONS: continue
            df = daily.get(sym)
            if df is None or date not in df.index: continue
            loc = df.index.get_loc(date)
            if loc < BB_PERIOD + 2: continue

            close = df["close"].astype(float)
            u, _, _ = ta.bbands(close.iloc[:loc+1], period=BB_PERIOD, std_dev=BB_STD)
            if u is None or len(u) < 2: continue
            if np.isnan(float(u.iloc[-1])) or np.isnan(float(u.iloc[-2])): continue

            bb_today = float(u.iloc[-1])
            bb_prev = float(u.iloc[-2])
            cl_prev = float(close.iloc[loc-1])
            cl_today = float(close.iloc[loc])
            hi_today = float(df["high"].iloc[loc])
            vol = int(df["volume"].iloc[loc])

            if vol < MIN_VOLUME: continue
            if cl_prev > bb_prev: continue  # Yesterday already above BB

            if mode == "A":
                # INTRADAY: high touched BB → entry at BB level
                if hi_today < bb_today: continue
                entry_price = bb_today
            else:
                # CLOSE CONFIRMED: close > BB → entry at close price
                if cl_today <= bb_today: continue
                entry_price = cl_today

            # Tier
            is_top10 = sym in top10
            wk = weekly_bb_cross(weekly.get(sym), date) if is_top10 else False
            hc = is_top10 and wk
            size = HIGH_CONV_SIZE if hc else NORMAL_SIZE
            tier = "TOP10+W" if hc else "NORMAL"

            qty = max(1, int(size / entry_price))
            cost = qty * entry_price + entry_price*FEES_PCT + FIXED_FEES
            if cost > capital:
                skipped += 1; continue

            capital -= cost
            positions.append({
                "sym": sym, "entry": round(entry_price,2), "qty": qty,
                "invested": round(qty*entry_price,2), "edate": ds,
                "iloc": loc, "tier": tier,
            })

    # Close remaining
    for pos in positions[:]:
        df = daily[pos["sym"]]
        ep = float(df["close"].iloc[-1])
        td = len(df)-1 - pos["iloc"]
        ec = pos["entry"]*FEES_PCT+FIXED_FEES; xc = ep*FEES_PCT+FIXED_FEES
        pnl = pos["qty"]*(ep-pos["entry"]) - ec - xc
        trades.append({
            "entry_date": pos["edate"], "exit_date": df.index[-1].strftime("%Y-%m-%d"),
            "symbol": pos["sym"], "entry_price": pos["entry"], "exit_price": round(ep,2),
            "qty": pos["qty"], "invested": pos["invested"], "tier": pos["tier"],
            "pnl_pct": round((ep-pos["entry"])/pos["entry"]*100, 2),
            "pnl_rs": round(pnl), "days_held": td, "exit_reason": "STILL_OPEN",
            "fees": round(ec+xc, 2),
        })
        capital += pos["qty"]*ep - xc

    return trades, skipped, capital


def report(mode_name, trades, skipped, final_cap):
    closed = [t for t in trades if t["exit_reason"] != "STILL_OPEN"]
    if not closed: print(f"  {mode_name}: No trades"); return

    wins = [t for t in closed if t["pnl_pct"] > 0]
    losses = [t for t in closed if t["pnl_pct"] <= 0]
    sl = [t for t in closed if t["exit_reason"] == "SL_HIT"]
    hc = [t for t in closed if t["tier"] == "TOP10+W"]
    norm = [t for t in closed if t["tier"] == "NORMAL"]
    total_pnl = sum(t["pnl_rs"] for t in closed)
    total_fees = sum(t["fees"] for t in closed)
    wr = len(wins)/len(closed)*100
    avg = np.mean([t["pnl_pct"] for t in closed])
    pf = abs(sum(t["pnl_rs"] for t in wins))/abs(sum(t["pnl_rs"] for t in losses)) if losses and sum(t["pnl_rs"] for t in losses)!=0 else 999

    cum = np.cumsum([t["pnl_rs"] for t in closed])
    eq = INIT_CASH + cum
    dd = ((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq) * 100).min()

    print(f"\n  {'═'*75}")
    print(f"  {mode_name}")
    print(f"  {'═'*75}")
    print(f"  Trades: {len(closed)} | Wins: {len(wins)} ({wr:.1f}%) | SL: {len(sl)} ({len(sl)/len(closed)*100:.0f}%)")
    print(f"  Avg: {avg:+.2f}% | PF: {pf:.2f} | MaxDD: {dd:.2f}%")
    print(f"  Normal: {len(norm)} trades | HC: {len(hc)} trades")
    print(f"  Fees: ₹{total_fees:,.0f} | P&L: ₹{total_pnl:+,} | Return: {(final_cap/INIT_CASH-1)*100:+.2f}%")
    print(f"  ₹{INIT_CASH:,} → ₹{final_cap:,.0f}")

    by_month = defaultdict(list)
    for t in closed: by_month[t["entry_date"][:7]].append(t)
    print(f"\n  {'Month':<10} {'Tr':<5} {'N':<4} {'HC':<4} {'WR%':<8} {'P&L':<14} {'Capital'}")
    cap = INIT_CASH
    for m in sorted(by_month):
        mt = by_month[m]
        w = len([t for t in mt if t["pnl_pct"]>0])
        n = len([t for t in mt if t["tier"]=="NORMAL"])
        h = len([t for t in mt if t["tier"]=="TOP10+W"])
        p = sum(t["pnl_rs"] for t in mt); cap += p
        print(f"  {m:<10} {len(mt):<5} {n:<4} {h:<4} {w/len(mt)*100:>5.1f}%  ₹{p:>+12,} ₹{cap:>10,} {'✓' if p>0 else '✗'}")

    # Save
    tag = "intraday" if "INTRADAY" in mode_name else "close_confirmed"
    path = OUTPUT / f"backtest_{tag}.csv"
    pd.DataFrame(trades).to_csv(path, index=False)
    print(f"  Saved: {path}")


def main():
    print("="*80)
    print("  BTST MOMENTUM + BB — TWO ENTRY MODES COMPARED")
    print("  Same strategy, same stocks, same sizing — different entry trigger")
    print("="*80)

    t0 = time.time()
    print("\n  Loading data...", flush=True)
    daily, weekly = load_data()

    print("\n  Running MODE A: INTRADAY (high touches BB → buy at BB)...", flush=True)
    ta_trades, ta_skip, ta_cap = run_mode(daily, weekly, "A")

    print("  Running MODE B: CLOSE CONFIRMED (close > BB → buy at close)...", flush=True)
    tb_trades, tb_skip, tb_cap = run_mode(daily, weekly, "B")

    report("MODE A: INTRADAY — Entry at BB level when high touches it", ta_trades, ta_skip, ta_cap)
    report("MODE B: CLOSE CONFIRMED — Entry at close price after confirmed breakout", tb_trades, tb_skip, tb_cap)

    # Side by side
    ca = [t for t in ta_trades if t["exit_reason"]!="STILL_OPEN"]
    cb = [t for t in tb_trades if t["exit_reason"]!="STILL_OPEN"]
    wa = len([t for t in ca if t["pnl_pct"]>0])/len(ca)*100 if ca else 0
    wb = len([t for t in cb if t["pnl_pct"]>0])/len(cb)*100 if cb else 0
    la = [t for t in ca if t["pnl_pct"]<=0]
    lb = [t for t in cb if t["pnl_pct"]<=0]
    pfa = abs(sum(t["pnl_rs"] for t in ca if t["pnl_pct"]>0))/abs(sum(t["pnl_rs"] for t in la)) if la and sum(t["pnl_rs"] for t in la)!=0 else 999
    pfb = abs(sum(t["pnl_rs"] for t in cb if t["pnl_pct"]>0))/abs(sum(t["pnl_rs"] for t in lb)) if lb and sum(t["pnl_rs"] for t in lb)!=0 else 999

    print(f"\n  {'═'*75}")
    print(f"  HEAD-TO-HEAD COMPARISON")
    print(f"  {'═'*75}")
    print(f"  {'Metric':<25} {'INTRADAY (A)':<20} {'CLOSE CONFIRMED (B)'}")
    print(f"  {'─'*25} {'─'*20} {'─'*20}")
    print(f"  {'Trades':<25} {len(ca):<20} {len(cb)}")
    print(f"  {'Win Rate':<25} {wa:.1f}%{'':<14} {wb:.1f}%")
    print(f"  {'Profit Factor':<25} {pfa:.2f}{'':<17} {pfb:.2f}")
    print(f"  {'SL Hits':<25} {len([t for t in ca if t['exit_reason']=='SL_HIT'])}{'':<18} {len([t for t in cb if t['exit_reason']=='SL_HIT'])}")
    print(f"  {'Total P&L':<25} ₹{sum(t['pnl_rs'] for t in ca):+,}{'':<12} ₹{sum(t['pnl_rs'] for t in cb):+,}")
    print(f"  {'Final Capital':<25} ₹{ta_cap:,.0f}{'':<12} ₹{tb_cap:,.0f}")
    print(f"  {'Net Return':<25} {(ta_cap/INIT_CASH-1)*100:+.1f}%{'':<14} {(tb_cap/INIT_CASH-1)*100:+.1f}%")
    print(f"  {'═'*75}")
    print(f"  Time: {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
