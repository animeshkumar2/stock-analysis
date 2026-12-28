"""Proper SL slippage analysis for session trades."""
import requests
from datetime import datetime, timezone

ACCOUNT_INDEX = 769611
API = "https://mainnet.zklighter.elliot.ai"

r = requests.get(API + "/api/v1/trades",
    params={"sort_by":"timestamp","limit":100,"account_index":ACCOUNT_INDEX,
            "market_id":1,"sort_dir":"desc"}, timeout=15)
fills = sorted(r.json().get("trades",[]),
    key=lambda x: (int(x["timestamp"]), 1 if x.get("taker_position_sign_changed") else 0))

sess_ms = int(datetime(2026,11,21,6,50,tzinfo=timezone.utc).timestamp()*1000)
pos = None; exit_pnl = 0; exit_fills = []; entry_fills = []
trades = []

for t in fills:
    price = float(t["price"]); size = float(t["size"]); ts = int(t["timestamp"])
    we_bid = (t.get("bid_account_id") == ACCOUNT_INDEX)
    side = "BUY" if we_bid else "SELL"
    pnl_raw = t.get("bid_account_pnl") if we_bid else t.get("ask_account_pnl")
    pnl = float(pnl_raw) if pnl_raw else None
    sc = t.get("taker_position_sign_changed", False)

    if sc and pnl is None:
        d = "LONG" if side == "BUY" else "SHORT"
        pos = {"dir": d, "ts": ts}
        entry_fills = [{"price": price, "size": size}]; exit_fills = []; exit_pnl = 0
    elif not sc and pnl is None and pos:
        entry_fills.append({"price": price, "size": size})
    elif not sc and pnl is not None and pos:
        exit_pnl += pnl; exit_fills.append({"price": price, "size": size})
    elif sc and pnl is not None and pos:
        exit_pnl += pnl; exit_fills.append({"price": price, "size": size})
        if pos["ts"] >= sess_ms:
            esz = sum(f["size"] for f in entry_fills)
            ep = sum(f["price"]*f["size"] for f in entry_fills) / esz
            xp = sum(f["price"]*f["size"] for f in exit_fills) / sum(f["size"] for f in exit_fills)
            et = datetime.fromtimestamp(pos["ts"]/1000, tz=timezone.utc)
            xt = datetime.fromtimestamp(ts/1000, tz=timezone.utc)
            dur = (xt - et).total_seconds() / 60
            trades.append({"dir": pos["dir"], "ep": ep, "xp": xp, "sz": esz,
                           "pnl": round(exit_pnl,4), "dur": dur, "et": et})
        pos = None

# Capital at session start
capital = 73.772289

print("SESSION TRADES — WHAT HAPPENED TO EACH TRADE")
print("=" * 120)
print("%2s %8s %5s %10s %10s %9s %8s %5s %7s %9s %8s %s" % (
    "#", "Time", "Dir", "Entry", "Exit", "Size", "PnL", "Dur", "Risk$", "Expected", "Extra$", "What Happened"))
print("-" * 120)

total_sl_slip = 0
total_tp_shortfall = 0
sl_slip_trades = 0

for i, t in enumerate(trades, 1):
    # First trade was at 1% risk, rest at 0.5% (bot restarted after trade 1)
    rpct = 1.0 if i == 1 else 0.5
    risk = capital * rpct / 100
    
    if t["pnl"] < 0:
        # LOSING TRADE
        expected_loss = risk
        actual_loss = abs(t["pnl"])
        extra = actual_loss - expected_loss
        
        if actual_loss > expected_loss * 1.15:
            # Lost significantly more than intended = SL SLIPPAGE
            what = "SL SLIPPAGE (+%.0f%%)" % (extra / expected_loss * 100)
            total_sl_slip += extra
            sl_slip_trades += 1
        elif actual_loss < expected_loss * 0.60:
            # Lost much less than intended = TIMEOUT before SL
            what = "Timeout (lost less)"
        else:
            # Normal SL hit
            what = "Normal SL"
        expected_str = "$%+.4f" % (-expected_loss)
    else:
        # WINNING TRADE
        expected_profit = risk * 3  # 1:3 R:R
        actual_profit = t["pnl"]
        extra = actual_profit - expected_profit  # negative = shortfall
        
        if actual_profit > expected_profit * 0.80:
            what = "Full TP hit"
        elif actual_profit > expected_profit * 0.30:
            what = "Partial TP (%.0f%% of target)" % (actual_profit / expected_profit * 100)
            total_tp_shortfall += abs(extra)
        elif actual_profit > 0.05:
            what = "Small win / timeout"
            total_tp_shortfall += abs(extra)
        else:
            what = "Breakeven timeout"
            total_tp_shortfall += abs(extra)
        expected_str = "$%+.4f" % expected_profit

    ts_str = t["et"].strftime("%H:%M")
    print("%2d %8s %5s $%9.2f $%9.2f %9.5f $%+7.4f %4.0fm $%6.4f %9s $%+7.4f %s" % (
        i, ts_str, t["dir"], t["ep"], t["xp"], t["sz"], t["pnl"], t["dur"],
        risk, expected_str, extra, what))
    
    capital += t["pnl"]

print("-" * 120)
print()
print("SUMMARY:")
print("  Trades with SL slippage (lost >15%% more than intended): %d trades, cost $%.4f" % (sl_slip_trades, total_sl_slip))
print("  TP shortfall (wins below target): $%.4f missed" % total_tp_shortfall)
print("  Final capital: $%.2f" % capital)

# List the worst SL slippage trades
print()
print("WORST SL SLIPPAGE TRADES:")
capital2 = 73.772289
for i, t in enumerate(trades, 1):
    rpct = 1.0 if i == 1 else 0.5
    risk = capital2 * rpct / 100
    actual_loss = abs(t["pnl"]) if t["pnl"] < 0 else 0
    if actual_loss > risk * 1.15:
        extra = actual_loss - risk
        print("  Trade #%d: Expected loss $%.4f, Actual $%.4f, Extra $%.4f (%.0f%% over)" % (
            i, risk, actual_loss, extra, extra/risk*100))
    capital2 += t["pnl"]
