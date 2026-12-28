"""Deep scan of Lighter account 0xc647E342de452cE2e71Fc69B5e8E894488bC1028"""
import requests
from datetime import datetime, timezone
from collections import defaultdict

API = "https://mainnet.zklighter.elliot.ai"
ADDR = "0xc647E342de452cE2e71Fc69B5e8E894488bC1028"

# Step 1: Get account
r = requests.get(API + "/api/v1/account", params={"by": "l1_address", "value": ADDR}, timeout=15)
data = r.json()
for acc in data.get("accounts", []):
    idx = acc.get("index")
    coll = float(acc.get("collateral", 0))
    print("Account index: %s" % idx)
    print("Collateral: $%.2f" % coll)
    for p in acc.get("positions", []):
        pos = float(p.get("position", 0))
        if pos != 0:
            d = "LONG" if p.get("sign") == 1 else "SHORT"
            entry = float(p.get("avg_entry_price", 0))
            mid = p.get("market_id")
            print("  Market %s: %s %.5f @ $%.2f" % (mid, d, abs(pos), entry))

print()

# Step 2: Get ALL trades across ALL markets
market_names = {1:"BTC", 2:"ETH", 5:"HYPE", 0:"SOL", 3:"DOGE", 4:"SUI", 
                6:"PEPE", 7:"WIF", 8:"ARB", 9:"AVAX", 10:"LINK", 11:"DOT",
                24:"ANTHROPIC", 25:"BNB"}

all_fills = []
for mid in range(0, 50):
    r2 = requests.get(API + "/api/v1/trades",
        params={"sort_by":"timestamp","limit":100,"account_index":idx,
                "market_id":mid,"sort_dir":"desc"}, timeout=10)
    fills = r2.json().get("trades", [])
    if fills:
        sym = market_names.get(mid, "MKT%d" % mid)
        all_fills.extend([(sym, mid, f) for f in fills])
        print("Market %s (id=%d): %d fills" % (sym, mid, len(fills)))

print("\nTotal fills across all markets: %d" % len(all_fills))

# Sort by timestamp
all_fills.sort(key=lambda x: int(x[2]["timestamp"]))

# Step 3: Reconstruct round-trips PER MARKET
trades_by_market = defaultdict(list)
for sym, mid, f in all_fills:
    trades_by_market[sym].append(f)

all_round_trips = []
for sym, fills in trades_by_market.items():
    fills = sorted(fills, key=lambda x: (int(x["timestamp"]), 1 if x.get("taker_position_sign_changed") else 0))
    pos = None; exit_pnl = 0; entry_fills = []; exit_fills = []
    
    for t in fills:
        price = float(t["price"]); size = float(t["size"]); ts = int(t["timestamp"])
        we_bid = (t.get("bid_account_id") == idx)
        side = "BUY" if we_bid else "SELL"
        pnl_raw = t.get("bid_account_pnl") if we_bid else t.get("ask_account_pnl")
        pnl = float(pnl_raw) if pnl_raw else None
        sc = t.get("taker_position_sign_changed", False)
        
        if sc and pnl is None:
            d = "LONG" if side == "BUY" else "SHORT"
            pos = {"dir": d, "ts": ts}
            entry_fills = [{"price": price, "size": size}]
            exit_fills = []; exit_pnl = 0
        elif not sc and pnl is None and pos:
            entry_fills.append({"price": price, "size": size})
        elif not sc and pnl is not None and pos:
            exit_pnl += pnl; exit_fills.append({"price": price, "size": size})
        elif sc and pnl is not None and pos:
            exit_pnl += pnl; exit_fills.append({"price": price, "size": size})
            esz = sum(f["size"] for f in entry_fills)
            ep = sum(f["price"]*f["size"] for f in entry_fills) / esz
            xp = sum(f["price"]*f["size"] for f in exit_fills) / sum(f["size"] for f in exit_fills)
            et = datetime.fromtimestamp(pos["ts"]/1000, tz=timezone.utc)
            xt = datetime.fromtimestamp(ts/1000, tz=timezone.utc)
            dur = (xt - et).total_seconds()
            
            if pos["dir"] == "LONG":
                move_pct = (xp - ep) / ep * 100
            else:
                move_pct = (ep - xp) / ep * 100
            
            all_round_trips.append({
                "sym": sym, "dir": pos["dir"], "ep": ep, "xp": xp, "sz": esz,
                "pnl": round(exit_pnl, 4), "dur": dur, "et": et, "xt": xt,
                "notional": ep * esz, "move_pct": move_pct
            })
            pos = None

all_round_trips.sort(key=lambda x: x["et"])

# Step 4: Full analysis
print("\n" + "=" * 100)
print("TRADE ANALYSIS: %d round-trip trades" % len(all_round_trips))
print("=" * 100)

if not all_round_trips:
    print("No round-trips found!")
    exit()

# By market
print("\nBY MARKET:")
for sym in sorted(set(t["sym"] for t in all_round_trips)):
    st = [t for t in all_round_trips if t["sym"] == sym]
    sw = [t for t in st if t["pnl"] > 0]
    sl = [t for t in st if t["pnl"] < 0]
    net = sum(t["pnl"] for t in st)
    wr = len(sw)/len(st)*100 if st else 0
    avg_dur = sum(t["dur"] for t in st) / len(st)
    avg_not = sum(t["notional"] for t in st) / len(st)
    longs = sum(1 for t in st if t["dir"] == "LONG")
    print("  %s: %d trades (%dW/%dL) WR=%.0f%% PnL=$%.2f | %dL/%dS | avg_dur=%.0fs avg_not=$%.0f" % (
        sym, len(st), len(sw), len(sl), wr, net, longs, len(st)-longs, avg_dur, avg_not))

# Overall stats
wins = [t for t in all_round_trips if t["pnl"] > 0]
losses = [t for t in all_round_trips if t["pnl"] < 0]
total = len(all_round_trips)
net = sum(t["pnl"] for t in all_round_trips)
wr = len(wins)/total*100

avg_win = sum(t["pnl"] for t in wins) / len(wins) if wins else 0
avg_loss = sum(abs(t["pnl"]) for t in losses) / len(losses) if losses else 0
rr = avg_win / avg_loss if avg_loss > 0 else 0

avg_dur = sum(t["dur"] for t in all_round_trips) / total
durations = [t["dur"] for t in all_round_trips]
durations.sort()
median_dur = durations[len(durations)//2]

print("\nOVERALL:")
print("  Trades: %d (%dW/%dL) | WR: %.1f%%" % (total, len(wins), len(losses), wr))
print("  Net PnL: $%.2f" % net)
print("  Avg win: $%.4f | Avg loss: $%.4f | R:R: 1:%.2f" % (avg_win, avg_loss, rr))
print("  Avg duration: %.0f sec (%.1f min) | Median: %.0f sec" % (avg_dur, avg_dur/60, median_dur))

# Direction bias
longs = sum(1 for t in all_round_trips if t["dir"] == "LONG")
print("  Direction: %d LONG / %d SHORT (%.0f%% long)" % (longs, total-longs, longs/total*100))

# Time of day analysis
print("\nBY HOUR (UTC):")
hourly = defaultdict(lambda: {"n": 0, "w": 0, "pnl": 0})
for t in all_round_trips:
    h = t["et"].hour
    hourly[h]["n"] += 1
    hourly[h]["pnl"] += t["pnl"]
    if t["pnl"] > 0: hourly[h]["w"] += 1
for h in sorted(hourly.keys()):
    d = hourly[h]
    print("  %02d:00: %d trades, %d wins (%.0f%%), $%.4f" % (
        h, d["n"], d["w"], d["w"]/d["n"]*100 if d["n"] else 0, d["pnl"]))

# Trade frequency
print("\nTRADE FREQUENCY:")
if len(all_round_trips) > 1:
    gaps = []
    for i in range(1, len(all_round_trips)):
        gap = (all_round_trips[i]["et"] - all_round_trips[i-1]["et"]).total_seconds()
        if gap > 0:
            gaps.append(gap)
    if gaps:
        gaps.sort()
        print("  Avg gap between trades: %.0f sec (%.1f min)" % (sum(gaps)/len(gaps), sum(gaps)/len(gaps)/60))
        print("  Median gap: %.0f sec" % gaps[len(gaps)//2])
        print("  Min gap: %.0f sec | Max gap: %.0f sec" % (min(gaps), max(gaps)))

# Print last 30 trades with full detail
print("\nLAST 30 TRADES:")
print("%4s %12s %4s %5s %10s %10s %8s %6s %8s %6s" % (
    "#", "Time(UTC)", "Sym", "Dir", "Entry", "Exit", "PnL", "Dur", "Notional", "Move%"))
for i, t in enumerate(all_round_trips[-30:], 1):
    res = "W" if t["pnl"] > 0 else "L"
    print("%4d %12s %4s %5s $%9.2f $%9.2f $%+7.4f %5.0fs $%7.0f %+.3f%% %s" % (
        i, t["et"].strftime("%m-%d %H:%M"), t["sym"], t["dir"], t["ep"], t["xp"],
        t["pnl"], t["dur"], t["notional"], t["move_pct"], res))

# Detect patterns
print("\n" + "=" * 100)
print("STRATEGY FINGERPRINT")
print("=" * 100)

# Check if trades cluster at specific intervals (5m, 15m, 1h)
if gaps:
    gap_5m = sum(1 for g in gaps if 270 < g < 330)
    gap_15m = sum(1 for g in gaps if 870 < g < 930)
    gap_1h = sum(1 for g in gaps if 3300 < g < 3900)
    gap_sub30s = sum(1 for g in gaps if g < 30)
    print("Trade interval clustering:")
    print("  <30s (HFT): %d (%.0f%%)" % (gap_sub30s, gap_sub30s/len(gaps)*100))
    print("  ~5min (candle-based): %d (%.0f%%)" % (gap_5m, gap_5m/len(gaps)*100))
    print("  ~15min: %d (%.0f%%)" % (gap_15m, gap_15m/len(gaps)*100))
    print("  ~1hr: %d (%.0f%%)" % (gap_1h, gap_1h/len(gaps)*100))

# Check hold time patterns
short_holds = sum(1 for t in all_round_trips if t["dur"] < 60)
med_holds = sum(1 for t in all_round_trips if 60 <= t["dur"] < 600)
long_holds = sum(1 for t in all_round_trips if t["dur"] >= 600)
print("\nHold time distribution:")
print("  <1 min: %d (%.0f%%)" % (short_holds, short_holds/total*100))
print("  1-10 min: %d (%.0f%%)" % (med_holds, med_holds/total*100))
print("  >10 min: %d (%.0f%%)" % (long_holds, long_holds/total*100))

# Win/loss size distribution
print("\nWin size distribution:")
for t in sorted(wins, key=lambda x: x["pnl"], reverse=True)[:5]:
    print("  $%+.4f (%s %s, %.0fs, $%.0f notional)" % (t["pnl"], t["sym"], t["dir"], t["dur"], t["notional"]))
print("Loss size distribution:")
for t in sorted(losses, key=lambda x: x["pnl"])[:5]:
    print("  $%+.4f (%s %s, %.0fs, $%.0f notional)" % (t["pnl"], t["sym"], t["dir"], t["dur"], t["notional"]))
