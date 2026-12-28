"""Analyze top Lighter traders from leaderboard to reverse-engineer strategies."""
import requests
from datetime import datetime, timezone
from collections import defaultdict

API = "https://mainnet.zklighter.elliot.ai"

# Step 1: Find the most active accounts from recent BTC trades
print("=== SCANNING RECENT BTC TRADES FOR ACTIVE BOTS ===")
r = requests.get(API + "/api/v1/trades",
    params={"sort_by":"timestamp","limit":100,"market_id":1,"sort_dir":"desc"}, timeout=15)
fills = r.json().get("trades", [])

accounts = {}
for t in fills:
    for acc_id in [t.get("bid_account_id"), t.get("ask_account_id")]:
        if acc_id not in accounts:
            accounts[acc_id] = {"trades": 0, "volume": 0, "buys": 0, "sells": 0}
        accounts[acc_id]["trades"] += 1
        accounts[acc_id]["volume"] += float(t["price"]) * float(t["size"])
        if acc_id == t.get("bid_account_id"):
            accounts[acc_id]["buys"] += 1
        else:
            accounts[acc_id]["sells"] += 1

top = sorted(accounts.items(), key=lambda x: x[1]["trades"], reverse=True)[:15]
print("Top 15 BTC accounts by trade count (last 100 fills):")
for acc_id, data in top:
    print("  Acct %s: %d trades ($%.0fK vol) | %dB/%dS" % (
        acc_id, data["trades"], data["volume"]/1000, data["buys"], data["sells"]))

# Step 2: Deep-dive the top 3 most active accounts
print()
for rank, (acc_id, _) in enumerate(top[:5], 1):
    print("=" * 70)
    print("ACCOUNT #%d: %s" % (rank, acc_id))
    print("=" * 70)
    
    # Account info
    r2 = requests.get(API + "/api/v1/account", params={"by":"index","value":acc_id}, timeout=15)
    if r2.status_code == 200:
        for acc in r2.json().get("accounts", []):
            coll = float(acc.get("collateral", 0))
            print("Collateral: $%.2f" % coll)
            for p in acc.get("positions", []):
                pos = float(p.get("position", 0))
                if pos != 0:
                    sign = p.get("sign")
                    d = "LONG" if sign == 1 else "SHORT"
                    entry = float(p.get("avg_entry_price", 0))
                    print("  Open: %s %.5f BTC @ $%.2f ($%.2f notional)" % (d, abs(pos), entry, abs(pos)*entry))
    
    # Last 50 trades
    r3 = requests.get(API + "/api/v1/trades",
        params={"sort_by":"timestamp","limit":50,"account_index":acc_id,
                "market_id":1,"sort_dir":"desc"}, timeout=15)
    their_fills = sorted(r3.json().get("trades", []), key=lambda x: int(x["timestamp"]))
    
    if not their_fills:
        print("  No trades found")
        continue
    
    # Reconstruct round-trip trades
    pos = None
    exit_pnl = 0
    entry_fills = []
    exit_fills = []
    round_trips = []
    
    for t in their_fills:
        price = float(t["price"])
        size = float(t["size"])
        ts = int(t["timestamp"])
        we_bid = (t.get("bid_account_id") == acc_id)
        side = "BUY" if we_bid else "SELL"
        pnl_raw = t.get("bid_account_pnl") if we_bid else t.get("ask_account_pnl")
        pnl = float(pnl_raw) if pnl_raw else None
        sc = t.get("taker_position_sign_changed", False)
        
        if sc and pnl is None:
            d = "LONG" if side == "BUY" else "SHORT"
            pos = {"dir": d, "ts": ts}
            entry_fills = [{"price": price, "size": size}]
            exit_fills = []
            exit_pnl = 0
        elif not sc and pnl is None and pos:
            entry_fills.append({"price": price, "size": size})
        elif not sc and pnl is not None and pos:
            exit_pnl += pnl
            exit_fills.append({"price": price, "size": size})
        elif sc and pnl is not None and pos:
            exit_pnl += pnl
            exit_fills.append({"price": price, "size": size})
            esz = sum(f["size"] for f in entry_fills)
            ep = sum(f["price"]*f["size"] for f in entry_fills) / esz
            xsz = sum(f["size"] for f in exit_fills)
            xp = sum(f["price"]*f["size"] for f in exit_fills) / xsz
            et = datetime.fromtimestamp(pos["ts"]/1000, tz=timezone.utc)
            xt = datetime.fromtimestamp(ts/1000, tz=timezone.utc)
            dur = (xt - et).total_seconds()
            round_trips.append({
                "dir": pos["dir"], "ep": ep, "xp": xp, "sz": esz,
                "pnl": round(exit_pnl, 4), "dur": dur, "et": et, "xt": xt,
                "notional": ep * esz
            })
            pos = None
    
    if not round_trips:
        print("  Could not reconstruct round-trips")
        continue
    
    # Analyze patterns
    wins = [t for t in round_trips if t["pnl"] > 0]
    losses = [t for t in round_trips if t["pnl"] < 0]
    total = len(round_trips)
    wr = len(wins)/total*100 if total > 0 else 0
    net = sum(t["pnl"] for t in round_trips)
    
    avg_dur = sum(t["dur"] for t in round_trips) / total
    avg_notional = sum(t["notional"] for t in round_trips) / total
    
    # Direction bias
    longs = sum(1 for t in round_trips if t["dir"] == "LONG")
    shorts = total - longs
    
    # Win/loss sizes
    avg_win = sum(t["pnl"] for t in wins) / len(wins) if wins else 0
    avg_loss = sum(abs(t["pnl"]) for t in losses) / len(losses) if losses else 0
    rr = avg_win / avg_loss if avg_loss > 0 else 0
    
    print("Trades: %d (%dW/%dL) | WR: %.1f%% | Net: $%.2f" % (total, len(wins), len(losses), wr, net))
    print("Direction: %dL/%dS (%.0f%% long)" % (longs, shorts, longs/total*100 if total else 0))
    print("Avg win: $%.2f | Avg loss: $%.2f | R:R: 1:%.2f" % (avg_win, avg_loss, rr))
    print("Avg duration: %.0f sec (%.1f min)" % (avg_dur, avg_dur/60))
    print("Avg notional: $%.2f" % avg_notional)
    
    # Print last 10 trades
    print("\nLast 10 trades:")
    for t in round_trips[-10:]:
        res = "W" if t["pnl"] > 0 else "L"
        move = abs(t["xp"] - t["ep"])
        print("  %s %5s $%.1f->$%.1f (%.1f) %4.0fs $%+.4f $%.0f %s" % (
            t["et"].strftime("%m-%d %H:%M"), t["dir"], t["ep"], t["xp"],
            move, t["dur"], t["pnl"], t["notional"], res))
    print()
