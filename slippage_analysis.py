"""Analyze ALL Lighter trades and calculate total slippage."""
import requests
from datetime import datetime, timezone
from collections import defaultdict

ACCOUNT_INDEX = 769611
LIGHTER_API = "https://mainnet.zklighter.elliot.ai"

# Get ALL fills for BTC, ETH, HYPE
all_fills = []
for mid in [1, 2, 5]:
    r = requests.get(LIGHTER_API + "/api/v1/trades",
        params={"sort_by":"timestamp","limit":100,"account_index":ACCOUNT_INDEX,
                "market_id":mid,"sort_dir":"desc"}, timeout=15)
    fills = r.json().get("trades", [])
    all_fills.extend(fills)
    name = {1:"BTC",2:"ETH",5:"HYPE"}.get(mid, "?")
    print(f"{name}: {len(fills)} fills")

all_fills.sort(key=lambda x: int(x["timestamp"]))

# Reconstruct round-trip trades
fills_by_market = defaultdict(list)
for f in all_fills:
    fills_by_market[f["market_id"]].append(f)

market_names = {1: "BTC", 2: "ETH", 5: "HYPE"}
all_trades = []

for mid, fills in fills_by_market.items():
    sym = market_names.get(mid, f"MID{mid}")
    fills = sorted(fills, key=lambda x: (int(x["timestamp"]), 1 if x.get("taker_position_sign_changed") else 0))
    
    pos = None
    exit_pnl = 0.0
    exit_fills = []
    entry_fills = []
    
    for t in fills:
        price = float(t["price"])
        size = float(t["size"])
        ts = int(t["timestamp"])
        we_bid = (t.get("bid_account_id") == ACCOUNT_INDEX)
        side = "BUY" if we_bid else "SELL"
        pnl_raw = t.get("bid_account_pnl") if we_bid else t.get("ask_account_pnl")
        pnl = float(pnl_raw) if pnl_raw else None
        sc = t.get("taker_position_sign_changed", False)
        
        if sc and pnl is None:
            d = "LONG" if side == "BUY" else "SHORT"
            pos = {"sym": sym, "dir": d, "ts": ts}
            entry_fills = [{"price": price, "size": size, "ts": ts}]
            exit_fills = []
            exit_pnl = 0.0
        elif not sc and pnl is None and pos:
            entry_fills.append({"price": price, "size": size, "ts": ts})
        elif not sc and pnl is not None and pos:
            exit_pnl += pnl
            exit_fills.append({"price": price, "size": size, "ts": ts})
        elif sc and pnl is not None and pos:
            exit_pnl += pnl
            exit_fills.append({"price": price, "size": size, "ts": ts})
            
            total_entry_size = sum(f["size"] for f in entry_fills)
            avg_entry = sum(f["price"]*f["size"] for f in entry_fills) / total_entry_size
            total_exit_size = sum(f["size"] for f in exit_fills)
            avg_exit = sum(f["price"]*f["size"] for f in exit_fills) / total_exit_size
            
            entry_time = datetime.fromtimestamp(entry_fills[0]["ts"]/1000, tz=timezone.utc)
            exit_time = datetime.fromtimestamp(exit_fills[-1]["ts"]/1000, tz=timezone.utc)
            duration_s = (exit_time - entry_time).total_seconds()
            
            all_trades.append({
                "sym": sym, "dir": pos["dir"],
                "entry": avg_entry, "exit": avg_exit,
                "size": total_entry_size,
                "pnl": round(exit_pnl, 4),
                "entry_time": entry_time, "exit_time": exit_time,
                "duration_m": round(duration_s / 60, 1),
                "result": "WIN" if exit_pnl > 0 else "LOSS",
                "notional": round(avg_entry * total_entry_size, 2),
            })
            pos = None; exit_fills = []; entry_fills = []; exit_pnl = 0.0

all_trades.sort(key=lambda x: x["entry_time"])
print(f"\nTotal round-trip trades: {len(all_trades)}\n")

# Print all trades
print("=" * 130)
hdr = f"{'#':>2} {'Date':>12} {'Sym':>4} {'Dir':>5} {'Entry':>10} {'Exit':>10} {'Size':>10} {'$Notional':>9} {'PnL':>9} {'W/L':>5} {'Dur':>6}"
print(hdr)
print("=" * 130)

total_pnl = 0
total_wins = 0
for i, t in enumerate(all_trades, 1):
    total_pnl += t["pnl"]
    if t["pnl"] > 0:
        total_wins += 1
    ts_str = t["entry_time"].strftime("%m-%d %H:%M")
    print(f"{i:>2} {ts_str:>12} {t['sym']:>4} {t['dir']:>5} {t['entry']:>10.2f} {t['exit']:>10.2f} {t['size']:>10.5f} ${t['notional']:>8.2f} ${t['pnl']:>+8.4f} {t['result']:>5} {t['duration_m']:>5.0f}m")

print("=" * 130)
wr = total_wins/len(all_trades)*100 if all_trades else 0
print(f"Total: {len(all_trades)} trades | {total_wins}W/{len(all_trades)-total_wins}L | WR: {wr:.1f}% | Net PnL: ${total_pnl:+.4f}")

# SLIPPAGE ANALYSIS
# Estimate capital at each trade, derive intended SL dist, compare intended vs actual PnL
print("\n")
print("=" * 130)
print("SLIPPAGE ANALYSIS (intended vs actual PnL per trade)")
print("=" * 130)

capital = 90.0
risk_pct = 1.0  # was 1% for all historical trades
total_slip = 0.0

hdr2 = f"{'#':>2} {'Sym':>4} {'Dir':>5} {'W/L':>5} {'Capital':>8} {'Risk$':>7} {'SL_dist':>9} {'Intended':>10} {'Actual':>10} {'Slippage$':>10} {'Slip%ofSL':>10}"
print(hdr2)
print("-" * 130)

for i, t in enumerate(all_trades, 1):
    risk = capital * risk_pct / 100
    sl_dist = risk / t["size"] if t["size"] > 0 else 0
    
    if t["pnl"] > 0:
        # WIN: intended profit = risk * 3 (1:3 R:R)
        intended = risk * 3
        actual = t["pnl"]
        slip = intended - actual  # positive = we got less than intended
        slip_pct = slip / intended * 100 if intended > 0 else 0
        intended_str = f"${intended:+.4f}"
        actual_str = f"${actual:+.4f}"
    else:
        # LOSS: intended loss = risk
        intended = -risk
        actual = t["pnl"]
        slip = abs(actual) - abs(intended)  # positive = we lost more than intended
        slip_pct = slip / risk * 100 if risk > 0 else 0
        intended_str = f"${intended:+.4f}"
        actual_str = f"${actual:+.4f}"
    
    total_slip += slip
    slip_str = f"${slip:+.4f}"
    
    print(f"{i:>2} {t['sym']:>4} {t['dir']:>5} {t['result']:>5} ${capital:>7.2f} ${risk:>6.4f} ${sl_dist:>8.1f} {intended_str:>10} {actual_str:>10} {slip_str:>10} {slip_pct:>9.1f}%")
    
    capital += t["pnl"]

print("-" * 130)
net_loss = capital - 90
print(f"Total slippage cost: ${total_slip:+.4f}")
print(f"Net PnL: ${net_loss:+.4f}")
if net_loss < 0:
    pnl_without_slip = net_loss + total_slip
    print(f"PnL if zero slippage: ${pnl_without_slip:+.4f}")
    print(f"Slippage as % of total loss: {total_slip / abs(net_loss) * 100:.1f}%")
