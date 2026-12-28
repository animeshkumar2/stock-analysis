"""Raw fill analysis of account 769990 on Lighter."""
import requests
from datetime import datetime, timezone
from collections import defaultdict

API = "https://mainnet.zklighter.elliot.ai"
IDX = 769990

# Get raw fills for BTC and SOL
for mid, sym in [(1, "BTC"), (0, "SOL")]:
    r = requests.get(API + "/api/v1/trades",
        params={"sort_by":"timestamp","limit":100,"account_index":IDX,
                "market_id":mid,"sort_dir":"desc"}, timeout=15)
    fills = sorted(r.json().get("trades", []), key=lambda x: int(x["timestamp"]))
    
    if not fills:
        continue
    
    print("=" * 100)
    print("%s: %d fills" % (sym, len(fills)))
    print("=" * 100)
    
    # Print ALL fills with detail
    running_pos = 0
    total_pnl = 0
    
    print("%4s %14s %4s %10s %10s %5s %10s %10s %8s" % (
        "#", "Time", "Side", "Price", "Size", "SC", "PnL", "RunPos", "TakerPSB"))
    print("-" * 100)
    
    for i, t in enumerate(fills, 1):
        ts = int(t["timestamp"])
        dt = datetime.fromtimestamp(ts/1000, tz=timezone.utc)
        we_bid = (t.get("bid_account_id") == IDX)
        side = "BUY" if we_bid else "SELL"
        price = float(t["price"])
        size = float(t["size"])
        sc = t.get("taker_position_sign_changed", False)
        taker_psb = t.get("taker_position_size_before", "?")
        
        pnl_raw = t.get("bid_account_pnl") if we_bid else t.get("ask_account_pnl")
        pnl = float(pnl_raw) if pnl_raw else None
        
        if pnl:
            total_pnl += pnl
        
        # Track running position
        if side == "BUY":
            running_pos += size
        else:
            running_pos -= size
        
        pnl_str = "$%+.4f" % pnl if pnl else ""
        
        print("%4d %14s %4s $%9.2f %10.5f %5s %10s %+10.5f %s" % (
            i, dt.strftime("%m-%d %H:%M:%S"), side, price, size, 
            "YES" if sc else "", pnl_str, running_pos, taker_psb))
    
    print("-" * 100)
    print("Total PnL from fills: $%.4f" % total_pnl)
    print("Final running position: %.5f" % running_pos)
    
    # Time analysis
    if len(fills) > 1:
        first = datetime.fromtimestamp(int(fills[0]["timestamp"])/1000, tz=timezone.utc)
        last = datetime.fromtimestamp(int(fills[-1]["timestamp"])/1000, tz=timezone.utc)
        span = (last - first).total_seconds()
        print("Time span: %s to %s (%.1f hours)" % (first.strftime("%m-%d %H:%M"), last.strftime("%m-%d %H:%M"), span/3600))
        print("Avg fill rate: %.1f fills/hour" % (len(fills) / (span/3600) if span > 0 else 0))
    
    # Is this a maker or taker?
    maker_count = sum(1 for t in fills if not (t.get("is_maker_ask") == (t.get("ask_account_id") == IDX) or 
                                                t.get("is_maker_ask") != (t.get("bid_account_id") == IDX)))
    taker_count = len(fills) - maker_count
    
    print()
