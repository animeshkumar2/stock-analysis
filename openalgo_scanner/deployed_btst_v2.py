#!/usr/bin/env python
"""
BTST Momentum + BB Breakout Strategy — v2 (Close Confirmed)
=============================================================
CHANGE FROM v1: Instead of buying when LTP touches BB intraday,
wait until 15:20 IST and only buy if close > BB (confirmed breakout).

Backtested: +71.1% in 10 months vs -1.4% with intraday entry.
The close confirmation filters out false breakouts (53% SL → 41% SL).

Strategy: Top30 Momentum + Daily BB(20,1.5) close-confirmed breakout
Tiered sizing: Normal = Rs 20K | High conviction (Top10+Weekly) = Rs 60K
Exit: -5% SL or 5-day hold
Product: CNC (delivery)

Schedule: 09:00 start, 15:35 stop, Mon-Fri
  - 09:00-09:14: Compute momentum rankings + BB thresholds
  - 09:15-15:20: Monitor positions for SL/time exits
  - 15:20-15:30: Check close-confirmed BB breakouts → BUY
  - 15:30-15:35: Post-market summary
"""
import os
import sys
import json
import time
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from openalgo import api, ta

# ─── Configuration ─────────────────────────────────────────────────────────────
API_KEY = os.getenv("OPENALGO_API_KEY")
HOST = os.getenv("HOST_SERVER") or os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000")
EXCHANGE = os.getenv("OPENALGO_STRATEGY_EXCHANGE", os.getenv("EXCHANGE", "NSE"))
STRATEGY_NAME = "BTST_MomBB_v2"

# Position sizing
NORMAL_SIZE = 20_000
HIGH_CONV_SIZE = 60_000
MAX_POSITIONS = 5
SL_PCT = -5.0
HOLD_DAYS = 5

# Momentum
MOM_LOOKBACK = 126
TOP_N = 30
TOP_N_HIGH = 10
MIN_VOLUME = 100_000
MIN_AVG_VOL = 200_000
MIN_PRICE = 10

# BB parameters
BB_PERIOD = 20
BB_STD = 1.5

# Timing (IST)
IST = timezone(timedelta(hours=5, minutes=30))
MARKET_OPEN = "09:15"
CLOSE_CHECK_TIME = "15:20"  # v2: Check for close-confirmed breakouts
LAST_ORDER_TIME = "15:28"
POLL_INTERVAL = 60

# State files
STATE_DIR = Path(__file__).parent / "state"
STATE_DIR.mkdir(exist_ok=True)
POSITIONS_FILE = STATE_DIR / "positions.json"
TRADE_LOG = STATE_DIR / "trade_log.csv"
RANKS_FILE = STATE_DIR / "momentum_ranks.json"

# ─── Initialize ────────────────────────────────────────────────────────────────
if not API_KEY:
    print("ERROR: OPENALGO_API_KEY not set.")
    sys.exit(1)

client = api(api_key=API_KEY, host=HOST)

# ─── Utility Functions ─────────────────────────────────────────────────────────
def now_ist():
    return datetime.now(IST)

def log(msg):
    print(f"[{now_ist().strftime('%H:%M:%S')}] {msg}", flush=True)

def load_positions():
    if POSITIONS_FILE.exists():
        with open(POSITIONS_FILE) as f:
            return json.load(f)
    return []

def save_positions(positions):
    with open(POSITIONS_FILE, "w") as f:
        json.dump(positions, f, indent=2, default=str)

def log_trade(trade):
    file_exists = TRADE_LOG.exists()
    with open(TRADE_LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "date", "symbol", "action", "price", "qty", "invested",
            "tier", "reason", "pnl_pct", "pnl_rs", "days_held"
        ])
        if not file_exists:
            writer.writeheader()
        writer.writerow(trade)

def get_history(symbol, days_back=300):
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    try:
        df = client.history(symbol=symbol, exchange=EXCHANGE, interval="D",
                            start_date=start, end_date=end, source="db")
        if isinstance(df, pd.DataFrame) and not df.empty and "close" in df.columns:
            return df
    except Exception:
        pass
    try:
        df = client.history(symbol=symbol, exchange=EXCHANGE, interval="D",
                            start_date=start, end_date=end)
        if isinstance(df, pd.DataFrame) and not df.empty and "close" in df.columns:
            return df
    except Exception:
        pass
    return None

def check_weekly_bb_cross(symbol):
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=600)).strftime("%Y-%m-%d")
    try:
        df = client.history(symbol=symbol, exchange=EXCHANGE, interval="W",
                            start_date=start, end_date=end, source="db")
        if not isinstance(df, pd.DataFrame) or df.empty:
            df = client.history(symbol=symbol, exchange=EXCHANGE, interval="W",
                                start_date=start, end_date=end)
        if not isinstance(df, pd.DataFrame) or len(df) < BB_PERIOD + 2:
            return False
        upper, _, _ = ta.bbands(df["close"], period=BB_PERIOD, std_dev=BB_STD)
        if upper is None or len(upper) < 2:
            return False
        if np.isnan(float(upper.iloc[-1])) or np.isnan(float(upper.iloc[-2])):
            return False
        return (float(df["close"].iloc[-1]) > float(upper.iloc[-1]) and
                float(df["close"].iloc[-2]) <= float(upper.iloc[-2]))
    except Exception:
        return False


# ─── Phase 1: Pre-market Preparation ──────────────────────────────────────────

def compute_momentum_ranks():
    log("Computing momentum rankings...")
    try:
        instruments = client.instruments(exchange=EXCHANGE)
        if not isinstance(instruments, pd.DataFrame):
            log("ERROR: Could not fetch instruments")
            return []
        equities = instruments[instruments["instrumenttype"] == "EQ"]
        symbols = sorted(equities["symbol"].tolist())
    except Exception as e:
        log(f"ERROR fetching instruments: {e}")
        return []

    rankings = []
    for sym in symbols:
        df = get_history(sym, days_back=200)
        if df is None or len(df) < MOM_LOOKBACK + 10:
            continue
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        avg_vol = volume.tail(20).mean()
        if avg_vol < MIN_AVG_VOL or close.iloc[-1] < MIN_PRICE:
            continue
        if len(close) >= MOM_LOOKBACK:
            momentum = (close.iloc[-1] / close.iloc[-MOM_LOOKBACK] - 1) * 100
            rankings.append({"symbol": sym, "momentum": round(momentum, 2),
                             "price": round(float(close.iloc[-1]), 2),
                             "avg_vol": int(avg_vol)})

    rankings.sort(key=lambda x: -x["momentum"])
    log(f"Ranked {len(rankings)} stocks")
    return rankings


def prepare_candidates(rankings):
    """Prepare candidate list — stocks where yesterday close < BB."""
    log(f"Preparing candidates from top {TOP_N}...")
    candidates = []

    for rank, stock in enumerate(rankings[:TOP_N], 1):
        sym = stock["symbol"]
        df = get_history(sym, days_back=60)
        if df is None or len(df) < BB_PERIOD + 2:
            continue

        close = df["close"].astype(float)
        upper, _, _ = ta.bbands(close, period=BB_PERIOD, std_dev=BB_STD)
        if upper is None or len(upper) < 2:
            continue
        if np.isnan(float(upper.iloc[-1])):
            continue

        bb_threshold = float(upper.iloc[-1])
        yesterday_close = float(close.iloc[-1])

        # Only consider stocks where yesterday close was BELOW BB
        if yesterday_close > bb_threshold:
            continue

        # Tier classification
        is_top10 = rank <= TOP_N_HIGH
        weekly_cross = check_weekly_bb_cross(sym) if is_top10 else False
        high_conviction = is_top10 and weekly_cross
        size = HIGH_CONV_SIZE if high_conviction else NORMAL_SIZE
        tier = "TOP10+W" if high_conviction else "NORMAL"

        candidates.append({
            "symbol": sym, "rank": rank, "momentum": stock["momentum"],
            "bb_threshold": round(bb_threshold, 2),
            "yesterday_close": yesterday_close,
            "tier": tier, "size": size, "high_conviction": high_conviction,
        })

    hc = len([c for c in candidates if c["high_conviction"]])
    log(f"Candidates: {len(candidates)} total, {hc} high-conviction")
    return candidates


# ─── Phase 2: Close-Confirmed Entry (v2 change) ──────────────────────────────

def check_close_confirmed_signals(candidates, positions):
    """
    v2: Check at 15:20+ if any candidate's CURRENT PRICE (near close) > BB.
    Only buy if the close is CONFIRMING above BB — not just an intraday touch.
    """
    held = {p["symbol"] for p in positions}
    symbols_to_check = [
        {"symbol": c["symbol"], "exchange": EXCHANGE}
        for c in candidates if c["symbol"] not in held
    ]
    if not symbols_to_check:
        return []

    try:
        resp = client.multiquotes(symbols=symbols_to_check)
        if not resp or "results" not in resp:
            return []
    except Exception as e:
        log(f"Multiquotes error: {e}")
        return []

    ltp_map = {}
    for r in resp["results"]:
        if r.get("data") and r["data"].get("ltp"):
            ltp_map[r["symbol"]] = r["data"]["ltp"]

    signals = []
    for c in candidates:
        sym = c["symbol"]
        if sym in held:
            continue
        ltp = ltp_map.get(sym)
        if ltp is None:
            continue

        # v2: LTP (near close) must be ABOVE BB — confirmed breakout
        if ltp > c["bb_threshold"]:
            signals.append({
                **c,
                "ltp": ltp,
                "entry_price": round(ltp, 2),  # v2: Buy at current price (close)
            })

    return signals


def execute_entry(signal, positions):
    sym = signal["symbol"]
    entry = signal["entry_price"]
    size = signal["size"]
    tier = signal["tier"]
    qty = max(1, int(size / entry))

    log(f"{'🔥' if signal['high_conviction'] else '📊'} CONFIRMED SIGNAL: {sym} "
        f"Close ₹{signal['ltp']:.2f} > BB ₹{signal['bb_threshold']:.2f} | "
        f"Rank #{signal['rank']} | {tier} | Qty {qty}")

    # Place MARKET order (close confirmation, buy immediately)
    try:
        order = client.placeorder(
            strategy=STRATEGY_NAME, symbol=sym, exchange=EXCHANGE,
            action="BUY", price_type="MARKET", product="CNC", quantity=qty,
        )
        log(f"  BUY order: {order.get('status')} | ID: {order.get('orderid')}")
    except Exception as e:
        log(f"  BUY FAILED: {e}")
        return None

    # Place SL-M order
    sl_price = round(entry * (1 + SL_PCT / 100), 2)
    sl_order_id = None
    try:
        sl_order = client.placeorder(
            strategy=STRATEGY_NAME, symbol=sym, exchange=EXCHANGE,
            action="SELL", price_type="SL-M", product="CNC",
            quantity=qty, trigger_price=sl_price,
        )
        sl_order_id = sl_order.get("orderid")
        log(f"  SL order: {sl_order.get('status')} at ₹{sl_price}")
    except Exception as e:
        log(f"  SL order FAILED: {e}")

    position = {
        "symbol": sym, "entry_price": round(entry, 2), "qty": qty,
        "invested": round(qty * entry, 2),
        "entry_date": now_ist().strftime("%Y-%m-%d"),
        "entry_time": now_ist().strftime("%H:%M"),
        "sl_price": sl_price, "tier": tier, "rank": signal["rank"],
        "buy_order_id": order.get("orderid"), "sl_order_id": sl_order_id,
    }
    positions.append(position)
    save_positions(positions)

    log_trade({
        "date": position["entry_date"], "symbol": sym, "action": "BUY",
        "price": entry, "qty": qty, "invested": position["invested"],
        "tier": tier, "reason": "BB_CLOSE_CONFIRMED", "pnl_pct": 0,
        "pnl_rs": 0, "days_held": 0,
    })
    return position


# ─── Phase 3: Exit Management ─────────────────────────────────────────────────

def check_sl_fills(positions):
    """Check if any SL-M orders have been filled by the exchange/sandbox.
    If filled, log as SL_HIT with actual fill price and remove from positions."""
    exits = []
    today = now_ist().strftime("%Y-%m-%d")

    for pos in positions[:]:
        sl_order_id = pos.get("sl_order_id")
        if not sl_order_id:
            continue

        try:
            status = client.orderstatus(order_id=sl_order_id, strategy=STRATEGY_NAME)
            order_data = status.get("data", {}) if isinstance(status, dict) else {}
            order_status = order_data.get("order_status", order_data.get("status", ""))

            if order_status.lower() in ("complete", "completed", "filled"):
                sym = pos["symbol"]
                fill_price = float(order_data.get("average_price", 0) or order_data.get("price", 0) or pos["sl_price"])

                entry_date = datetime.strptime(pos["entry_date"], "%Y-%m-%d")
                trading_days = 0
                d = entry_date + timedelta(days=1)
                while d <= datetime.strptime(today, "%Y-%m-%d"):
                    if d.weekday() < 5:
                        trading_days += 1
                    d += timedelta(days=1)

                pnl_pct = (fill_price - pos["entry_price"]) / pos["entry_price"] * 100
                pnl_rs = pos["qty"] * (fill_price - pos["entry_price"])

                log(f"🛑 SL HIT: {sym} SL filled at ₹{fill_price:.2f} "
                    f"(entry ₹{pos['entry_price']:.2f}, P&L {pnl_pct:+.1f}%)")

                log_trade({
                    "date": today, "symbol": sym, "action": "SELL",
                    "price": round(fill_price, 2), "qty": pos["qty"],
                    "invested": pos["invested"], "tier": pos["tier"],
                    "reason": "SL_HIT",
                    "pnl_pct": round(pnl_pct, 2), "pnl_rs": round(pnl_rs),
                    "days_held": trading_days,
                })
                exits.append(pos)

        except Exception as e:
            # If we can't check status, skip — will retry next cycle
            pass

    for pos in exits:
        positions.remove(pos)
    if exits:
        save_positions(positions)
    return len(exits)


def check_time_exits(positions):
    today = now_ist().strftime("%Y-%m-%d")
    exits = []

    for pos in positions[:]:
        entry_date = datetime.strptime(pos["entry_date"], "%Y-%m-%d")
        trading_days = 0
        d = entry_date + timedelta(days=1)
        while d <= datetime.strptime(today, "%Y-%m-%d"):
            if d.weekday() < 5:
                trading_days += 1
            d += timedelta(days=1)

        if trading_days >= HOLD_DAYS:
            sym = pos["symbol"]

            # Check if SL already filled (position may already be closed)
            sl_already_filled = False
            if pos.get("sl_order_id"):
                try:
                    status = client.orderstatus(order_id=pos["sl_order_id"], strategy=STRATEGY_NAME)
                    order_data = status.get("data", {}) if isinstance(status, dict) else {}
                    order_status = order_data.get("order_status", order_data.get("status", ""))
                    if order_status.lower() in ("complete", "completed", "filled"):
                        fill_price = float(order_data.get("average_price", 0) or pos["sl_price"])
                        pnl_pct = (fill_price - pos["entry_price"]) / pos["entry_price"] * 100
                        pnl_rs = pos["qty"] * (fill_price - pos["entry_price"])
                        log(f"🛑 SL already filled for {sym} at ₹{fill_price:.2f} ({pnl_pct:+.1f}%) — skipping time exit")
                        log_trade({
                            "date": today, "symbol": sym, "action": "SELL",
                            "price": round(fill_price, 2), "qty": pos["qty"],
                            "invested": pos["invested"], "tier": pos["tier"],
                            "reason": "SL_HIT",
                            "pnl_pct": round(pnl_pct, 2), "pnl_rs": round(pnl_rs),
                            "days_held": trading_days,
                        })
                        exits.append(pos)
                        sl_already_filled = True
                except Exception:
                    pass  # Can't check — proceed with time exit

            if sl_already_filled:
                continue

            log(f"⏰ TIME EXIT: {sym} after {trading_days} trading days")

            try:
                if pos.get("sl_order_id"):
                    client.cancelorder(order_id=pos["sl_order_id"], strategy=STRATEGY_NAME)
                order = client.placeorder(
                    strategy=STRATEGY_NAME, symbol=sym, exchange=EXCHANGE,
                    action="SELL", price_type="MARKET", product="CNC", quantity=pos["qty"],
                )
                sell_status = order.get("status", "")
                log(f"  SELL: {sell_status}")

                # If sell was rejected, position may already be closed by SL
                if sell_status == "rejected":
                    log(f"  SELL rejected — position may have been closed by SL already")
                    # Use SL price as exit price
                    exit_price = pos.get("sl_price", pos["entry_price"])
                    pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100
                    pnl_rs = pos["qty"] * (exit_price - pos["entry_price"])
                    log_trade({
                        "date": today, "symbol": sym, "action": "SELL",
                        "price": round(exit_price, 2), "qty": pos["qty"],
                        "invested": pos["invested"], "tier": pos["tier"],
                        "reason": "SL_HIT (detected at time exit)",
                        "pnl_pct": round(pnl_pct, 2), "pnl_rs": round(pnl_rs),
                        "days_held": trading_days,
                    })
                    exits.append(pos)
                    continue

            except Exception as e:
                log(f"  SELL FAILED: {e}")

            try:
                q = client.quotes(symbol=sym, exchange=EXCHANGE)
                exit_price = q["data"]["ltp"]
            except Exception:
                exit_price = pos["entry_price"]

            pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100
            pnl_rs = pos["qty"] * (exit_price - pos["entry_price"])

            log_trade({
                "date": today, "symbol": sym, "action": "SELL",
                "price": exit_price, "qty": pos["qty"], "invested": pos["invested"],
                "tier": pos["tier"], "reason": "TIME_EXIT",
                "pnl_pct": round(pnl_pct, 2), "pnl_rs": round(pnl_rs),
                "days_held": trading_days,
            })
            exits.append(pos)

    for pos in exits:
        positions.remove(pos)
    save_positions(positions)
    return len(exits)


# ─── Main Loop ────────────────────────────────────────────────────────────────

def main():
    log("=" * 60)
    log(f"  BTST Momentum + BB v2 (Close Confirmed)")
    log(f"  Exchange: {EXCHANGE} | Mode: {client.analyzerstatus()['data']['mode']}")
    log(f"  Normal: ₹{NORMAL_SIZE:,} | High Conv: ₹{HIGH_CONV_SIZE:,}")
    log(f"  Max: {MAX_POSITIONS} | SL: {SL_PCT}% | Hold: {HOLD_DAYS}d")
    log(f"  Entry: CLOSE CONFIRMED (check at {CLOSE_CHECK_TIME})")
    log("=" * 60)

    # Phase 1: Prepare
    log("\n--- PHASE 1: Pre-market ---")
    rankings = compute_momentum_ranks()
    if not rankings:
        log("No rankings. Exiting.")
        return

    candidates = prepare_candidates(rankings)
    positions = load_positions()
    log(f"Open positions: {len(positions)}")
    for p in positions:
        log(f"  {p['symbol']}: ₹{p['entry_price']} x{p['qty']} ({p['tier']})")

    # Phase 2: Market hours
    log("\n--- PHASE 2: Market hours ---")
    scan_count = 0
    entry_done = False
    last_status = 0

    while True:
        now = now_ist()
        t = now.strftime("%H:%M")

        if t < MARKET_OPEN:
            time.sleep(30)
            continue

        if t >= "15:35":
            log("Market closed.")
            break

        # Check SL fills first (detect if sandbox triggered any SL-M orders)
        sl_exits = check_sl_fills(positions)
        if sl_exits:
            log(f"🛑 {sl_exits} position(s) hit SL")

        # Check time exits throughout the day
        exit_count = check_time_exits(positions)
        if exit_count:
            log(f"Exited {exit_count} position(s)")

        # v2: Only check for entries at CLOSE_CHECK_TIME (15:20+)
        if t >= CLOSE_CHECK_TIME and t < LAST_ORDER_TIME and not entry_done:
            log(f"\n🔍 CLOSE CHECK at {t} — scanning for confirmed breakouts...")
            scan_count += 1
            signals = check_close_confirmed_signals(candidates, positions)

            if signals:
                log(f"  Found {len(signals)} confirmed signals!")
                for signal in signals:
                    if len(positions) >= MAX_POSITIONS:
                        log(f"  Max positions. Skipping {signal['symbol']}")
                        break
                    execute_entry(signal, positions)
            else:
                log(f"  No confirmed breakouts today.")

            entry_done = True  # Only check once per day

        # Status every 15 min
        if time.time() - last_status > 900:
            log(f"\n📊 STATUS | Positions: {len(positions)}/{MAX_POSITIONS} | "
                f"Entry {'done' if entry_done else f'at {CLOSE_CHECK_TIME}'}")
            for p in positions:
                log(f"  {p['symbol']:12s} ₹{p['entry_price']:>8,.2f} x{p['qty']} | {p['tier']}")
            last_status = time.time()

        time.sleep(POLL_INTERVAL)

    # Phase 3: Summary
    log("\n--- PHASE 3: Summary ---")
    log(f"Scans: {scan_count} | Positions: {len(positions)}")

    if TRADE_LOG.exists():
        today = now_ist().strftime("%Y-%m-%d")
        with open(TRADE_LOG) as f:
            reader = csv.DictReader(f)
            today_trades = [r for r in reader if r["date"] == today]
        buys = [t for t in today_trades if t["action"] == "BUY"]
        sells = [t for t in today_trades if t["action"] == "SELL"]
        log(f"Today: {len(buys)} buys, {len(sells)} sells")
        if sells:
            log(f"Realized P&L: ₹{sum(float(t['pnl_rs']) for t in sells):+,.0f}")

    log("\nSession ended.")


if __name__ == "__main__":
    main()
