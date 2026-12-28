#!/usr/bin/env python3
"""
V15 REAL Dashboard — BTC on Lighter
Auto-refreshes every 30 seconds. Reads ALL data from Lighter API (source of truth).
Session filter: only shows trades from current bot session.
"""
import os, json, time
import pandas as pd
import requests
from datetime import datetime, timezone, timedelta

BOT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BOT_DIR, "logs")
POSITION_FILE = os.path.join(LOG_DIR, "v15_real_positions.json")
SIGNAL_FILE = os.path.join(LOG_DIR, "v15_real_signals.csv")
DASHBOARD_FILE = os.path.join(LOG_DIR, "dashboard_v15_real.html")

LIGHTER_API = "https://mainnet.zklighter.elliot.ai"
ACCOUNT_INDEX = 769611
STARTING_CAPITAL = 90.0
COINS = {"BTC": 1}

# ── Session filter: only count trades AFTER this UTC timestamp ──
# Set this to the bot's start time whenever you restart the bot.
# Current session started: 2026-11-21 12:24 IST = 06:54 UTC
SESSION_START_UTC = "2026-11-21T06:50:00"


def get_mark_prices():
    """Fetch live mark prices for all coins."""
    prices = {}
    try:
        r = requests.get(LIGHTER_API + "/api/v1/orderBookDetails?filter=perp", timeout=10)
        if r.status_code == 200:
            for ob in r.json().get("order_book_details", []):
                sym = ob.get("symbol", "")
                if sym in COINS:
                    prices[sym] = float(ob.get("mark_price", 0))
    except:
        pass
    return prices


def get_lighter_account():
    """Fetch REAL collateral and positions from Lighter API."""
    try:
        r = requests.get(
            LIGHTER_API + f"/api/v1/account?by=index&value={ACCOUNT_INDEX}",
            timeout=10,
        )
        if r.status_code == 200:
            data = r.json()
            for acc in data.get("accounts", []):
                collateral = float(acc.get("collateral", 0))
                positions = []
                for pos in acc.get("positions", []):
                    if float(pos.get("position", 0)) != 0:
                        positions.append(
                            {
                                "market_id": pos.get("market_id"),
                                "size": float(pos.get("position", 0)),
                                "sign": pos.get("sign"),
                                "entry_price": float(pos.get("avg_entry_price", 0)),
                            }
                        )
                return collateral, positions
    except:
        pass
    return None, []


def get_lighter_trades():
    """Fetch trade history from Lighter API and reconstruct round-trips.
    Only returns trades whose ENTRY happened after SESSION_START_UTC.
    """
    session_start_ms = int(
        datetime.fromisoformat(SESSION_START_UTC)
        .replace(tzinfo=timezone.utc)
        .timestamp()
        * 1000
    )

    trades = []
    for sym, mid in COINS.items():
        try:
            r = requests.get(
                LIGHTER_API + "/api/v1/trades",
                params={
                    "sort_by": "timestamp",
                    "limit": 100,
                    "account_index": ACCOUNT_INDEX,
                    "market_id": mid,
                    "sort_dir": "desc",
                },
                timeout=15,
            )
            if r.status_code != 200:
                continue

            fills = sorted(
                r.json().get("trades", []),
                key=lambda x: (
                    x["timestamp"],
                    1 if x.get("taker_position_sign_changed") else 0,
                ),
            )

            pos = None
            exit_pnl = 0.0
            exit_price = 0.0

            for t in fills:
                price = float(t["price"])
                size = float(t["size"])
                ts = int(t["timestamp"])
                we_bid = t.get("bid_account_id") == ACCOUNT_INDEX
                side = "BUY" if we_bid else "SELL"
                pnl_raw = (
                    t.get("bid_account_pnl") if we_bid else t.get("ask_account_pnl")
                )
                pnl = float(pnl_raw) if pnl_raw else None
                sc = t.get("taker_position_sign_changed", False)

                if sc and pnl is None:
                    # New position opened
                    d = "LONG" if side == "BUY" else "SHORT"
                    pos = {
                        "sym": sym,
                        "dir": d,
                        "ep": price,
                        "sz": size,
                        "tq": size * price,
                        "ts": ts,
                    }
                    exit_pnl = 0.0
                elif not sc and pnl is None and pos:
                    # Additional entry fill (averaging in)
                    pos["tq"] += size * price
                    pos["sz"] += size
                    pos["ep"] = pos["tq"] / pos["sz"]
                elif not sc and pnl is not None and pos:
                    # Partial exit fill — accumulate PnL
                    exit_pnl += pnl
                    exit_price = price
                elif sc and pnl is not None and pos:
                    # Final exit fill — close the round-trip
                    exit_pnl += pnl
                    exit_price = price
                    total_pnl = round(exit_pnl, 4)

                    # ── Session filter: skip trades that started before this session ──
                    if pos["ts"] >= session_start_ms:
                        et = datetime.fromtimestamp(
                            pos["ts"] / 1000, tz=timezone.utc
                        )
                        trades.append(
                            {
                                "timestamp": et.isoformat()[:19],
                                "sym": sym,
                                "direction": pos["dir"],
                                "entry_price": round(pos["ep"], 2),
                                "exit_price": round(exit_price, 2),
                                "result": "TP" if total_pnl > 0 else "SL",
                                "pnl": total_pnl,
                                "capital": 0,
                                "conf": "?",
                            }
                        )

                    pos = None
                    exit_pnl = 0.0
        except:
            pass

    trades.sort(key=lambda x: x["timestamp"])
    return trades


def generate():
    # ── Fetch REAL data from Lighter API (source of truth) ──
    lighter_collateral, lighter_positions = get_lighter_account()

    # Load bot state (only for local SL/TP info on open positions)
    state = {"positions": [], "capital": STARTING_CAPITAL}
    if os.path.exists(POSITION_FILE):
        try:
            with open(POSITION_FILE) as f:
                state = json.load(f)
        except:
            pass

    # Capital from Lighter (source of truth)
    capital = (
        lighter_collateral
        if lighter_collateral is not None
        else state.get("capital", STARTING_CAPITAL)
    )
    positions = state.get("positions", [])

    # ── Trades from Lighter API (session-filtered) ──
    lighter_trades = get_lighter_trades()
    trades_df = pd.DataFrame(lighter_trades) if lighter_trades else None

    # ── Derive ALL stats from Lighter trades (not bot state) ──
    total_trades = len(trades_df) if trades_df is not None else 0
    total_wins = 0
    tp_count = sl_count = to_count = 0
    session_pnl = 0.0

    if trades_df is not None and len(trades_df) > 0:
        total_wins = int((trades_df["pnl"] > 0).sum())
        tp_count = int((trades_df["result"].isin(["TP_HIT", "TP"])).sum())
        sl_count = int((trades_df["result"].isin(["SL_HIT", "SL"])).sum())
        to_count = int((trades_df["result"].isin(["TIMEOUT", "TO"])).sum())
        session_pnl = float(trades_df["pnl"].sum())

    wr = total_wins / total_trades * 100 if total_trades > 0 else 0
    avg_pnl = session_pnl / total_trades if total_trades > 0 else 0

    # Overall P&L from collateral (includes any unrealized from previous sessions)
    total_pnl = capital - STARTING_CAPITAL
    ret_pct = (capital / STARTING_CAPITAL - 1) * 100

    # Load signals
    signals_df = None
    if os.path.exists(SIGNAL_FILE):
        try:
            signals_df = pd.read_csv(SIGNAL_FILE)
        except:
            pass

    # Get live mark prices for unrealized P&L
    mark_prices = get_mark_prices()

    # Map market IDs to symbols
    mid_to_sym = {v: k for k, v in COINS.items()}

    # Use LIGHTER positions as source of truth for open positions display
    display_positions = []
    if lighter_positions:
        for lp in lighter_positions:
            sym = mid_to_sym.get(lp["market_id"], "?")
            direction = "LONG" if lp["sign"] == 1 else "SHORT"
            entry = lp["entry_price"]
            local_match = next((p for p in positions if p.get("sym") == sym), None)
            display_positions.append(
                {
                    "sym": sym,
                    "direction": direction,
                    "entry_price": entry,
                    "amount": abs(lp["size"]),
                    "sl_price": local_match.get("sl_price", 0) if local_match else 0,
                    "tp_price": local_match.get("tp_price", 0) if local_match else 0,
                    "conf": local_match.get("conf", 0) if local_match else 0,
                    "entry_time": local_match.get("entry_time", "?")
                    if local_match
                    else "?",
                }
            )
    elif positions:
        display_positions = positions

    # ── Per-coin stats (from session-filtered trades) ──
    coin_stats = {}
    for sym in COINS:
        coin_stats[sym] = {"trades": 0, "wins": 0, "wr": 0, "pnl": 0.0, "signals": 0}

    if trades_df is not None and len(trades_df) > 0 and "sym" in trades_df.columns:
        for sym in trades_df["sym"].unique():
            if sym in coin_stats:
                sub = trades_df[trades_df["sym"] == sym]
                w = int((sub["pnl"] > 0).sum()) if "pnl" in sub.columns else 0
                coin_stats[sym] = {
                    "trades": len(sub),
                    "wins": w,
                    "wr": w / len(sub) * 100 if len(sub) > 0 else 0,
                    "pnl": float(sub["pnl"].sum()) if "pnl" in sub.columns else 0.0,
                }

    if signals_df is not None and len(signals_df) > 0 and "sym" in signals_df.columns:
        for sym in signals_df["sym"].unique():
            if sym in coin_stats:
                coin_stats[sym]["signals"] = len(signals_df[signals_df["sym"] == sym])

    # ── Build positions HTML with live P&L ──
    pos_rows = ""
    total_unrealized = 0
    for p in display_positions:
        sym = p.get("sym", "?")
        direction = p.get("direction", "?")
        entry = p.get("entry_price", 0)
        sl = p.get("sl_price", 0)
        tp = p.get("tp_price", 0)
        conf = p.get("conf", 0)
        amount = p.get("amount", 0)
        entry_time = p.get("entry_time", "?")
        mark = mark_prices.get(sym, entry)
        if direction == "LONG":
            unrealized = (mark - entry) * amount
        else:
            unrealized = (entry - mark) * amount
        total_unrealized += unrealized
        upnl_class = "g" if unrealized >= 0 else "r"
        dir_class = "g" if direction == "LONG" else "r"
        try:
            et = pd.Timestamp(entry_time)
            if et.tzinfo is None:
                et = et.tz_localize("UTC")
            held_min = int(
                (
                    datetime.now(timezone.utc)
                    - et.to_pydatetime().replace(tzinfo=timezone.utc)
                ).total_seconds()
                / 60
            )
        except:
            held_min = 0
        sl_pct = abs(entry - sl) / entry * 100 if entry > 0 else 0
        tp_pct = abs(tp - entry) / entry * 100 if entry > 0 else 0
        pos_rows += f"""<tr>
            <td><b>{sym}</b></td>
            <td class="{dir_class}">{direction}</td>
            <td>{amount}</td>
            <td>${entry:,.2f}</td>
            <td>${mark:,.2f}</td>
            <td class="{upnl_class}">${unrealized:+.3f}</td>
            <td>${sl:,.2f} <span class="dim">(-{sl_pct:.2f}%)</span></td>
            <td>${tp:,.2f} <span class="dim">(+{tp_pct:.2f}%)</span></td>
            <td>{conf}%</td>
            <td>{held_min}m</td>
        </tr>"""
    if not pos_rows:
        pos_rows = '<tr><td colspan="10" class="empty">No open positions — bot is scanning for signals</td></tr>'

    # ── Build trades HTML (last 30) ──
    trade_rows = ""
    if trades_df is not None and len(trades_df) > 0:
        for _, t in trades_df.tail(30).iloc[::-1].iterrows():
            res = t.get("result", "?")
            res_class = (
                "g"
                if res in ("TP_HIT", "TP")
                else ("r" if res in ("SL_HIT", "SL") else "y")
            )
            pnl_val = t.get("pnl", 0)
            pnl_class = "g" if pnl_val > 0 else "r"
            dir_class = "g" if t.get("direction", "") == "LONG" else "r"
            ts = str(t.get("timestamp", ""))[:19]
            trade_rows += f"""<tr>
                <td>{ts}</td>
                <td><b>{t.get('sym','?')}</b></td>
                <td class="{dir_class}">{t.get('direction','?')}</td>
                <td>${t.get('entry_price',0):,.2f}</td>
                <td>${t.get('exit_price',0):,.2f}</td>
                <td class="{res_class}"><b>{res}</b></td>
                <td class="{pnl_class}">${pnl_val:+.3f}</td>
                <td>{t.get('conf','?')}%</td>
            </tr>"""

    # ── Build signals HTML (last 20) ──
    signal_rows = ""
    if signals_df is not None and len(signals_df) > 0:
        for _, s in signals_df.tail(20).iloc[::-1].iterrows():
            dir_class = "g" if s.get("direction", "") == "LONG" else "r"
            action = s.get("action", "?")
            action_class = "g" if action == "TRADE" else "dim"
            ts = str(s.get("timestamp", ""))[:19]
            signal_rows += f"""<tr>
                <td>{ts}</td>
                <td><b>{s.get('sym','?')}</b></td>
                <td class="{dir_class}">{s.get('direction','?')}</td>
                <td>{s.get('conf',0)}%</td>
                <td>${s.get('signal_price',0):,.2f}</td>
                <td class="{action_class}"><b>{action}</b></td>
            </tr>"""

    # ── Per-coin stats HTML ──
    coin_rows = ""
    for sym in COINS:
        cs = coin_stats[sym]
        is_open = any(p.get("sym") == sym for p in display_positions)
        status = (
            '<span class="tag open">OPEN</span>'
            if is_open
            else '<span class="tag idle">IDLE</span>'
        )
        pnl_class = "g" if cs.get("pnl", 0) >= 0 else "r"
        mark = mark_prices.get(sym, 0)
        coin_rows += f"""<tr>
            <td><b>{sym}</b></td>
            <td>${mark:,.2f}</td>
            <td>{cs.get("trades", 0)}</td>
            <td>{cs.get("wins", 0)}</td>
            <td>{cs.get("wr", 0):.0f}%</td>
            <td class="{pnl_class}">${cs.get("pnl", 0):+.2f}</td>
            <td>{cs.get("signals", 0)}</td>
            <td>{status}</td>
        </tr>"""

    # ── Equity curve ──
    equity_points = ""
    if trades_df is not None and len(trades_df) > 1 and "pnl" in trades_df.columns:
        # Build equity from session PnL
        eq = [STARTING_CAPITAL]
        running = STARTING_CAPITAL
        for pnl_val in trades_df["pnl"]:
            running += pnl_val
            eq.append(running)
        max_points = min(len(eq), 200)
        step = max(1, len(eq) // max_points)
        sampled = eq[::step]
        min_eq = min(sampled) * 0.98
        max_eq = max(sampled) * 1.02
        eq_range = max_eq - min_eq if max_eq > min_eq else 1
        svg_points = []
        for i, val in enumerate(sampled):
            x = i / max(len(sampled) - 1, 1) * 780 + 10
            y = 180 - (val - min_eq) / eq_range * 170 + 5
            svg_points.append(f"{x:.0f},{y:.0f}")
        equity_points = " ".join(svg_points)

    cap_class = "g" if capital >= STARTING_CAPITAL else "r"
    upnl_class = "g" if total_unrealized >= 0 else "r"
    session_pnl_class = "g" if session_pnl >= 0 else "r"
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    now_ist = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime(
        "%H:%M:%S IST"
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>V15 REAL — Lighter</title>
<meta http-equiv="refresh" content="30">
<style>
body {{ background:#0d1117; color:#c9d1d9; font-family:'Segoe UI',system-ui,-apple-system,sans-serif; margin:0; padding:15px; }}
h2 {{ color:#58a6ff; margin:15px 0 8px; font-size:15px; letter-spacing:0.5px; }}
.header {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; border-bottom:1px solid #21262d; padding-bottom:10px; }}
.header h1 {{ margin:0; font-size:22px; }}
.header .live {{ color:#3fb950; font-size:12px; animation:pulse 2s infinite; }}
@keyframes pulse {{ 0%,100%{{opacity:1}} 50%{{opacity:0.4}} }}
.top {{ display:flex; gap:12px; flex-wrap:wrap; margin-bottom:15px; }}
.card {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px 16px; min-width:130px; flex:1; }}
.card .label {{ font-size:10px; color:#8b949e; text-transform:uppercase; letter-spacing:1px; }}
.card .value {{ font-size:26px; font-weight:700; margin-top:3px; }}
.card .sub {{ font-size:11px; color:#8b949e; margin-top:2px; }}
.g {{ color:#3fb950; }} .r {{ color:#f85149; }} .y {{ color:#d29922; }} .dim {{ color:#484f58; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; }}
th {{ text-align:left; padding:6px 8px; border-bottom:2px solid #30363d; color:#8b949e; font-size:10px; text-transform:uppercase; letter-spacing:0.5px; }}
td {{ padding:5px 8px; border-bottom:1px solid #21262d; }}
tr:hover {{ background:#161b22; }}
.tag {{ padding:2px 8px; border-radius:4px; font-size:10px; font-weight:600; }}
.tag.open {{ background:#1f6feb33; color:#58a6ff; }}
.tag.idle {{ background:#21262d; color:#484f58; }}
.tag.real {{ background:#f8514933; color:#f85149; border:1px solid #f85149; }}
.empty {{ text-align:center; opacity:0.4; padding:20px; }}
.footer {{ margin-top:15px; font-size:10px; color:#484f58; text-align:center; }}
.config {{ font-size:10px; color:#484f58; background:#161b22; padding:4px 10px; border-radius:4px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:15px; }}
@media(max-width:900px) {{ .grid {{ grid-template-columns:1fr; }} }}
svg {{ background:#161b22; border-radius:8px; border:1px solid #30363d; }}
</style></head><body>
<div class="header">
    <div>
        <h1>⚡ V15 REAL Lighter Trader</h1>
        <span class="config">BTC | conf58 RR1:3 | SL=0.5×ATR TP=1.5×ATR MC=8 | $90 USDC | Native SL/TP + OCO</span>
    </div>
    <div style="text-align:right">
        <span class="tag real">🔴 REAL MONEY</span><br>
        <span class="live">● LIVE</span> <span class="dim">{now_ist}</span>
    </div>
</div>
<div class="top">
    <div class="card">
        <div class="label">Portfolio</div>
        <div class="value {cap_class}">${capital:,.2f}</div>
        <div class="sub">Started: ${STARTING_CAPITAL:.0f} | Ret: {ret_pct:+.1f}%</div>
    </div>
    <div class="card">
        <div class="label">Unrealized P&L</div>
        <div class="value {upnl_class}">${total_unrealized:+.2f}</div>
        <div class="sub">{len(display_positions)} open position{'s' if len(display_positions) != 1 else ''}</div>
    </div>
    <div class="card">
        <div class="label">Closed Trades</div>
        <div class="value">{total_trades}</div>
        <div class="sub">TP:{tp_count} SL:{sl_count} TO:{to_count}</div>
    </div>
    <div class="card">
        <div class="label">Win Rate</div>
        <div class="value">{wr:.1f}%</div>
        <div class="sub">{total_wins}W / {total_trades - total_wins}L</div>
    </div>
    <div class="card">
        <div class="label">Session P&L</div>
        <div class="value {session_pnl_class}">${session_pnl:+.2f}</div>
        <div class="sub">Avg: ${avg_pnl:.3f}/trade</div>
    </div>
</div>
<h2>📌 Open Positions ({len(display_positions)}) — Native SL/TP on Lighter</h2>
<table>
<tr><th>Coin</th><th>Side</th><th>Size</th><th>Entry</th><th>Mark</th><th>Unreal P&L</th><th>SL Trigger</th><th>TP Trigger</th><th>Conf</th><th>Held</th></tr>
{pos_rows}
</table>
<div class="grid">
<div>
<h2>📊 Per-Coin Performance (This Session)</h2>
<table>
<tr><th>Coin</th><th>Mark</th><th>Trades</th><th>Wins</th><th>WR%</th><th>Net P&L</th><th>Signals</th><th>Status</th></tr>
{coin_rows}
</table>
</div>
<div>
{"<h2>📈 Equity Curve</h2>" + '<svg width="800" height="190" viewBox="0 0 800 190"><polyline fill="none" stroke="#58a6ff" stroke-width="1.5" points="' + equity_points + '"/><line x1="10" y1="185" x2="790" y2="185" stroke="#21262d" stroke-width="0.5"/></svg>' if equity_points else "<h2>📈 Equity Curve</h2><div class='empty'>Waiting for trades...</div>"}
</div>
</div>
<h2>📜 Recent Trades — This Session (Last 30)</h2>
<table>
<tr><th>Time (UTC)</th><th>Coin</th><th>Dir</th><th>Entry</th><th>Exit</th><th>Result</th><th>P&L</th><th>Conf</th></tr>
{trade_rows if trade_rows else '<tr><td colspan="8" class="empty">No trades yet — waiting for first signal</td></tr>'}
</table>
<h2>📡 Recent Signals (Last 20)</h2>
<table>
<tr><th>Time</th><th>Coin</th><th>Dir</th><th>Conf</th><th>Price</th><th>Action</th></tr>
{signal_rows if signal_rows else '<tr><td colspan="6" class="empty">No signals yet — ML scanning every 5 min</td></tr>'}
</table>
<div class="footer">
V15 REAL Lighter Trader | BTC × $90 USDC | Native SL/TP + OCO | 0% Fees<br>
Session since: {SESSION_START_UTC} UTC | Generated: {now_utc} ({now_ist}) | Auto-refresh: 30s
</div>
</body></html>"""

    with open(DASHBOARD_FILE, "w") as f:
        f.write(html)


if __name__ == "__main__":
    print("V15 REAL Dashboard — refreshing every 30s")
    print(f"Session filter: only trades after {SESSION_START_UTC} UTC")
    print("View at: http://YOUR_HOST:8080/dashboard_v15_real.html")
    while True:
        try:
            generate()
        except Exception as e:
            print(f"Dashboard error: {e}")
            import traceback

            traceback.print_exc()
        time.sleep(30)
