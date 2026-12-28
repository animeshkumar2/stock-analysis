#!/usr/bin/env python3
"""
Trading Dashboard — All 3 Strategies
=====================================
Run: streamlit run dashboard.py
"""
import os
import streamlit as st
import pandas as pd
import subprocess
import json
import time
from datetime import datetime

# ─── Config ───
VPS_HOST = os.environ.get("VPS_HOST", "")
VPS_USER = os.environ.get("VPS_USER", "root")
VPS_PASS = os.environ.get("VPS_PASS", "")

BTST_POS = "/opt/openalgo/strategies/scripts/state/positions.json"
BTST_LOG = "/opt/openalgo/strategies/scripts/state/trade_log.csv"
RSI_POS = "/opt/openalgo-crypto/strategies/scripts/state/crypto_rsi/positions.json"
RSI_LOG = "/opt/openalgo-crypto/strategies/scripts/state/crypto_rsi/trade_log.csv"
MOMBB_POS = "/opt/openalgo-crypto/strategies/scripts/state/crypto_mombb/positions.json"
MOMBB_LOG = "/opt/openalgo-crypto/strategies/scripts/state/crypto_mombb/trade_log.csv"

CRYPTO_CV = {"BTCUSDFUT": 0.001, "ETHUSDFUT": 0.01}

# ─── Page Config ───
st.set_page_config(page_title="Trading Dashboard", page_icon="📊", layout="wide")

# ─── Helpers ───
def ssh_cmd(cmd):
    result = subprocess.run(
        ["sshpass", "-p", VPS_PASS, "ssh", "-o", "StrictHostKeyChecking=no",
         "-o", "ConnectTimeout=10", f"{VPS_USER}@{VPS_HOST}", cmd],
        capture_output=True, text=True, timeout=20
    )
    return result.stdout.strip()


@st.cache_data(ttl=300)
def fetch_all_data():
    cmd = (
        f'echo "===BTST_POS===" ; cat {BTST_POS} 2>/dev/null ; echo ; '
        f'echo "===BTST_LOG===" ; cat {BTST_LOG} 2>/dev/null ; echo ; '
        f'echo "===RSI_POS===" ; cat {RSI_POS} 2>/dev/null ; echo ; '
        f'echo "===RSI_LOG===" ; cat {RSI_LOG} 2>/dev/null ; echo ; '
        f'echo "===MOMBB_POS===" ; cat {MOMBB_POS} 2>/dev/null ; echo ; '
        f'echo "===MOMBB_LOG===" ; cat {MOMBB_LOG} 2>/dev/null ; echo ; '
        f'echo "===TIME===" ; TZ=Asia/Kolkata date "+%Y-%m-%d %H:%M:%S %Z (%A)"'
    )
    raw = ssh_cmd(cmd)
    sections = {}
    current_key = None
    current_lines = []
    for line in raw.split("\n"):
        if line.startswith("===") and line.endswith("==="):
            if current_key:
                sections[current_key] = "\n".join(current_lines)
            current_key = line.strip("=")
            current_lines = []
        else:
            current_lines.append(line)
    if current_key:
        sections[current_key] = "\n".join(current_lines)
    return sections


def parse_json(text):
    text = text.strip()
    if not text or text == "[]":
        return []
    try:
        return json.loads(text)
    except:
        return []


def parse_csv(text):
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if len(lines) < 2:
        return []
    headers = lines[0].split(",")
    rows = []
    for line in lines[1:]:
        vals = line.split(",")
        if len(vals) >= len(headers):
            rows.append(dict(zip(headers, vals)))
    return rows


@st.cache_data(ttl=300)
def fetch_nse_prices(symbols):
    prices = {}
    try:
        import yfinance as yf
        for sym in symbols:
            try:
                t = yf.Ticker(f"{sym}.NS")
                h = t.history(period="2d")
                if not h.empty:
                    prices[sym] = float(h["Close"].dropna().iloc[-1])
            except:
                pass
    except ImportError:
        pass
    return prices


@st.cache_data(ttl=300)
def fetch_crypto_prices(symbols):
    COIN_MAP = {
        "BTCUSDFUT": "bitcoin", "ETHUSDFUT": "ethereum", "SOLUSDFUT": "solana",
        "XRPUSDFUT": "ripple", "AVAXUSDFUT": "avalanche-2", "ADAUSDFUT": "cardano",
        "DOGEUSDFUT": "dogecoin", "LINKUSDFUT": "chainlink", "DOTUSDFUT": "polkadot",
        "NEARUSDFUT": "near", "SUIUSDFUT": "sui", "INJUSDFUT": "injective-protocol",
        "ARBUSDFUT": "arbitrum", "APTUSDFUT": "aptos",
    }
    prices = {}
    try:
        import requests
        ids = ",".join(set(COIN_MAP.get(s, "") for s in symbols if COIN_MAP.get(s)))
        if ids:
            r = requests.get(f"https://api.coingecko.com/api/v3/simple/price?ids={ids}&vs_currencies=usd", timeout=10)
            data = r.json()
            for sym in symbols:
                cg_id = COIN_MAP.get(sym, "")
                if cg_id and cg_id in data:
                    prices[sym] = data[cg_id]["usd"]
    except:
        pass
    return prices


def get_cv(sym):
    return CRYPTO_CV.get(sym, 1.0)


# ─── Main Dashboard ───
st.title("📊 Trading Dashboard")

# Refresh button
col_r1, col_r2 = st.columns([6, 1])
with col_r2:
    if st.button("🔄 Refresh"):
        st.cache_data.clear()

try:
    sections = fetch_all_data()
except Exception as e:
    st.error(f"Failed to connect to server: {e}")
    st.stop()

server_time = sections.get("TIME", "").strip().split("\n")[-1] if sections.get("TIME") else "Unknown"
st.caption(f"Server: {server_time} | Auto-refreshes every 5 min")

# ═══════════════════════════════════════════════════════════════════
# BTST STOCKS
# ═══════════════════════════════════════════════════════════════════
st.header("🇮🇳 BTST Stocks (Momentum + BB)")

btst_positions = parse_json(sections.get("BTST_POS", ""))
btst_trades = parse_csv(sections.get("BTST_LOG", ""))
btst_sells = [t for t in btst_trades if t.get("action") == "SELL"]
btst_buys = [t for t in btst_trades if t.get("action") == "BUY"]

# Closed P&L
btst_closed_pnl = sum(float(t.get("pnl_rs", 0)) for t in btst_sells)

# Open positions with live prices
btst_open_pnl = 0
if btst_positions:
    nse_syms = [p["symbol"] for p in btst_positions]
    nse_prices = fetch_nse_prices(nse_syms)

    open_data = []
    for p in btst_positions:
        sym = p["symbol"]
        entry = p["entry_price"]
        qty = p["qty"]
        now = nse_prices.get(sym, 0)
        if now > 0:
            pnl = qty * (now - entry)
            pct = (now / entry - 1) * 100
            btst_open_pnl += pnl
            sl_status = "✅ SAFE" if now > p.get("sl_price", 0) else "⚠️ NEAR SL"
            invested = p.get("invested", qty * entry)
            current_val = qty * now
            open_data.append({
                "Symbol": sym, "Entry": f"₹{entry:.2f}", "Current": f"₹{now:.2f}",
                "Qty": qty, "Invested": f"₹{invested:,.0f}", "Current Value": f"₹{current_val:,.0f}",
                "P&L": f"₹{pnl:+,.0f}", "P&L%": f"{pct:+.1f}%",
                "SL": f"₹{p.get('sl_price', 0):.2f}", "Status": sl_status,
                "Since": p.get("entry_date", ""), "Tier": p.get("tier", "NORMAL"),
            })
        else:
            invested = p.get("invested", qty * entry)
            open_data.append({
                "Symbol": sym, "Entry": f"₹{entry:.2f}", "Current": "N/A",
                "Qty": qty, "Invested": f"₹{invested:,.0f}", "Current Value": "N/A",
                "P&L": "N/A", "P&L%": "N/A",
                "SL": f"₹{p.get('sl_price', 0):.2f}", "Status": "⚠️",
                "Since": p.get("entry_date", ""), "Tier": p.get("tier", "NORMAL"),
            })

btst_total = btst_closed_pnl + btst_open_pnl

# Metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total P&L", f"₹{btst_total:+,.0f}")
c2.metric("Closed P&L", f"₹{btst_closed_pnl:+,.0f}", f"{len(btst_sells)} trades")
c3.metric("Open P&L", f"₹{btst_open_pnl:+,.0f}", f"{len(btst_positions)} positions")
c4.metric("Win Rate", f"{sum(1 for t in btst_sells if float(t.get('pnl_rs',0))>0)}/{len(btst_sells)}" if btst_sells else "N/A")

# Open positions table
if btst_positions and open_data:
    st.subheader("Open Positions")
    df_open = pd.DataFrame(open_data)
    st.dataframe(df_open, use_container_width=True, hide_index=True)

# Closed trades table
if btst_sells:
    st.subheader("Closed Trades")
    closed_data = []
    for t in reversed(btst_sells):
        pnl = float(t.get("pnl_rs", 0))
        invested = float(t.get("invested", 0))
        exit_price = float(t.get("price", 0))
        qty = int(t.get("qty", 0))
        result_val = qty * exit_price if exit_price > 0 else invested + pnl
        closed_data.append({
            "Date": t.get("date", ""),
            "Symbol": t.get("symbol", ""),
            "Entry": f"₹{float(t.get('price', 0)):.2f}",
            "Qty": qty,
            "Invested": f"₹{invested:,.0f}",
            "Exit Value": f"₹{result_val:,.0f}",
            "P&L": f"₹{pnl:+,.0f}",
            "P&L%": f"{float(t.get('pnl_pct', 0)):+.1f}%",
            "Reason": t.get("reason", ""),
            "Held": f"{t.get('days_held', '')}d",
            "Result": "🟢 WIN" if pnl > 0 else "🔴 LOSS",
        })
    st.dataframe(pd.DataFrame(closed_data), use_container_width=True, hide_index=True)

# All trades (buys + sells)
if btst_trades:
    with st.expander(f"📋 Full Trade Log ({len(btst_trades)} entries)"):
        st.dataframe(pd.DataFrame(btst_trades), use_container_width=True, hide_index=True)

st.divider()

# ═══════════════════════════════════════════════════════════════════
# CRYPTO RSI BOUNCE
# ═══════════════════════════════════════════════════════════════════
st.header("₿ Crypto RSI Bounce")

rsi_positions = parse_json(sections.get("RSI_POS", ""))
rsi_trades = parse_csv(sections.get("RSI_LOG", ""))
rsi_sells = [t for t in rsi_trades if t.get("action") == "SELL"]

rsi_closed_pnl = sum(float(t.get("pnl_usd", 0)) for t in rsi_sells)

# Open positions
rsi_open_pnl = 0
rsi_open_data = []
if rsi_positions:
    crypto_syms = [p["symbol"] for p in rsi_positions]
    crypto_prices = fetch_crypto_prices(crypto_syms)
    for p in rsi_positions:
        sym = p["symbol"]
        entry = p["entry_price"]
        qty = p["qty"]
        cv = get_cv(sym)
        now = crypto_prices.get(sym, 0)
        if now > 0:
            pnl = qty * cv * (now - entry)
            pct = (now / entry - 1) * 100
            rsi_open_pnl += pnl
            rsi_open_data.append({
                "Symbol": sym, "Entry": f"${entry:,.4f}", "Current": f"${now:,.4f}",
                "Qty": qty, "Invested": f"${qty * cv * entry:,.2f}",
                "Current Value": f"${qty * cv * now:,.2f}",
                "P&L": f"${pnl:+.2f}", "P&L%": f"{pct:+.1f}%",
                "Since": p.get("entry_date", ""),
            })

rsi_total = rsi_closed_pnl + rsi_open_pnl

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total P&L", f"${rsi_total:+.2f}")
c2.metric("Closed P&L", f"${rsi_closed_pnl:+.2f}", f"{len(rsi_sells)} trades")
c3.metric("Open P&L", f"${rsi_open_pnl:+.2f}", f"{len(rsi_positions)} positions")
wins = sum(1 for t in rsi_sells if float(t.get("pnl_usd", 0)) > 0)
c4.metric("Win Rate", f"{wins}/{len(rsi_sells)} ({wins/len(rsi_sells)*100:.0f}%)" if rsi_sells else "N/A")

if rsi_open_data:
    st.subheader("Open Positions")
    st.dataframe(pd.DataFrame(rsi_open_data), use_container_width=True, hide_index=True)

if rsi_sells:
    st.subheader("Closed Trades")
    rsi_closed_data = []
    for t in reversed(rsi_sells):
        pnl = float(t.get("pnl_usd", 0))
        rsi_closed_data.append({
            "Date": t.get("date", ""),
            "Symbol": t.get("symbol", ""),
            "P&L": f"${pnl:+.2f}",
            "P&L%": f"{float(t.get('pnl_pct', 0)):+.1f}%",
            "Reason": t.get("reason", "")[:30],
            "Held": f"{t.get('days_held', '')}d",
            "Result": "🟢 WIN" if pnl > 0 else "🔴 LOSS",
        })
    st.dataframe(pd.DataFrame(rsi_closed_data), use_container_width=True, hide_index=True)

st.divider()

# ═══════════════════════════════════════════════════════════════════
# CRYPTO MOM+BB
# ═══════════════════════════════════════════════════════════════════
st.header("₿ Crypto Mom+BB")

mombb_positions = parse_json(sections.get("MOMBB_POS", ""))
mombb_trades = parse_csv(sections.get("MOMBB_LOG", ""))
mombb_sells = [t for t in mombb_trades if t.get("action") == "SELL"]

mombb_closed_pnl = sum(float(t.get("pnl_usd", 0)) for t in mombb_sells)

mombb_open_pnl = 0
mombb_open_data = []
if mombb_positions:
    crypto_syms2 = [p["symbol"] for p in mombb_positions]
    crypto_prices2 = fetch_crypto_prices(crypto_syms2)
    for p in mombb_positions:
        sym = p["symbol"]
        entry = p["entry_price"]
        qty = p["qty"]
        cv = get_cv(sym)
        now = crypto_prices2.get(sym, 0)
        if now > 0:
            pnl = qty * cv * (now - entry)
            pct = (now / entry - 1) * 100
            mombb_open_pnl += pnl
            mombb_open_data.append({
                "Symbol": sym, "Entry": f"${entry:,.4f}", "Current": f"${now:,.4f}",
                "Qty": qty, "Invested": f"${qty * cv * entry:,.2f}",
                "Current Value": f"${qty * cv * now:,.2f}",
                "P&L": f"${pnl:+.2f}", "P&L%": f"{pct:+.1f}%",
                "Since": p.get("entry_date", ""),
            })

mombb_total = mombb_closed_pnl + mombb_open_pnl

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total P&L", f"${mombb_total:+.2f}")
c2.metric("Closed P&L", f"${mombb_closed_pnl:+.2f}", f"{len(mombb_sells)} trades")
c3.metric("Open P&L", f"${mombb_open_pnl:+.2f}", f"{len(mombb_positions)} positions")
c4.metric("Trades", f"{len(mombb_trades)}")

if mombb_open_data:
    st.subheader("Open Positions")
    st.dataframe(pd.DataFrame(mombb_open_data), use_container_width=True, hide_index=True)

if mombb_sells:
    st.subheader("Closed Trades")
    mombb_closed_data = []
    for t in reversed(mombb_sells):
        pnl = float(t.get("pnl_usd", 0))
        mombb_closed_data.append({
            "Date": t.get("date", ""),
            "Symbol": t.get("symbol", ""),
            "P&L": f"${pnl:+.2f}",
            "Reason": t.get("reason", ""),
            "Result": "🟢 WIN" if pnl > 0 else "🔴 LOSS",
        })
    st.dataframe(pd.DataFrame(mombb_closed_data), use_container_width=True, hide_index=True)
else:
    st.info("No closed trades yet" if not mombb_positions else "")

st.divider()

# ═══════════════════════════════════════════════════════════════════
# GRAND SUMMARY
# ═══════════════════════════════════════════════════════════════════
st.header("📈 Grand Summary")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("🇮🇳 BTST Stocks", f"₹{btst_total:+,.0f}",
              f"{len(btst_sells)} closed + {len(btst_positions)} open")
with col2:
    st.metric("₿ RSI Bounce", f"${rsi_total:+.2f}",
              f"{len(rsi_sells)} closed + {len(rsi_positions)} open")
with col3:
    st.metric("₿ Mom+BB", f"${mombb_total:+.2f}",
              f"{len(mombb_sells)} closed + {len(mombb_positions)} open")

# Strategy parameters
with st.expander("⚙️ Strategy Parameters"):
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown("""
        **BTST Stocks**
        - Momentum: 126-day
        - BB(20, 1.5) close-confirmed
        - SL: -5% | Hold: 5 weekdays
        - Normal: ₹20K | HC: ₹60K
        - Max positions: 5
        - Schedule: Mon-Fri 09:00-15:35
        """)
    with p2:
        st.markdown("""
        **Crypto RSI Bounce**
        - RSI(2) < 10 + above SMA(200)
        - Exit: RSI(2) > 65 or 7 days
        - Emergency SL: -15%
        - Sizing: ~$100/trade (equal)
        - Max positions: 3
        - Schedule: 24/7, scan every 4h
        """)
    with p3:
        st.markdown("""
        **Crypto Mom+BB**
        - 30-day momentum top-5
        - BB(20, 1.5) breakout
        - SL: -5% | Hold: 5 days
        - Sizing: ~$200/trade (equal)
        - Max positions: 3
        - Schedule: 24/7, scan every 4h
        """)

# Server info
with st.expander("🖥️ Server Info"):
    st.code(f"""
Server: {VPS_HOST} (Contabo VPS)
OpenAlgo Stocks: port 5000
OpenAlgo Crypto: port 5001
Cron: auto_login.py at 08:50 IST (Mon-Fri)
Cron: update_duckdb.py at 16:00 IST (Mon-Fri)
Mode: ANALYZE (paper trading)
    """)

# Auto-refresh
st.markdown("""
<meta http-equiv="refresh" content="300">
""", unsafe_allow_html=True)
