#!/usr/bin/env python3
"""
Live P&L Checker — All 3 Deployed Strategies
=============================================
Connects to Contabo VPS, reads positions & trade logs,
fetches live prices, computes P&L.

Usage: python check_pnl.py
"""

import json
import os
import subprocess
import sys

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

# Contract value multipliers for crypto
CRYPTO_CV = {"BTCUSDFUT": 0.001, "ETHUSDFUT": 0.01}


def ssh_cmd(cmd):
    """Run a command on the VPS via SSH."""
    result = subprocess.run(
        ["sshpass", "-p", VPS_PASS, "ssh",
         "-o", "StrictHostKeyChecking=no",
         "-o", "ConnectTimeout=10",
         f"{VPS_USER}@{VPS_HOST}", cmd],
        capture_output=True, text=True, timeout=20
    )
    return result.stdout.strip()


def fetch_server_data():
    """Fetch all positions and trade logs from VPS in one SSH call."""
    cmd = (
        f'echo "===BTST_POS===" ; cat {BTST_POS} 2>/dev/null ; echo ; '
        f'echo "===BTST_LOG===" ; cat {BTST_LOG} 2>/dev/null ; echo ; '
        f'echo "===RSI_POS===" ; cat {RSI_POS} 2>/dev/null ; echo ; '
        f'echo "===RSI_LOG===" ; cat {RSI_LOG} 2>/dev/null ; echo ; '
        f'echo "===MOMBB_POS===" ; cat {MOMBB_POS} 2>/dev/null ; echo ; '
        f'echo "===MOMBB_LOG===" ; cat {MOMBB_LOG} 2>/dev/null ; echo ; '
        f'echo "===SERVICES===" ; '
        f'TZ=Asia/Kolkata date "+%Y-%m-%d %H:%M %Z (%A)"'
    )
    return ssh_cmd(cmd)


def parse_sections(raw):
    """Split SSH output into sections."""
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
    """Parse JSON from text, return [] on failure."""
    text = text.strip()
    if not text or text == "[]":
        return []
    try:
        return json.loads(text)
    except:
        return []


def parse_csv_trades(text):
    """Parse trade log CSV into list of dicts."""
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if len(lines) < 2:
        return []
    headers = lines[0].split(",")
    trades = []
    for line in lines[1:]:
        vals = line.split(",")
        if len(vals) >= len(headers):
            trades.append(dict(zip(headers, vals)))
    return trades


def fetch_nse_prices(symbols):
    """Fetch NSE stock prices via yfinance."""
    prices = {}
    try:
        import yfinance as yf
        for sym in symbols:
            for suffix in [".NS", ".BO"]:
                try:
                    t = yf.Ticker(f"{sym}{suffix}")
                    fi = t.fast_info
                    p = fi.get("lastPrice", 0) or fi.get("regularMarketPrice", 0)
                    if p and p > 0:
                        prices[sym] = float(p)
                        break
                except:
                    pass
            if sym not in prices:
                try:
                    h = yf.Ticker(f"{sym}.NS").history(period="5d")
                    if not h.empty:
                        p = float(h["Close"].dropna().iloc[-1])
                        if p > 0:
                            prices[sym] = p
                except:
                    pass
    except ImportError:
        print("  ⚠ yfinance not installed. Run: pip install yfinance")
    return prices


def fetch_crypto_prices(symbols):
    """Fetch crypto prices via CoinGecko."""
    COIN_MAP = {
        "BTCUSDFUT": "bitcoin", "ETHUSDFUT": "ethereum", "SOLUSDFUT": "solana",
        "BNBUSDFUT": "binancecoin", "XRPUSDFUT": "ripple", "AVAXUSDFUT": "avalanche-2",
        "ADAUSDFUT": "cardano", "DOGEUSDFUT": "dogecoin", "LINKUSDFUT": "chainlink",
        "DOTUSDFUT": "polkadot", "NEARUSDFUT": "near", "SUIUSDFUT": "sui",
        "INJUSDFUT": "injective-protocol", "ARBUSDFUT": "arbitrum", "APTUSDFUT": "aptos",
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
    except Exception as e:
        print(f"  ⚠ CoinGecko error: {e}")
    return prices


def get_cv(sym):
    return CRYPTO_CV.get(sym, 1.0)


def main():
    print("Fetching data from Contabo VPS...", flush=True)
    raw = fetch_server_data()
    sections = parse_sections(raw)
    
    # Debug: show raw section keys found
    if not any(sections.get(k) for k in ["BTST_POS", "BTST_LOG", "RSI_POS", "RSI_LOG"]):
        print("  ⚠ DEBUG: No data parsed from server. Raw output preview:")
        print(f"  {raw[:500]}")
        print(f"  Sections found: {list(sections.keys())}")
        print()

    # Parse server time
    services = sections.get("SERVICES", "")
    server_time = services.split("\n")[-1] if services else "unknown"

    print()
    print("=" * 100)
    print(f"  ALL 3 STRATEGIES — LIVE P&L")
    print(f"  Server: {server_time}")
    print("=" * 100)

    # ═══ BTST STOCKS ═══
    btst_positions = parse_json(sections.get("BTST_POS", ""))
    btst_trades = parse_csv_trades(sections.get("BTST_LOG", ""))
    btst_sells = [t for t in btst_trades if t.get("action") == "SELL"]

    # Closed P&L
    btst_closed_pnl = 0
    print("\n  STRATEGY 1: BTST STOCKS (Analyze mode)")
    print("  " + "─" * 95)

    if btst_sells:
        print(f"  CLOSED ({len(btst_sells)} trades):")
        for t in btst_sells:
            sym = t["symbol"]
            entry = float(t.get("price", 0))
            qty = int(t.get("qty", 0))
            pnl_rs = float(t.get("pnl_rs", 0))
            pnl_pct = float(t.get("pnl_pct", 0))
            btst_closed_pnl += pnl_rs
            icon = "🟢" if pnl_rs > 0 else "🔴"
            print(f"    {icon} {sym:<14} {t.get('reason',''):>10}  {pnl_pct:>+6.1f}%  ₹{pnl_rs:>+8,.0f}  ({t.get('date','')})")
        print(f"    Closed total: ₹{btst_closed_pnl:>+,.0f}")
    else:
        print("  No closed trades yet")

    # Open positions
    if btst_positions:
        nse_syms = [p["symbol"] for p in btst_positions]
        print(f"\n  OPEN ({len(btst_positions)} positions):")
        nse_prices = fetch_nse_prices(nse_syms)

        btst_open_pnl = 0
        for p in btst_positions:
            sym = p["symbol"]
            entry = p["entry_price"]
            qty = p["qty"]
            invested = p["invested"]
            now = nse_prices.get(sym, 0)
            if now > 0:
                pnl = qty * (now - entry)
                pct = (now / entry - 1) * 100
                btst_open_pnl += pnl
                icon = "🟢" if pnl > 0 else "🔴"
                sl_dist = (now / p["sl_price"] - 1) * 100
                sl_tag = "SAFE" if now > p["sl_price"] else "⚠️ BELOW SL"
                print(f"    {icon} {sym:<14} ₹{entry:>8.2f} → ₹{now:>8.2f}  {pct:>+6.1f}%  ₹{pnl:>+8,.0f}  SL:{sl_tag}")
            else:
                print(f"    ⚠️  {sym:<14} ₹{entry:>8.2f} → price unavailable")
        print(f"    Open total: ₹{btst_open_pnl:>+,.0f}")
        btst_total = btst_closed_pnl + btst_open_pnl
    else:
        btst_open_pnl = 0
        btst_total = btst_closed_pnl
        print("  No open positions")

    print(f"\n  ► BTST TOTAL: ₹{btst_total:>+,.0f}")

    # ═══ CRYPTO RSI BOUNCE ═══
    rsi_positions = parse_json(sections.get("RSI_POS", ""))
    rsi_trades = parse_csv_trades(sections.get("RSI_LOG", ""))
    rsi_sells = [t for t in rsi_trades if t.get("action") == "SELL"]

    print("\n  STRATEGY 2: CRYPTO RSI BOUNCE (Analyze mode)")
    print("  " + "─" * 95)

    rsi_closed_pnl = 0
    if rsi_sells:
        print(f"  CLOSED ({len(rsi_sells)} trades):")
        for t in rsi_sells:
            pnl = float(t.get("pnl_usd", 0))
            pct = float(t.get("pnl_pct", 0))
            rsi_closed_pnl += pnl
            icon = "🟢" if pnl > 0 else "🔴"
            print(f"    {icon} {t['symbol']:<12} {pct:>+6.1f}%  ${pnl:>+7.2f}  {t.get('reason','')[:25]}  ({t.get('date','')})")
        print(f"    Closed total: ${rsi_closed_pnl:>+.2f}")
    else:
        print("  No closed trades")

    rsi_open_pnl = 0
    if rsi_positions:
        crypto_syms = [p["symbol"] for p in rsi_positions]
        crypto_prices = fetch_crypto_prices(crypto_syms)

        print(f"\n  OPEN ({len(rsi_positions)} positions):")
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
                icon = "🟢" if pnl > 0 else "🔴"
                print(f"    {icon} {sym:<14} ${entry:>10.4f} → ${now:>10.4f}  {pct:>+6.1f}%  ${pnl:>+7.2f}  (since {p['entry_date']})")
            else:
                print(f"    ⚠️  {sym:<14} ${entry:>10.4f} → price unavailable")
        print(f"    Open total: ${rsi_open_pnl:>+.2f}")

    rsi_total = rsi_closed_pnl + rsi_open_pnl
    print(f"\n  ► RSI BOUNCE TOTAL: ${rsi_total:>+.2f}")

    # ═══ CRYPTO MOM+BB ═══
    mombb_positions = parse_json(sections.get("MOMBB_POS", ""))
    mombb_trades = parse_csv_trades(sections.get("MOMBB_LOG", ""))
    mombb_sells = [t for t in mombb_trades if t.get("action") == "SELL"]

    print("\n  STRATEGY 3: CRYPTO MOM+BB (Analyze mode)")
    print("  " + "─" * 95)

    mombb_closed_pnl = 0
    if mombb_sells:
        print(f"  CLOSED ({len(mombb_sells)} trades):")
        for t in mombb_sells:
            pnl = float(t.get("pnl_usd", 0))
            mombb_closed_pnl += pnl
            icon = "🟢" if pnl > 0 else "🔴"
            print(f"    {icon} {t['symbol']:<12} ${pnl:>+7.2f}  ({t.get('date','')})")
        print(f"    Closed total: ${mombb_closed_pnl:>+.2f}")

    mombb_open_pnl = 0
    if mombb_positions:
        crypto_syms2 = [p["symbol"] for p in mombb_positions]
        crypto_prices2 = fetch_crypto_prices(crypto_syms2)

        print(f"  OPEN ({len(mombb_positions)} positions):")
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
                icon = "🟢" if pnl > 0 else "🔴"
                print(f"    {icon} {sym:<14} ${entry:>10.4f} → ${now:>10.4f}  {pct:>+6.1f}%  ${pnl:>+7.2f}")
            else:
                print(f"    ⚠️  {sym:<14} ${entry} → price unavailable")
        print(f"    Open total: ${mombb_open_pnl:>+.2f}")
    else:
        print("  No positions")

    mombb_total = mombb_closed_pnl + mombb_open_pnl
    print(f"\n  ► MOM+BB TOTAL: ${mombb_total:>+.2f}")

    # ═══ GRAND TOTAL ═══
    print("\n  " + "=" * 95)
    print("  GRAND TOTAL")
    print("  " + "=" * 95)
    print(f"  BTST Stocks:    ₹{btst_total:>+,.0f}  ({len(btst_sells)} closed + {len(btst_positions)} open)")
    print(f"  RSI Bounce:     ${rsi_total:>+.2f}  ({len(rsi_sells)} closed + {len(rsi_positions)} open)")
    print(f"  Mom+BB:         ${mombb_total:>+.2f}  ({len(mombb_sells)} closed + {len(mombb_positions)} open)")
    print("  " + "=" * 95)


if __name__ == "__main__":
    main()
