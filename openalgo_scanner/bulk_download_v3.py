#!/usr/bin/env python3
"""Bulk download ALL NSE stocks into Historify DuckDB. v3 — tested and working."""
import json, time, sys
from datetime import datetime
import duckdb, pandas as pd, requests, requests.utils

TOKEN = "eyJ0eXAiOiJKV1QiLCJrZXlfaWQiOiJza192MS4wIiwiYWxnIjoiSFMyNTYifQ.eyJzdWIiOiI1VENCM0wiLCJqdGkiOiI2YTI2YjNlMmJkODYyODdjZWRhZDYxMTgiLCJpc011bHRpQ2xpZW50IjpmYWxzZSwiaXNQbHVzUGxhbiI6ZmFsc2UsImlzRXh0ZW5kZWQiOnRydWUsImlhdCI6MTc4MDkyMTMxNCwiaXNzIjoidWRhcGktZ2F0ZXdheS1zZXJ2aWNlIiwiZXhwIjoxODEyNDkyMDAwfQ.gZACVDwdTplmvmjY7Xfu4iist44YQH3SbS3WYDdoLhs"
BASE = "https://api.upstox.com/v2"
HEADERS = {"Accept": "application/json", "Authorization": f"Bearer {TOKEN}"}
DB = "/Users/ANKUMAR2503/openalgo/db/historify.duckdb"

with open("/Users/ANKUMAR2503/stock-analysis/agent_upstox/data/instruments.json") as f:
    instruments = json.load(f).get("instruments", {})
with open("/Users/ANKUMAR2503/stock-analysis/openalgo_scanner/nse_universe.txt") as f:
    universe = [l.strip() for l in f if l.strip() and l.strip() in instruments]

print(f"Universe: {len(universe)} stocks")

# Open DuckDB ONCE — keep connection open throughout
conn = duckdb.connect(DB)
print(f"DuckDB connected ✓")

ok = 0; fail = 0; skip = 0; total_rec = 0
t0 = time.time()

for i, sym in enumerate(universe):
    if (i+1) % 100 == 0:
        elapsed = time.time() - t0
        rate = (i+1) / elapsed
        left = (len(universe) - i - 1) / rate / 60
        print(f"  [{i+1}/{len(universe)}] {ok} ok, {fail} fail, {skip} skip | {rate:.1f}/s | ~{left:.0f}m left | {total_rec:,} rec", flush=True)

    key = instruments[sym]
    url = f"{BASE}/historical-candle/{requests.utils.quote(key, safe='')}/day/2026-10-17/2024-08-08"
    
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 429:
            time.sleep(2)
            r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            fail += 1; continue
        
        candles = r.json().get("data", {}).get("candles", [])
        if not candles:
            skip += 1; continue

        records = []
        for c in sorted(candles, key=lambda x: x[0]):
            unix_ms = int(pd.Timestamp(c[0]).timestamp() * 1000)
            records.append((sym, "NSE", "D", unix_ms, c[1], c[2], c[3], c[4], c[5], c[6], datetime.now()))

        conn.executemany("""
            INSERT INTO market_data (symbol, exchange, interval, timestamp, open, high, low, close, volume, oi, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol, exchange, interval, timestamp)
            DO UPDATE SET open=EXCLUDED.open, high=EXCLUDED.high, low=EXCLUDED.low,
                          close=EXCLUDED.close, volume=EXCLUDED.volume, oi=EXCLUDED.oi
        """, records)
        ok += 1; total_rec += len(records)

    except Exception as e:
        fail += 1
        if i < 5:  # Print first few errors for debugging
            print(f"  ERROR {sym}: {e}", flush=True)

    time.sleep(0.05)

conn.close()
elapsed = time.time() - t0

print(f"\n{'='*60}")
print(f"  DONE in {elapsed/60:.1f} min | {ok} ok, {fail} fail, {skip} skip | {total_rec:,} records")
print(f"{'='*60}")

# Verify
conn = duckdb.connect(DB, read_only=True)
db_total = conn.execute("SELECT COUNT(*) FROM market_data WHERE exchange='NSE'").fetchone()[0]
db_syms = conn.execute("SELECT COUNT(DISTINCT symbol) FROM market_data WHERE exchange='NSE'").fetchone()[0]
print(f"  DB total: {db_total:,} records | {db_syms} symbols")
conn.close()
