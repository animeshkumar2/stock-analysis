import requests, time, json, os
import pandas as pd

BASE = "https://mainnet.zklighter.elliot.ai"
DATA_DIR = "/root/binary_bot/lighter_data"
os.makedirs(DATA_DIR, exist_ok=True)

PAIRS = {
    "EURUSD":96,"GBPUSD":97,"USDJPY":98,"USDCAD":100,
    "USDCHF":99,"AUDUSD":106,"NZDUSD":107,
    "BTC":1,"AVAX":9,"BNB":25,"OP":55,"DOT":11,"FIL":103,
}

def download(market_id, resolution, days):
    now = int(time.time())
    start = now - (days * 24 * 3600)
    all_c = []
    spb = {"5m":300,"1m":60}.get(resolution, 300)
    chunk = 500 * spb
    cur = start; ci = 0
    while cur < now:
        end = min(cur + chunk, now); ci += 1
        try:
            r = requests.get(BASE + "/api/v1/markPriceCandles",
                params={"market_id":market_id,"resolution":resolution,
                        "start_timestamp":cur,"end_timestamp":end,"count_back":500}, timeout=15)
            if r.status_code == 200:
                all_c.extend(r.json().get("c", []))
        except:
            pass
        cur = end; time.sleep(0.12)
        if ci % 10 == 0:
            print("    chunk %d | %d bars" % (ci, len(all_c)), flush=True)
    seen = set(); u = []
    for c in all_c:
        if c["t"] not in seen: seen.add(c["t"]); u.append(c)
    u.sort(key=lambda x: x["t"])
    return u

for sym, mid in PAIRS.items():
    for res in ["5m", "1m"]:
        d = 10 if res == "1m" else 60
        fname = "%s_%s.csv" % (sym, res)
        fpath = os.path.join(DATA_DIR, fname)
        print("\n  %s %s (%dd)..." % (sym, res, d), flush=True)
        candles = download(mid, res, d)
        if not candles:
            print("    FAILED"); continue
        df = pd.DataFrame([{"timestamp": pd.Timestamp(c["t"], unit="ms", tz="UTC").isoformat(),
            "open":c["o"],"high":c["h"],"low":c["l"],"close":c["c"]} for c in candles])
        df.to_csv(fpath, index=False)
        first_dt = pd.Timestamp(candles[0]["t"], unit="ms", tz="UTC")
        last_dt = pd.Timestamp(candles[-1]["t"], unit="ms", tz="UTC")
        empty = sum(1 for c in candles if c["h"]==c["l"])
        print("    SAVED: %s | %d bars | %s to %s | empty=%d (%d%%)" % (
            fname, len(candles), first_dt.strftime("%Y-%m-%d"), last_dt.strftime("%Y-%m-%d"),
            empty, empty*100//len(candles)))

print("\nALL DONE")
os.system("ls -lh " + DATA_DIR + "/*.csv")
