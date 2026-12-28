"""Analyze candle-close to signal to order timing for GOOGL trades."""
import re

# All GOOGL signal+order pairs from logs
log_data = """20:22:48 SIGNAL sig=288.96 live=288.68 gap=0.28
20:28:47 SIGNAL sig=288.54 live=289.35 gap=0.81
22:43:54 SIGNAL sig=288.07 live=288.12 gap=0.05
22:55:57 SIGNAL sig=286.90 live=286.90 gap=0.00
23:19:36 SIGNAL sig=286.87 live=287.06 gap=0.19
23:42:51 SIGNAL sig=286.66 live=287.05 gap=0.39
00:00:43 SIGNAL sig=285.56 live=285.56 gap=0.00
00:06:46 SIGNAL sig=285.02 live=284.60 gap=0.42
00:37:04 SIGNAL sig=285.65 live=285.36 gap=0.29
00:49:11 SIGNAL sig=285.30 live=285.60 gap=0.30
01:11:58 SIGNAL sig=285.05 live=284.44 gap=0.61
01:23:48 SIGNAL sig=284.12 live=284.47 gap=0.35
01:29:46 SIGNAL sig=285.13 live=284.76 gap=0.37
02:10:56 SIGNAL sig=284.26 live=284.26 gap=0.00
20:02:50 SIGNAL sig=283.09 live=282.48 gap=0.61
21:47:16 SIGNAL sig=280.91 live=280.25 gap=0.66
22:04:29 SIGNAL sig=280.54 live=280.82 gap=0.28
22:33:37 SIGNAL sig=280.31 live=281.12 gap=0.81
22:46:00 SIGNAL sig=281.47 live=281.47 gap=0.00
22:52:27 SIGNAL sig=282.24 live=282.30 gap=0.06
23:51:14 SIGNAL sig=281.65 live=281.57 gap=0.08
23:57:16 SIGNAL sig=281.77 live=281.96 gap=0.19
00:09:24 SIGNAL sig=281.78 live=281.51 gap=0.27
00:39:40 SIGNAL sig=281.44 live=281.36 gap=0.08
00:45:50 SIGNAL sig=281.15 live=281.15 gap=0.00
00:52:02 SIGNAL sig=281.33 live=281.37 gap=0.03
01:04:08 SIGNAL sig=280.90 live=280.32 gap=0.58
01:22:32 SIGNAL sig=279.96 live=279.93 gap=0.03
01:40:26 SIGNAL sig=280.28 live=280.28 gap=0.00
01:52:52 SIGNAL sig=280.16 live=280.52 gap=0.36
02:04:41 SIGNAL sig=279.78 live=280.34 gap=0.56
02:17:04 SIGNAL sig=280.01 live=279.88 gap=0.12
20:02:06 SIGNAL sig=283.44 live=283.71 gap=0.27
21:50:16 SIGNAL sig=281.44 live=281.36 gap=0.07
21:56:10 SIGNAL sig=281.94 live=281.63 gap=0.31
22:37:29 SIGNAL sig=280.77 live=280.96 gap=0.19
23:31:04 SIGNAL sig=281.06 live=281.06 gap=0.00
23:36:51 SIGNAL sig=281.40 live=281.21 gap=0.19
00:00:27 SIGNAL sig=282.42 live=282.42 gap=0.00
00:06:42 SIGNAL sig=282.76 live=282.75 gap=0.01
00:12:50 SIGNAL sig=282.75 live=283.57 gap=0.82
00:18:52 SIGNAL sig=283.57 live=283.78 gap=0.21
01:35:28 SIGNAL sig=284.20 live=284.20 gap=0.00
20:14:24 SIGNAL sig=291.75 live=291.89 gap=0.14
20:20:49 SIGNAL sig=294.14 live=294.14 gap=0.00
20:49:57 SIGNAL sig=293.31 live=291.62 gap=1.69
22:28:33 SIGNAL sig=286.48 live=285.15 gap=1.33
23:04:55 SIGNAL sig=285.51 live=285.78 gap=0.27
23:16:42 SIGNAL sig=282.83 live=282.81 gap=0.02
23:39:32 SIGNAL sig=282.34 live=280.82 gap=1.52
00:20:31 SIGNAL sig=279.35 live=279.35 gap=0.00
00:31:58 SIGNAL sig=279.06 live=279.02 gap=0.04
01:01:31 SIGNAL sig=279.07 live=279.05 gap=0.02
01:07:40 SIGNAL sig=279.05 live=279.30 gap=0.25
01:19:36 SIGNAL sig=278.96 live=278.23 gap=0.73
01:43:26 SIGNAL sig=275.23 live=274.69 gap=0.54
01:49:26 SIGNAL sig=274.69 live=275.29 gap=0.60
01:55:24 SIGNAL sig=274.67 live=274.67 gap=0.00
02:07:05 SIGNAL sig=273.76 live=274.56 gap=0.80"""

delays = []
gaps = []

for line in log_data.strip().split("\n"):
    m = re.match(r'(\d{2}):(\d{2}):(\d{2}) SIGNAL sig=([\d.]+) live=([\d.]+) gap=([\d.]+)', line)
    if m:
        hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
        sig_price = float(m.group(4))
        live_price = float(m.group(5))
        gap = float(m.group(6))
        
        # Last COMPLETE M5 bar ended at the previous 5-min boundary
        # The bar that was dropped (incomplete) started at floor(mm/5)*5
        incomplete_bar_start = (mm // 5) * 5
        # The last complete bar ended at that point
        last_complete_end_mm = incomplete_bar_start
        
        # Delay = signal time - last complete bar's end time
        signal_secs = mm * 60 + ss
        complete_end_secs = last_complete_end_mm * 60
        
        delay_secs = signal_secs - complete_end_secs
        if delay_secs < 0:
            delay_secs += 3600  # hour wrap
        
        delays.append(delay_secs)
        gaps.append(gap)

print("CANDLE-CLOSE → SIGNAL → ORDER TIMING ANALYSIS")
print("=" * 70)
print()
print("How it works:")
print("  M5 candle closes → bot's next scan picks it up → ML runs → signal")
print("  Bot scans every 300s but NOT synced to candle boundaries")
print()

print("%-6s %-12s %-10s" % ("Delay", "Occurrences", "Avg Gap $"))
print("-" * 35)

# Bucket delays
buckets = {"0-30s": [], "30-60s": [], "1-2m": [], "2-3m": [], "3-4m": [], "4-5m": []}
for d, g in zip(delays, gaps):
    if d <= 30: buckets["0-30s"].append(g)
    elif d <= 60: buckets["30-60s"].append(g)
    elif d <= 120: buckets["1-2m"].append(g)
    elif d <= 180: buckets["2-3m"].append(g)
    elif d <= 240: buckets["3-4m"].append(g)
    else: buckets["4-5m"].append(g)

for label, gs in buckets.items():
    if gs:
        avg_g = sum(gs) / len(gs)
        print("%-6s %-12d $%.2f" % (label, len(gs), avg_g))

avg_delay = sum(delays) / len(delays)
avg_gap = sum(gaps) / len(gaps)

print()
print("OVERALL:")
print("  Signals analyzed: %d" % len(delays))
print("  Avg delay (candle close → signal): %.0f seconds (%.1f min)" % (avg_delay, avg_delay/60))
print("  Min delay: %ds | Max delay: %ds" % (min(delays), max(delays)))
print("  Avg price gap (signal → live): $%.2f" % avg_gap)
print()

# Correlation: does longer delay = bigger gap?
print("CORRELATION: Delay vs Price Gap")
print("-" * 50)
short_delays = [(d, g) for d, g in zip(delays, gaps) if d <= 60]
long_delays = [(d, g) for d, g in zip(delays, gaps) if d > 180]
med_delays = [(d, g) for d, g in zip(delays, gaps) if 60 < d <= 180]

if short_delays:
    print("  Short delay (0-60s):  %d trades, avg gap $%.2f" % (
        len(short_delays), sum(g for _,g in short_delays)/len(short_delays)))
if med_delays:
    print("  Medium delay (1-3m):  %d trades, avg gap $%.2f" % (
        len(med_delays), sum(g for _,g in med_delays)/len(med_delays)))
if long_delays:
    print("  Long delay (3-5m):    %d trades, avg gap $%.2f" % (
        len(long_delays), sum(g for _,g in long_delays)/len(long_delays)))

print()
print("SIGNAL → ORDER PLACEMENT: ~100-200ms (instant)")
print("  (from log timestamps: SIGNAL at :16.898 → ORDER at :17.054 = 156ms)")
print()

# Impact analysis
print("IMPACT ON ACTUAL ENTRY RATE:")
print("-" * 50)
# The gap between signal price and live price IS the cost of delay
# Signal price = M5 close (what backtest uses)
# Live price = what we actually trade at
# If gap is positive: for SHORT, live > signal means we enter worse
#                     for LONG, live > signal means we enter better
print("  The signal price is the M5 candle close (same as backtest entry)")
print("  The live price is what we actually fill at (~bid/ask at order time)")
print("  The gap = how much price moved during the delay")
print()
print("  Avg gap: $%.2f (%.2f%% of ~$280 GOOGL price)" % (avg_gap, avg_gap/280*100))
print("  Avg SL distance: ~$0.35")
print("  Gap as %% of SL distance: %.0f%%" % (avg_gap / 0.35 * 100))
print()
print("  This means: by the time we trade, price has moved ~%.0f%% of" % (avg_gap / 0.35 * 100))
print("  our SL distance on average. Sometimes in our favor, sometimes against.")
