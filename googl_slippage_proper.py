"""Proper GOOGL slippage analysis — entry, SL, and TP slippage separately."""
import re

# Parse the execution logs
log_lines = """2026-11-18 21:50:16,898 | INFO | SIGNAL GOOGL SHORT | conf=58.8% | sig=281.44 live=281.36 gap=0.07 | SL=281.75 TP=280.20 | sl_d=0.39 | qty=3 ($844)
2026-11-18 21:56:01,149 | INFO | SL_HIT GOOGL | entry=281.00 exit=281.51 | P&L=$-1.530
2026-11-18 21:56:10,744 | INFO | SIGNAL GOOGL SHORT | conf=58.3% | sig=281.94 live=281.63 gap=0.31 | SL=282.06 TP=280.35 | sl_d=0.43 | qty=2 ($563)
2026-11-18 22:13:22,745 | INFO | TP_HIT GOOGL | entry=281.57 exit=280.24 | P&L=$2.670
2026-11-18 22:37:29,738 | INFO | SIGNAL GOOGL SHORT | conf=59.2% | sig=280.77 live=280.96 gap=0.19 | SL=281.36 TP=279.78 | sl_d=0.39 | qty=3 ($843)
2026-11-18 22:48:51,032 | INFO | SL_HIT GOOGL | entry=281.27 exit=281.70 | P&L=$-1.280
2026-11-18 23:31:04,836 | INFO | SIGNAL GOOGL SHORT | conf=61.2% | sig=281.06 live=281.06 gap=0.00 | SL=281.37 TP=280.12 | sl_d=0.31 | qty=3 ($843)
2026-11-18 23:36:40,262 | INFO | SL_HIT GOOGL | entry=280.91 exit=281.25 | P&L=$-1.020
2026-11-18 23:36:51,359 | INFO | SIGNAL GOOGL SHORT | conf=60.7% | sig=281.40 live=281.21 gap=0.19 | SL=281.52 TP=280.29 | sl_d=0.31 | qty=3 ($844)
2026-11-18 23:48:12,293 | INFO | SL_HIT GOOGL | entry=280.94 exit=281.25 | P&L=$-0.940
2026-11-19 00:00:27,678 | INFO | SIGNAL GOOGL SHORT | conf=60.7% | sig=282.42 live=282.42 gap=0.00 | SL=282.73 TP=281.50 | sl_d=0.31 | qty=3 ($847)
2026-11-19 00:06:25,429 | INFO | SL_HIT GOOGL | entry=282.47 exit=282.86 | P&L=$-1.170
2026-11-19 00:06:42,944 | INFO | SIGNAL GOOGL SHORT | conf=59.9% | sig=282.76 live=282.75 gap=0.01 | SL=283.06 TP=281.83 | sl_d=0.31 | qty=3 ($848)
2026-11-19 00:12:37,037 | INFO | SL_HIT GOOGL | entry=282.80 exit=283.20 | P&L=$-1.210
2026-11-19 00:12:50,885 | INFO | SIGNAL GOOGL SHORT | conf=61.0% | sig=282.75 live=283.57 gap=0.82 | SL=283.87 TP=282.68 | sl_d=0.30 | qty=3 ($851)
2026-11-19 00:18:42,717 | INFO | SL_HIT GOOGL | entry=283.70 exit=284.00 | P&L=$-0.900
2026-11-19 00:18:52,169 | INFO | SIGNAL GOOGL SHORT | conf=58.2% | sig=283.57 live=283.78 gap=0.21 | SL=284.09 TP=282.85 | sl_d=0.31 | qty=3 ($851)
2026-11-19 00:24:38,452 | INFO | SL_HIT GOOGL | entry=283.69 exit=284.03 | P&L=$-1.020
2026-11-19 01:35:28,058 | INFO | SIGNAL GOOGL SHORT | conf=59.4% | sig=284.20 live=284.20 gap=0.00 | SL=284.51 TP=283.30 | sl_d=0.30 | qty=3 ($853)
2026-11-19 01:58:13,059 | INFO | TP_HIT GOOGL | entry=284.15 exit=283.24 | P&L=$2.730
2026-11-19 20:14:24,140 | INFO | SIGNAL GOOGL SHORT | conf=58.5% | sig=291.75 live=291.89 gap=0.14 | SL=292.63 TP=289.69 | sl_d=0.74 | qty=1 ($292)
2026-11-19 20:20:38,048 | INFO | SL_HIT GOOGL | entry=291.89 exit=292.75 | P&L=$-0.860
2026-11-19 20:20:49,976 | INFO | SIGNAL GOOGL SHORT | conf=64.2% | sig=294.14 live=294.14 gap=0.00 | SL=295.01 TP=291.52 | sl_d=0.87 | qty=1 ($294)
2026-11-19 20:49:49,829 | INFO | TP_HIT GOOGL | entry=294.32 exit=291.69 | P&L=$2.630
2026-11-19 20:49:57,919 | INFO | SIGNAL GOOGL SHORT | conf=63.9% | sig=293.31 live=291.62 gap=1.69 | SL=292.27 TP=289.68 | sl_d=0.65 | qty=2 ($583)
2026-11-19 21:02:04,599 | INFO | TP_HIT GOOGL | entry=291.42 exit=289.48 | P&L=$3.880
2026-11-19 22:28:33,551 | INFO | SIGNAL GOOGL LONG | conf=62.0% | sig=286.48 live=285.15 gap=1.33 | SL=284.66 TP=286.61 | sl_d=0.49 | qty=2 ($570)
2026-11-19 22:34:20,554 | INFO | SL_HIT GOOGL | entry=285.16 exit=284.56 | P&L=$-1.200
2026-11-19 23:04:55,763 | INFO | SIGNAL GOOGL SHORT | conf=59.8% | sig=285.51 live=285.78 gap=0.27 | SL=286.44 TP=283.80 | sl_d=0.66 | qty=2 ($572)
2026-11-19 23:16:34,479 | INFO | TP_HIT GOOGL | entry=286.10 exit=284.07 | P&L=$4.060
2026-11-19 23:16:42,760 | INFO | SIGNAL GOOGL SHORT | conf=62.0% | sig=282.83 live=282.81 gap=0.02 | SL=283.53 TP=280.64 | sl_d=0.72 | qty=2 ($566)
2026-11-19 23:39:20,676 | INFO | TP_HIT GOOGL | entry=282.86 exit=280.69 | P&L=$4.330
2026-11-20 00:20:31,789 | INFO | SIGNAL GOOGL SHORT | conf=62.6% | sig=279.35 live=279.35 gap=0.00 | SL=279.81 TP=277.97 | sl_d=0.46 | qty=3 ($838)
2026-11-20 00:25:57,537 | INFO | SL_HIT GOOGL | entry=278.89 exit=279.34 | P&L=$-1.360
2026-11-20 00:31:58,498 | INFO | SIGNAL GOOGL SHORT | conf=59.8% | sig=279.06 live=279.02 gap=0.04 | SL=279.44 TP=277.77 | sl_d=0.42 | qty=3 ($837)
2026-11-20 01:01:18,688 | INFO | SL_HIT GOOGL | entry=278.85 exit=279.29 | P&L=$-1.320
2026-11-20 01:01:31,716 | INFO | SIGNAL GOOGL SHORT | conf=63.1% | sig=279.07 live=279.05 gap=0.02 | SL=279.38 TP=278.03 | sl_d=0.34 | qty=3 ($837)
2026-11-20 01:07:25,451 | INFO | SL_HIT GOOGL | entry=278.63 exit=278.98 | P&L=$-1.050
2026-11-20 01:07:40,413 | INFO | SIGNAL GOOGL SHORT | conf=65.2% | sig=279.05 live=279.30 gap=0.25 | SL=279.61 TP=278.36 | sl_d=0.31 | qty=4 ($1117)
2026-11-20 01:19:28,996 | INFO | TP_HIT GOOGL | entry=279.10 exit=278.13 | P&L=$3.860
2026-11-20 01:19:36,661 | INFO | SIGNAL GOOGL SHORT | conf=61.9% | sig=278.96 live=278.23 gap=0.73 | SL=278.53 TP=277.32 | sl_d=0.30 | qty=4 ($1113)
2026-11-20 01:25:23,486 | INFO | TP_HIT GOOGL | entry=278.03 exit=277.12 | P&L=$3.640
2026-11-20 01:43:26,086 | INFO | SIGNAL GOOGL LONG | conf=62.0% | sig=275.23 live=274.69 gap=0.54 | SL=274.31 TP=275.83 | sl_d=0.38 | qty=3 ($824)
2026-11-20 01:49:17,795 | INFO | SL_HIT GOOGL | entry=274.76 exit=274.50 | P&L=$-0.770
2026-11-20 01:49:26,244 | INFO | SIGNAL GOOGL LONG | conf=64.4% | sig=274.69 live=275.29 gap=0.60 | SL=274.89 TP=276.47 | sl_d=0.40 | qty=3 ($826)
2026-11-20 01:55:17,368 | INFO | SL_HIT GOOGL | entry=275.20 exit=274.73 | P&L=$-1.400
2026-11-20 01:55:24,502 | INFO | SIGNAL GOOGL LONG | conf=62.8% | sig=274.67 live=274.67 gap=0.00 | SL=274.22 TP=276.03 | sl_d=0.45 | qty=3 ($824)
2026-11-20 02:01:10,793 | INFO | SL_HIT GOOGL | entry=274.86 exit=274.29 | P&L=$-1.720
2026-11-20 02:07:05,514 | INFO | SIGNAL GOOGL LONG | conf=63.4% | sig=273.76 live=274.56 gap=0.80 | SL=274.10 TP=275.94 | sl_d=0.46 | qty=3 ($824)
2026-11-20 02:12:51,510 | INFO | SL_HIT GOOGL | entry=274.65 exit=274.08 | P&L=$-1.700"""

# Parse signal lines and result lines
signals = []
results = []

for line in log_lines.strip().split("\n"):
    sig_match = re.search(r'SIGNAL GOOGL (\w+) \| conf=([\d.]+)% \| sig=([\d.]+) live=([\d.]+) gap=([\d.]+) \| SL=([\d.]+) TP=([\d.]+) \| sl_d=([\d.]+) \| qty=(\d+)', line)
    if sig_match:
        signals.append({
            "dir": sig_match.group(1),
            "conf": float(sig_match.group(2)),
            "sig_price": float(sig_match.group(3)),
            "live_price": float(sig_match.group(4)),
            "gap": float(sig_match.group(5)),
            "sl_set": float(sig_match.group(6)),
            "tp_set": float(sig_match.group(7)),
            "sl_dist": float(sig_match.group(8)),
            "qty": int(sig_match.group(9)),
        })
    
    res_match = re.search(r'(SL_HIT|TP_HIT) GOOGL \| entry=([\d.]+) exit=([\d.]+) \| P&L=\$([-\d.]+)', line)
    if res_match:
        results.append({
            "result": res_match.group(1),
            "entry_fill": float(res_match.group(2)),
            "exit_fill": float(res_match.group(3)),
            "pnl": float(res_match.group(4)),
        })

# Match signals with their results (sequential pairing)
trades = list(zip(signals, results))

print("GOOGL PROPER SLIPPAGE ANALYSIS — 3 Types of Slippage")
print("=" * 130)

# Analyze each trade
print()
print("%-2s %-5s %-6s %9s %9s %9s | %9s %9s | %9s %9s | %8s %8s %8s" % (
    "#", "Dir", "Result", "Signal$", "Live$", "Fill$",
    "SL_set", "Exit$", "sl_dist", "tp_dist",
    "EntrySlip", "ExitSlip", "ExitSlip%"))
print("-" * 130)

entry_slips = []
sl_exit_slips = []
tp_exit_slips = []
sl_exit_slip_pcts = []
tp_exit_slip_pcts = []

for i, (sig, res) in enumerate(trades, 1):
    # 1. ENTRY SLIPPAGE: live_price vs actual entry_fill
    entry_slip = res["entry_fill"] - sig["live_price"]
    if sig["dir"] == "SHORT":
        entry_slip_impact = -entry_slip  # for short, lower fill = better
    else:
        entry_slip_impact = entry_slip  # for long, higher fill = worse
    entry_slips.append(entry_slip_impact)
    
    # 2. EXIT SLIPPAGE: SL/TP trigger price vs actual exit_fill
    # SL/TP were set relative to live_price, then adjusted to fill_price
    # After adjustment: SL = fill + sl_dist (SHORT) or fill - sl_dist (LONG)
    if sig["dir"] == "SHORT":
        expected_sl = res["entry_fill"] + sig["sl_dist"]
        expected_tp = res["entry_fill"] - sig["sl_dist"] * 3
    else:
        expected_sl = res["entry_fill"] - sig["sl_dist"]
        expected_tp = res["entry_fill"] + sig["sl_dist"] * 3
    
    if res["result"] == "SL_HIT":
        # For SL: how much worse than trigger did we get?
        if sig["dir"] == "SHORT":
            exit_slip = res["exit_fill"] - expected_sl  # positive = filled higher = worse for short buyback
        else:
            exit_slip = expected_sl - res["exit_fill"]  # positive = filled lower = worse for long sell
        exit_slip_pct = exit_slip / sig["sl_dist"] * 100 if sig["sl_dist"] > 0 else 0
        sl_exit_slips.append(exit_slip)
        sl_exit_slip_pcts.append(exit_slip_pct)
        expected_exit = expected_sl
    else:
        # For TP: how much less profit did we get?
        if sig["dir"] == "SHORT":
            exit_slip = expected_tp - res["exit_fill"]  # positive = filled higher = less profit
        else:
            exit_slip = res["exit_fill"] - expected_tp  # positive = filled lower = less profit
        exit_slip_pct = exit_slip / (sig["sl_dist"] * 3) * 100 if sig["sl_dist"] > 0 else 0
        tp_exit_slips.append(exit_slip)
        tp_exit_slip_pcts.append(exit_slip_pct)
        expected_exit = expected_tp
    
    tp_dist = sig["sl_dist"] * 3
    
    print("%-2d %-5s %-6s $%8.2f $%8.2f $%8.2f | $%8.2f $%8.2f | $%8.2f $%8.2f | $%+7.3f $%+7.3f %+7.1f%%" % (
        i, sig["dir"], res["result"],
        sig["sig_price"], sig["live_price"], res["entry_fill"],
        expected_exit, res["exit_fill"],
        sig["sl_dist"], tp_dist,
        entry_slip_impact, exit_slip, exit_slip_pct))

print("-" * 130)
print()

# Summary
print("SLIPPAGE SUMMARY")
print("=" * 70)
print()

print("1. ENTRY SLIPPAGE (live_price → actual fill)")
print("   Average: $%+.4f" % (sum(entry_slips) / len(entry_slips)))
print("   Worst:   $%+.4f" % max(entry_slips))
print("   Best:    $%+.4f" % min(entry_slips))
print("   Positive = worse fill, Negative = better fill")
print()

print("2. SL EXIT SLIPPAGE (expected SL trigger → actual fill)")
print("   Trades: %d" % len(sl_exit_slips))
print("   Average: $%+.4f (%+.1f%% of SL dist)" % (
    sum(sl_exit_slips)/len(sl_exit_slips), sum(sl_exit_slip_pcts)/len(sl_exit_slip_pcts)))
print("   Worst:   $%+.4f (%+.1f%%)" % (max(sl_exit_slips), max(sl_exit_slip_pcts)))
print("   Best:    $%+.4f (%+.1f%%)" % (min(sl_exit_slips), min(sl_exit_slip_pcts)))
print("   Total SL slip cost: $%.4f (over %d SL trades)" % (
    sum(max(0, s) for s in sl_exit_slips), len(sl_exit_slips)))
print()

print("3. TP EXIT SLIPPAGE (expected TP trigger → actual fill)")
print("   Trades: %d" % len(tp_exit_slips))
print("   Average: $%+.4f (%+.1f%% of TP dist)" % (
    sum(tp_exit_slips)/len(tp_exit_slips), sum(tp_exit_slip_pcts)/len(tp_exit_slip_pcts)))
print("   Worst:   $%+.4f (%+.1f%%)" % (max(tp_exit_slips), max(tp_exit_slip_pcts)))
print("   Best:    $%+.4f (%+.1f%%)" % (min(tp_exit_slips), min(tp_exit_slip_pcts)))
print("   Positive = got LESS profit, Negative = got MORE profit")
print()

# Total dollar impact
total_entry_slip = sum(entry_slips) * 2.5  # avg ~2.5 shares
total_sl_slip = sum(max(0, s) for s in sl_exit_slips) * 2.5
total_tp_slip = sum(max(0, s) for s in tp_exit_slips) * 2.5
print("ESTIMATED DOLLAR IMPACT (avg ~2.5 shares/trade):")
print("   Entry slippage cost:  $%.2f" % total_entry_slip)
print("   SL slippage cost:     $%.2f" % total_sl_slip)  
print("   TP slippage cost:     $%.2f" % total_tp_slip)
print("   Total slippage cost:  $%.2f" % (total_entry_slip + total_sl_slip + total_tp_slip))
