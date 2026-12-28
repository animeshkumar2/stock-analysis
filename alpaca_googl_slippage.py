"""Alpaca GOOGL slippage analysis — compare with Lighter BTC."""
import csv

# GOOGL trades from Alpaca paper trader
trades_raw = """2026-11-13T20:18:58,GOOGL,short,294.97,295.18,SL_HIT,-1.05,59.4
2026-11-16T14:58:36,GOOGL,short,288.58,289.14,SL_HIT,-1.12,60.9
2026-11-16T15:10:49,GOOGL,short,288.86,286.985,TP_HIT,3.75,65.4
2026-11-16T17:25:44,GOOGL,short,288.15,287.3,TP_HIT,3.4,60.9
2026-11-16T17:43:26,GOOGL,short,286.72,286.985,SL_HIT,-1.06,63.5
2026-11-16T18:12:38,GOOGL,short,287.04,287.28,SL_HIT,-0.96,58.7
2026-11-16T18:30:31,GOOGL,short,287.19,286.5,TP_HIT,2.76,65.7
2026-11-16T18:36:36,GOOGL,short,285.55,284.78,TP_HIT,3.08,60.3
2026-11-16T18:42:33,GOOGL,short,284.43,284.69,SL_HIT,-1.04,62.7
2026-11-16T19:12:51,GOOGL,short,285.27,285.605,SL_HIT,-1.34,60.0
2026-11-16T19:41:47,GOOGL,short,285.61,284.78,TP_HIT,3.32,58.0
2026-11-16T19:53:36,GOOGL,short,284.18,284.18,SL_HIT,0.0,67.2
2026-11-16T19:59:35,GOOGL,short,284.66,284.95,SL_HIT,-1.45,66.4
2026-11-16T20:52:27,GOOGL,short,284.44,284.38,SL_HIT,0.24,61.4
2026-11-17T14:38:47,GOOGL,long,282.475,282.01,SL_HIT,-1.395,61.1
2026-11-17T16:22:58,GOOGL,short,280.2,280.735,SL_HIT,-1.07,61.1
2026-11-17T17:03:15,GOOGL,short,280.7,281.3,SL_HIT,-1.2,58.9
2026-11-17T17:09:27,GOOGL,short,280.73,281.31,SL_HIT,-1.16,59.4
2026-11-17T17:22:14,GOOGL,short,281.7,282.24,SL_HIT,-1.62,59.6
2026-11-17T17:28:36,GOOGL,short,282.07,282.4,SL_HIT,-0.99,60.9
2026-11-17T18:27:00,GOOGL,short,281.58,281.9,SL_HIT,-1.28,61.6
2026-11-17T18:39:14,GOOGL,short,281.95,281.1825,TP_HIT,3.07,60.6
2026-11-17T19:09:27,GOOGL,short,281.53,281.68,SL_HIT,-0.75,61.2
2026-11-17T19:15:37,GOOGL,short,281.28,281.52,SL_HIT,-1.44,64.9
2026-11-17T19:21:44,GOOGL,short,281.22,281.422,SL_HIT,-1.01,64.0
2026-11-17T19:33:51,GOOGL,short,281.3,280.71,TP_HIT,2.95,63.0
2026-11-17T19:39:55,GOOGL,short,280.16,280.38,SL_HIT,-1.1,63.8
2026-11-17T20:10:01,GOOGL,short,279.86,280.122,SL_HIT,-1.31,59.2
2026-11-17T20:22:37,GOOGL,short,280.37,280.57,SL_HIT,-1.0,61.9
2026-11-17T20:28:42,GOOGL,short,280.59,279.92,TP_HIT,3.35,59.3
2026-11-17T20:46:42,GOOGL,short,280.49,279.7725,TP_HIT,2.87,63.4
2026-11-17T20:52:46,GOOGL,short,279.76,279.04,TP_HIT,3.6,61.7
2026-11-18T14:38:07,GOOGL,long,283.71,283.133333,SL_HIT,-1.73,64.4
2026-11-18T16:26:01,GOOGL,short,281.0,281.51,SL_HIT,-1.53,58.8
2026-11-18T16:43:22,GOOGL,short,281.57,280.235,TP_HIT,2.67,58.3
2026-11-18T17:18:51,GOOGL,short,281.27,281.696667,SL_HIT,-1.28,59.2
2026-11-18T18:06:40,GOOGL,short,280.91,281.25,SL_HIT,-1.02,61.2
2026-11-18T18:18:12,GOOGL,short,280.94,281.253333,SL_HIT,-0.94,60.7
2026-11-18T18:36:25,GOOGL,short,282.47,282.86,SL_HIT,-1.17,60.7
2026-11-18T18:42:37,GOOGL,short,282.8,283.203333,SL_HIT,-1.21,59.9
2026-11-18T18:48:42,GOOGL,short,283.7,284.0,SL_HIT,-0.9,61.0
2026-11-18T18:54:38,GOOGL,short,283.69,284.03,SL_HIT,-1.02,58.2
2026-11-18T20:28:13,GOOGL,short,284.15,283.24,TP_HIT,2.73,59.4
2026-11-19T14:50:38,GOOGL,short,291.89,292.75,SL_HIT,-0.86,58.5
2026-11-19T15:19:49,GOOGL,short,294.32,291.69,TP_HIT,2.63,64.2
2026-11-19T15:32:04,GOOGL,short,291.42,289.48,TP_HIT,3.88,63.9
2026-11-19T17:04:20,GOOGL,long,285.16,284.56,SL_HIT,-1.2,62.0
2026-11-19T17:46:34,GOOGL,short,286.1,284.07,TP_HIT,4.06,59.8
2026-11-19T18:09:20,GOOGL,short,282.86,280.695,TP_HIT,4.33,62.0
2026-11-19T18:55:57,GOOGL,short,278.89,279.343333,SL_HIT,-1.36,62.6
2026-11-19T19:31:18,GOOGL,short,278.85,279.29,SL_HIT,-1.32,59.8
2026-11-19T19:37:25,GOOGL,short,278.63,278.98,SL_HIT,-1.05,63.1
2026-11-19T19:49:28,GOOGL,short,279.1,278.135,TP_HIT,3.86,65.2
2026-11-19T19:55:23,GOOGL,short,278.03,277.12,TP_HIT,3.64,61.9
2026-11-19T20:19:17,GOOGL,long,274.76,274.503333,SL_HIT,-0.77,62.0
2026-11-19T20:25:17,GOOGL,long,275.2,274.733333,SL_HIT,-1.4,64.4
2026-11-19T20:31:10,GOOGL,long,274.86,274.286667,SL_HIT,-1.72,62.8
2026-11-19T20:42:51,GOOGL,long,274.65,274.083333,SL_HIT,-1.7,63.4"""

trades = []
for line in trades_raw.strip().split("\n"):
    parts = line.split(",")
    trades.append({
        "ts": parts[0], "dir": parts[2], "entry": float(parts[3]),
        "exit": float(parts[4]), "result": parts[5], "pnl": float(parts[6])
    })

# GOOGL started with $100 capital, 1% risk
capital = 100.0
risk_pct = 1.0

print("ALPACA GOOGL — SLIPPAGE ANALYSIS (58 trades)")
print("=" * 120)
print("%2s %5s %6s %9s %9s %8s %7s %9s %9s %8s %s" % (
    "#", "Dir", "Result", "Entry", "Exit", "PnL", "Risk$", "Expected", "Extra$", "Slip%", "Assessment"))
print("-" * 120)

total_sl_slip = 0
total_tp_slip = 0
sl_trades = 0; tp_trades = 0; sl_slip_count = 0; tp_slip_count = 0
sl_pnls = []; tp_pnls = []

for i, t in enumerate(trades, 1):
    risk = capital * risk_pct / 100
    
    if t["result"] == "SL_HIT":
        sl_trades += 1
        expected = -risk
        extra = abs(t["pnl"]) - risk  # positive = lost MORE than intended
        sl_pnls.append(t["pnl"])
        if extra > risk * 0.15:  # >15% over intended
            assessment = "SL SLIPPAGE (+%.0f%%)" % (extra / risk * 100)
            total_sl_slip += extra
            sl_slip_count += 1
        elif extra < -risk * 0.15:  # lost significantly less
            assessment = "Early exit/partial"
        else:
            assessment = "Normal SL"
        expected_str = "$%+.4f" % expected
    else:  # TP_HIT
        tp_trades += 1
        expected = risk * 3
        extra = t["pnl"] - expected  # negative = got less than intended
        tp_pnls.append(t["pnl"])
        if extra < -risk * 0.5:  # got less than 50% of intended
            assessment = "TP SHORTFALL"
            total_tp_slip += abs(extra)
            tp_slip_count += 1
        elif extra > risk * 0.15:
            assessment = "Better than expected!"
        else:
            assessment = "Normal TP"
        expected_str = "$%+.4f" % expected
    
    slip_pct = extra / risk * 100 if risk > 0 else 0
    print("%2d %5s %6s $%8.2f $%8.2f $%+7.2f $%6.4f %9s $%+7.4f %+7.1f%% %s" % (
        i, t["dir"], t["result"], t["entry"], t["exit"], t["pnl"], risk,
        expected_str, extra, slip_pct, assessment))
    
    capital += t["pnl"]

print("-" * 120)
print()

# Summary
avg_sl = sum(sl_pnls) / len(sl_pnls) if sl_pnls else 0
avg_tp = sum(tp_pnls) / len(tp_pnls) if tp_pnls else 0
wins = len(tp_pnls)
total = len(trades)
wr = wins / total * 100

print("SUMMARY — ALPACA GOOGL")
print("=" * 60)
print(f"  Trades: {total} ({wins}W / {total-wins}L)")
print(f"  Win Rate: {wr:.1f}%")
print(f"  Net PnL: ${capital - 100:+.2f} (${100:.0f} -> ${capital:.2f})")
print(f"  Avg SL loss: ${avg_sl:.2f} (from {sl_trades} SL trades)")
print(f"  Avg TP win:  ${avg_tp:+.2f} (from {tp_trades} TP trades)")
print(f"  Effective R:R: 1:{abs(avg_tp/avg_sl):.2f}")
print()
print(f"  SL slippage trades: {sl_slip_count}/{sl_trades} ({sl_slip_count/sl_trades*100:.0f}%)")
print(f"  SL slippage cost: ${total_sl_slip:.4f}")
print(f"  TP shortfall trades: {tp_slip_count}/{tp_trades}")
print(f"  TP shortfall cost: ${total_tp_slip:.4f}")
print()

# Compare with Lighter BTC
print("COMPARISON: ALPACA GOOGL vs LIGHTER BTC")
print("=" * 60)
print("                        ALPACA GOOGL    LIGHTER BTC")
print(f"  Win Rate:             {wr:.1f}%            21-28%")
print(f"  Avg SL loss:          ${avg_sl:.2f}          ~$-0.43")
print(f"  Avg TP win:           ${avg_tp:+.2f}          ~$+0.55")
print(f"  Effective R:R:        1:{abs(avg_tp/avg_sl):.2f}           1:1.3")
print(f"  SL slippage trades:   {sl_slip_count/sl_trades*100:.0f}%              47% (9/19)")
print(f"  Net result:           ${capital-100:+.2f}          -$6.21")
print(f"  Exchange:             Alpaca (paper)   Lighter DEX")
