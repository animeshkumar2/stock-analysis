"""Per-trade R:R check — old vs new session."""

# NEW session per-trade detail (from logs)
trades = [
    {"sym":"GOOGL","sl_d":0.50,"qty":6,"pnl":-3.18,"res":"SL"},
    {"sym":"NVDA", "sl_d":0.70,"qty":2,"pnl":-1.40,"res":"SL"},
    {"sym":"GOOGL","sl_d":0.49,"qty":6,"pnl":-3.00,"res":"SL"},
    {"sym":"GOOGL","sl_d":0.47,"qty":6,"pnl":-2.94,"res":"SL"},
    {"sym":"GOOGL","sl_d":0.43,"qty":6,"pnl":7.91, "res":"TP"},
    {"sym":"GOOGL","sl_d":0.42,"qty":7,"pnl":-2.98,"res":"SL"},
    {"sym":"GOOGL","sl_d":0.38,"qty":7,"pnl":-2.82,"res":"SL"},
    {"sym":"GOOGL","sl_d":0.37,"qty":7,"pnl":-2.87,"res":"SL"},
    {"sym":"GOOGL","sl_d":0.36,"qty":8,"pnl":-3.20,"res":"SL"},
    {"sym":"GOOGL","sl_d":0.34,"qty":8,"pnl":-2.62,"res":"SL"},
    {"sym":"GOOGL","sl_d":0.33,"qty":8,"pnl":8.08, "res":"TP"},
    {"sym":"NVDA", "sl_d":0.48,"qty":3,"pnl":4.38, "res":"TP"},
    {"sym":"GOOGL","sl_d":0.35,"qty":8,"pnl":-2.86,"res":"SL"},
]

print("NEW SESSION — Per-Trade R:R Analysis")
print("=" * 75)
print("%2s %5s %3s %8s %7s %9s %7s %7s" % (
    "#", "Sym", "Res", "PnL", "Risk$", "Expected", "vs Risk", "R:R"))
print("-" * 75)

sl_pcts = []
tp_rrs = []

for i, t in enumerate(trades, 1):
    actual_risk = t["sl_d"] * t["qty"]  # intended loss if SL fills at trigger
    if t["res"] == "SL":
        pct = abs(t["pnl"]) / actual_risk * 100
        sl_pcts.append(pct)
        print("%2d %5s  SL $%+7.2f $%6.2f  $%+8.2f  %5.0f%%" % (
            i, t["sym"], t["pnl"], actual_risk, -actual_risk, pct))
    else:
        expected_win = actual_risk * 3
        per_share_rr = abs(t["pnl"]) / t["qty"] / t["sl_d"]
        tp_rrs.append(per_share_rr)
        print("%2d %5s  TP $%+7.2f $%6.2f  $%+8.2f         1:%.2f" % (
            i, t["sym"], t["pnl"], actual_risk, expected_win, per_share_rr))

print("-" * 75)
print()
print("SL EXECUTION:")
print("  Avg SL loss = %.1f%% of intended risk" % (sum(sl_pcts)/len(sl_pcts)))
print("  (100%% = perfect, >100%% = slippage)")
print("  Range: %.0f%% to %.0f%%" % (min(sl_pcts), max(sl_pcts)))
print()
print("TP EXECUTION:")
print("  Avg per-trade R:R = 1:%.2f" % (sum(tp_rrs)/len(tp_rrs)))
print("  (1:3.00 = perfect)")
print("  Each TP: %s" % ", ".join("1:%.2f" % r for r in tp_rrs))
print()

# The blended R:R is misleading because of mixed qty/stock
avg_loss = sum(abs(t["pnl"]) for t in trades if t["res"]=="SL") / sum(1 for t in trades if t["res"]=="SL")
avg_win = sum(t["pnl"] for t in trades if t["res"]=="TP") / sum(1 for t in trades if t["res"]=="TP")
print("BLENDED (misleading): avg_win=$%.2f / avg_loss=$%.2f = 1:%.2f" % (avg_win, avg_loss, avg_win/avg_loss))
print("  This is LOW because NVDA win ($4.38) is mixed with GOOGL losses ($2.8-3.2)")
print()
print("GOOGL ONLY:")
g_losses = [abs(t["pnl"]) for t in trades if t["res"]=="SL" and t["sym"]=="GOOGL"]
g_wins = [t["pnl"] for t in trades if t["res"]=="TP" and t["sym"]=="GOOGL"]
if g_wins and g_losses:
    ga = sum(g_wins)/len(g_wins)
    gl = sum(g_losses)/len(g_losses)
    print("  Avg win=$%.2f / Avg loss=$%.2f = 1:%.2f" % (ga, gl, ga/gl))

print()
print("COMPARISON WITH OLD SESSION:")
print("  OLD (no sync): SL = 120%% of risk (20%% extra) | Blended R:R = 1:2.64")
print("  NEW (synced):  SL = %.0f%% of risk (%.0f%% extra) | Per-trade R:R = 1:%.2f" % (
    sum(sl_pcts)/len(sl_pcts),
    sum(sl_pcts)/len(sl_pcts) - 100,
    sum(tp_rrs)/len(tp_rrs)))
print()
print("VERDICT: SL/TP logic is CORRECT. Per-trade R:R is 1:3.0+")
print("         Blended average looks worse only because of mixed NVDA/GOOGL sizing.")
