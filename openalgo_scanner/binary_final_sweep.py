#!/usr/bin/env python3
"""Final optimization: Session filter only + expiry sweep."""
import warnings; warnings.filterwarnings("ignore")
import sys; sys.path.insert(0, "/Users/ANKUMAR2503/stock-analysis/openalgo_scanner")
from binary_super_v2 import *

data = download_data()

print()
print("=" * 110)
print("  FINAL OPTIMIZATION: Session Filter ONLY + Expiry Sweep")
print("  (No trend/vol/candle filters — they killed trade count on combined strategies)")
print("=" * 110)

def wrap(fn):
    def wrapped(df, i, sr_levels): return fn(df, i)
    return wrapped

strats = {
    "RSI Reversal":       (wrap(sig_rsi), False),
    "BB Touch":           (wrap(sig_bb_touch), False),
    "Engulfing":          (wrap(sig_engulfing), False),
    "StochRSI":           (wrap(sig_stoch), False),
    "SUPER: Triple":      (super_triple, True),
    "SUPER: Dual":        (super_dual, True),
    "SUPER: Ultimate4":   (super_ultimate, True),
    "SUPER: Confluence5": (wrap(super_confluence_5_nowrap), False),
    "SUPER: SNR+PA":      (super_snr_pa, True),
    "SUPER: BB+RSI+Trend":(wrap(super_bb_rsi_trend_nowrap), False),
}

print(f"\n  {'Strategy':<25} {'Expiry':>8} {'Trades':>7} {'WR%':>7} {'Edge%':>7} {'P&L':>12} {'PF':>6}")
print(f"  {'─'*25} {'─'*8} {'─'*7} {'─'*7} {'─'*7} {'─'*12} {'─'*6}")

all_combos = []

for name, (fn, use_sr) in strats.items():
    for exp in [1, 2, 3, 4, 5, 6]:
        all_t = []
        for pair, df in data.items():
            df = precompute(df.copy())
            trades = run_backtest(df, fn, use_sr=use_sr, use_session=True, use_trend=False,
                                use_vol=False, use_candle=False, expiry=exp, cooldown=3)
            all_t.extend(trades)
        r = analyze(f"{name} E{exp}", all_t)
        all_combos.append((name, exp, r, all_t))
        mark = " ★" if r["edge"] > 0 and r["trades"] >= 15 else ""
        if r["edge"] > -6:
            print(f"  {name:<25} {exp*5:>5}min {r['trades']:>7} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+10,.2f} {r['pf']:>5.2f}{mark}")

# Sort by a composite score: edge weighted by sample size
all_combos.sort(key=lambda x: x[2]["edge"] * min(x[2]["trades"], 200) / 200 if x[2]["trades"] >= 10 else -999, reverse=True)

print(f"\n{'═'*110}")
print(f"  TOP 10 STRATEGY + EXPIRY COMBOS (Session filter, ranked by edge × sample confidence)")
print(f"{'═'*110}")
print(f"  {'#':<4} {'Strategy':<25} {'Expiry':>8} {'Trades':>7} {'WR%':>7} {'Edge%':>7} {'P&L':>12} {'PF':>6}")
print(f"  {'─'*4} {'─'*25} {'─'*8} {'─'*7} {'─'*7} {'─'*7} {'─'*12} {'─'*6}")

for rank, (name, exp, r, _) in enumerate(all_combos[:10], 1):
    icon = "🏆" if rank <= 3 else "  "
    print(f"  {icon}{rank:<3} {name:<25} {exp*5:>5}min {r['trades']:>7} {r['wr']:>6.1f}% {r['edge']:>+6.1f}% ${r['pnl']:>+10,.2f} {r['pf']:>5.2f}")

# Best combo details
best_name, best_exp, best_r, best_trades = all_combos[0]
best_trades.sort(key=lambda t: t["dt"])

print(f"\n{'═'*110}")
print(f"  🏆 BEST OVERALL STRATEGY")
print(f"{'═'*110}")
print(f"  Strategy:    {best_name}")
print(f"  Expiry:      {best_exp * 5} minutes ({best_exp} candles on M5)")
print(f"  Win Rate:    {best_r['wr']}%")
print(f"  Edge:        {best_r['edge']:+.1f}% over breakeven (55.6%)")
print(f"  Trades:      {best_r['trades']} total in ~60 days")
print(f"  Net P&L:     ${best_r['pnl']:+,.2f} (at $100/trade)")
print(f"  Profit Fac:  {best_r['pf']}")
print(f"  Max Consec L:{best_r['mcl']}")

# Monthly projection
avg_per_day = best_r["trades"] / 60
est_monthly = best_r["pnl"] / 3  # 3 months of data ≈ 60 days
print(f"\n  PROJECTIONS (if edge holds):")
print(f"  Avg trades/day:   ~{avg_per_day:.1f}")
print(f"  Est. monthly P&L: ${est_monthly:+,.0f} (at $100 flat stake)")

# Money management simulation
print(f"\n  MONEY MANAGEMENT SIMULATION ($1,000 starting capital)")
print(f"  {'Risk%':<8} {'Final $':>12} {'Return':>10} {'MaxDD':>8}")
print(f"  {'─'*8} {'─'*12} {'─'*10} {'─'*8}")

for risk in [0.5, 1, 2, 3, 5]:
    cap = 1000
    peak = 1000
    mdd = 0
    for t in best_trades:
        sz = cap * risk / 100
        if t["win"]:
            cap += sz * PAYOUT_PCT / 100
        else:
            cap -= sz
        if cap <= 0:
            cap = 0; break
        peak = max(peak, cap)
        dd = (peak - cap) / peak * 100
        mdd = max(mdd, dd)
    ret = (cap / 1000 - 1) * 100
    print(f"  {risk}%{'':<6} ${cap:>10,.2f}  {ret:>+8.1f}%  {mdd:>6.1f}%")

# Save detailed trades
import pandas as pd
trades_df = pd.DataFrame(best_trades)
trades_df.to_csv(f"{OUTPUT_DIR}/binary_best_trades_detail.csv", index=False)

# Also save the full ranking
rows = []
for name, exp, r, _ in all_combos:
    rows.append({"strategy": name, "expiry_min": exp*5, **r})
pd.DataFrame(rows).to_csv(f"{OUTPUT_DIR}/binary_final_ranking.csv", index=False)

print(f"\n  Saved: binary_best_trades_detail.csv, binary_final_ranking.csv")
print("=" * 110)
