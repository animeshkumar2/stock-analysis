#!/usr/bin/env python3
"""
US STOCKS PAPER TRADER — Alpaca Markets
========================================
Production-grade paper trading bot using exact ML features from backtest.
Alpaca handles SL/TP via bracket orders — no manual polling needed.

Config: conf58, SL=0.5×ATR, TP=1.5×ATR, MC=8 (timeout 40 min)
Capital: $100 per stock, 1% risk per trade
Data: Alpaca IEX (free tier) M5 bars for training, live for signals

Setup:
  export ALPACA_API_KEY="your_key"
  export ALPACA_SECRET_KEY="your_secret"
  python3 paper_trader_alpaca.py

Dashboard: http://localhost:8501 (if streamlit installed)
"""
import warnings; warnings.filterwarnings("ignore")
import os, sys, json, time, logging
import numpy as np, pandas as pd
from datetime import datetime, timezone, timedelta
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ═══════════════════════════════════════════════════════════════
# ALPACA SDK
# ═══════════════════════════════════════════════════════════════
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest, LimitOrderRequest,
    TakeProfitRequest, StopLossRequest,
    GetOrdersRequest, ClosePositionRequest,
    ReplaceOrderRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestBarRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
ALPACA_KEY = os.environ.get("ALPACA_API_KEY", "")
ALPACA_SECRET = os.environ.get("ALPACA_SECRET_KEY", "")

if not ALPACA_KEY or not ALPACA_SECRET:
    print("ERROR: Set ALPACA_API_KEY and ALPACA_SECRET_KEY")
    sys.exit(1)

# ML & Trading parameters (exact match with backtest)
TW = 2000           # Training window (last N labeled bars)
CONF = 0.58         # Minimum confidence threshold
RISK_PCT = 1.0      # Risk 1% of allocated capital per trade
COOLDOWN_SEC = 300   # 5 min cooldown after a trade
SCAN_INTERVAL = 300  # Scan every 5 minutes (matches M5 candle = matches backtest)
TIMEOUT_BARS = 8     # Max candles before timeout close (MC=8 = 40 min)
TRAINING_DAYS = 120  # Days of M5 data for training

# Top 2 from backtest: NVDA (#1) and GOOGL (#2)
# Capital = ~1 share each, 1% risk per trade
STOCKS = {
    "GOOGL": {"sl": 0.5, "tp": 1.5, "mc": 8, "capital": 280.0},
    "NVDA":  {"sl": 0.5, "tp": 1.5, "mc": 8, "capital": 170.0},
}

# State & logging
STATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alpaca_state")
os.makedirs(STATE_DIR, exist_ok=True)
LOG_FILE = os.path.join(STATE_DIR, "paper_trader.log")
TRADES_FILE = os.path.join(STATE_DIR, "trades.csv")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger("alpaca_paper")

# ═══════════════════════════════════════════════════════════════
# ALPACA CLIENTS
# ═══════════════════════════════════════════════════════════════
trade_client = TradingClient(ALPACA_KEY, ALPACA_SECRET, paper=True)
data_client = StockHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)

# ═══════════════════════════════════════════════════════════════
# STATE MANAGEMENT
# ═══════════════════════════════════════════════════════════════
# Track per-stock capital (starts at $100 each, adjusts with P&L)
state_path = os.path.join(STATE_DIR, "state.json")

def load_state():
    if os.path.exists(state_path):
        with open(state_path) as f:
            return json.load(f)
    # Initialize fresh state
    return {
        "capitals": {sym: cfg["capital"] for sym, cfg in STOCKS.items()},
        "cooldowns": {},      # sym -> ISO timestamp when cooldown expires
        "entry_times": {},    # sym -> ISO timestamp when position was entered
        "total_trades": 0,
        "total_wins": 0,
        "total_pnl": 0.0,
    }

def save_state(state):
    with open(state_path, "w") as f:
        json.dump(state, f, indent=2, default=str)

# ═══════════════════════════════════════════════════════════════
# FEATURES (exact copy from backtest — 62 features)
# ═══════════════════════════════════════════════════════════════
def _rsi(c, p=14):
    d = c.diff(); g = d.where(d > 0, 0.); l = (-d).where(d < 0, 0.)
    return 100 - (100 / (1 + g.ewm(alpha=1/p, min_periods=p).mean() / l.ewm(alpha=1/p, min_periods=p).mean()))

def _ema(c, p): return c.ewm(span=p, adjust=False).mean()

def calc_atr(df, p=14):
    h, l, c = df["high"], df["low"], df["close"]
    return pd.concat([h-l, (h-c.shift(1)).abs(), (l-c.shift(1)).abs()], axis=1).max(axis=1).rolling(p).mean()

def build_features(df):
    c=df["close"].astype(float);h=df["high"].astype(float);l=df["low"].astype(float);o=df["open"].astype(float)
    F=pd.DataFrame(index=df.index)
    F["rsi14"]=_rsi(c,14);F["rsi7"]=_rsi(c,7);F["rsi21"]=_rsi(c,21)
    F["rsi14_slope"]=F["rsi14"].diff(3);F["rsi_divergence"]=c.pct_change(5)-F["rsi14"].pct_change(5)
    m=c.rolling(20).mean();sd=c.rolling(20).std(ddof=0);bu=m+2*sd;bl=m-2*sd;bw=(4*sd)/m
    F["bb_position"]=(c-bl)/(bu-bl);F["bb_width"]=bw;F["bb_width_change"]=bw.pct_change(5)
    F["bb_squeeze"]=(bw.rolling(100).rank(pct=True)<0.2).astype(float)
    F["dist_bb_upper"]=(c-bu)/c;F["dist_bb_lower"]=(c-bl)/c
    e3,e8,e21,e50,e200=_ema(c,3),_ema(c,8),_ema(c,21),_ema(c,50),_ema(c,200)
    F["ema_3_8_diff"]=(e3-e8)/c;F["ema_8_21_diff"]=(e8-e21)/c;F["ema_21_50_diff"]=(e21-e50)/c
    F["price_vs_ema50"]=(c-e50)/c;F["price_vs_ema200"]=(c-e200)/c
    F["ema_3_8_cross"]=((e3>e8).astype(int)-(e3.shift(1)>e8.shift(1)).astype(int))
    F["trend_strength"]=((c>e50)&(c>e200)&(e50>e200)).astype(float)-((c<e50)&(c<e200)&(e50<e200)).astype(float)
    ml=_ema(c,12)-_ema(c,26);sl=_ema(ml,9);hist=ml-sl
    F["macd_hist"]=hist/c;F["macd_hist_slope"]=hist.diff(2)/c
    F["macd_cross"]=((ml>sl).astype(int)-(ml.shift(1)>sl.shift(1)).astype(int));F["macd_above_zero"]=(ml>0).astype(float)
    r=_rsi(c,14);rmin=r.rolling(14).min();rmax=r.rolling(14).max()
    sk=((r-rmin)/(rmax-rmin)*100).replace([np.inf,-np.inf],np.nan).rolling(3).mean()
    F["stoch_rsi_k"]=sk;F["stoch_rsi_slope"]=sk.diff(3)
    tr=pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1);at=tr.rolling(14).mean()
    F["atr_pct"]=at/c;F["atr_change"]=at.pct_change(5);F["volatility_regime"]=at.rolling(50).rank(pct=True)
    hh=h.rolling(14).max();ll=l.rolling(14).min();F["williams_r"]=-100*(hh-c)/(hh-ll)
    tp=(h+l+c)/3;sma=tp.rolling(20).mean();mad=tp.rolling(20).apply(lambda x:np.abs(x-x.mean()).mean(),raw=True)
    F["cci_20"]=(tp-sma)/(0.015*mad);F["cci_slope"]=F["cci_20"].diff(3)
    up=h-h.shift(1);dn=l.shift(1)-l
    pdm=pd.Series(np.where((up>dn)&(up>0),up,0),index=h.index);mdm=pd.Series(np.where((dn>up)&(dn>0),dn,0),index=h.index)
    atr2=tr.ewm(span=14,adjust=False).mean();pdi=100*pdm.ewm(span=14,adjust=False).mean()/atr2;mdi=100*mdm.ewm(span=14,adjust=False).mean()/atr2
    dx=100*(pdi-mdi).abs()/(pdi+mdi);F["adx"]=dx.ewm(span=14,adjust=False).mean();F["di_diff"]=(pdi-mdi)/100
    body=(c-o).abs();rng=h-l;uw=h-pd.concat([c,o],axis=1).max(axis=1);lw=pd.concat([c,o],axis=1).min(axis=1)-l
    F["body_pct"]=body/rng.replace(0,np.nan);F["upper_wick_pct"]=uw/rng.replace(0,np.nan)
    F["lower_wick_pct"]=lw/rng.replace(0,np.nan);F["is_bullish"]=(c>o).astype(float);F["body_vs_atr"]=body/at
    pb=c.shift(1)-o.shift(1);cb=c-o
    F["engulfing_bull"]=((pb<0)&(cb>0)&(o<=c.shift(1))&(c>=o.shift(1))).astype(float)
    F["engulfing_bear"]=((pb>0)&(cb<0)&(o>=c.shift(1))&(c<=o.shift(1))).astype(float)
    F["hammer"]=((lw>body*2)&(lw>uw*2)&(rng>at*0.3)).astype(float)
    F["shooting_star"]=((uw>body*2)&(uw>lw*2)&(rng>at*0.3)).astype(float)
    for p in [1,2,3,5,10,20]:F["return_%d"%p]=c.pct_change(p)
    F["momentum_5"]=c/c.shift(5)-1;F["momentum_10"]=c/c.shift(10)-1
    up2=(c>o).astype(int);F["consec_up"]=up2.rolling(5).sum();F["consec_down"]=(1-up2).rolling(5).sum()
    F["hour"]=df.index.hour;F["day_of_week"]=df.index.day_of_week
    F["dist_high_20"]=(c-h.rolling(20).max())/c;F["dist_low_20"]=(c-l.rolling(20).min())/c
    F["dist_high_50"]=(c-h.rolling(50).max())/c;F["dist_low_50"]=(c-l.rolling(50).min())/c
    F["intracandle_move"]=(c-o)/at;F["candle_progress"]=(c-l)/rng.replace(0,np.nan)
    return F.replace([np.inf,-np.inf],np.nan)

# ═══════════════════════════════════════════════════════════════
# LABELS (V10 exact: NaN for both-fail)
# ═══════════════════════════════════════════════════════════════
def gen_labels(df, sl_m, tp_m, mc):
    atr = calc_atr(df, 14)
    cv = df["close"].values.astype(float); hv = df["high"].values.astype(float)
    lv = df["low"].values.astype(float); av = atr.values.astype(float)
    n = len(df); labels = np.full(n, np.nan)
    for i in range(n - mc):
        a = av[i]
        if np.isnan(a) or a <= 0: continue
        e = cv[i]; sd = sl_m * a; td = tp_m * a
        lsl=e-sd;ltp=e+td;lslb=mc+1;ltpb=mc+1
        for j in range(1, mc+1):
            k = i + j
            if k >= n: break
            if lv[k] <= lsl and lslb > mc: lslb = j
            if hv[k] >= ltp and ltpb > mc: ltpb = j
            if lslb <= mc and ltpb <= mc: break
        ssl=e+sd;stp=e-td;sslb=mc+1;stpb=mc+1
        for j in range(1, mc+1):
            k = i + j
            if k >= n: break
            if hv[k] >= ssl and sslb > mc: sslb = j
            if lv[k] <= stp and stpb > mc: stpb = j
            if sslb <= mc and stpb <= mc: break
        lw = ltpb < lslb; sw = stpb < sslb
        if lw and not sw: labels[i] = 1
        elif sw and not lw: labels[i] = 0
        elif lw and sw: labels[i] = 1 if ltpb <= stpb else 0
        elif lslb > mc and sslb <= mc: labels[i] = 1
        elif sslb > mc and lslb <= mc: labels[i] = 0
    return pd.Series(labels, index=df.index)

# ═══════════════════════════════════════════════════════════════
# DATA FETCHING (optimized with caching)
# ═══════════════════════════════════════════════════════════════
_m5_cache = {}  # {sym: DataFrame} — persists between scan cycles
_cache_initialized = False

def fetch_m5_all_stocks_initial():
    """Fetch full 120 days of M5 data for ALL stocks at once. Called once at startup."""
    global _m5_cache, _cache_initialized
    log.info("📥 Initial data fetch for all stocks (120 days)...")
    for sym in STOCKS:
        m5 = _fetch_m5_raw(sym, TRAINING_DAYS)
        if m5 is not None and len(m5) > 0:
            _m5_cache[sym] = m5
            log.info("   %s: %d bars cached" % (sym, len(m5)))
        else:
            log.warning("   %s: FAILED to fetch data" % sym)
    _cache_initialized = True
    log.info("📥 Initial fetch complete: %d/%d stocks cached" % (len(_m5_cache), len(STOCKS)))

def update_m5_cache():
    """Fetch only last 1 day of new bars for all stocks, append to cache."""
    for sym in STOCKS:
        if sym not in _m5_cache:
            # Full fetch for missing stock
            m5 = _fetch_m5_raw(sym, TRAINING_DAYS)
            if m5 is not None: _m5_cache[sym] = m5
            continue
        # Only fetch last 1 day of new data
        new_bars = _fetch_m5_raw(sym, 1)
        if new_bars is not None and len(new_bars) > 0:
            combined = pd.concat([_m5_cache[sym], new_bars]).sort_index()
            combined = combined[~combined.index.duplicated(keep="last")]
            _m5_cache[sym] = combined

def get_cached_m5(symbol):
    """Get cached M5 data for a symbol."""
    return _m5_cache.get(symbol)

def _fetch_m5_raw(symbol, days):
    """Raw M5 fetch from Alpaca API (used by cache functions)."""
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    all_bars = []
    chunk_start = start
    chunk_size = timedelta(days=7)
    while chunk_start < end:
        chunk_end = min(chunk_start + chunk_size, end)
        try:
            req = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                start=chunk_start, end=chunk_end, feed="iex"
            )
            df = data_client.get_stock_bars(req).df
            if hasattr(df.index, 'droplevel') and df.index.nlevels > 1:
                df = df.droplevel(0)
            if len(df) > 0:
                all_bars.append(df)
        except Exception as e:
            log.warning("Data fetch error %s: %s" % (symbol, e))
        chunk_start = chunk_end
        time.sleep(0.12)
    if not all_bars:
        return None
    combined = pd.concat(all_bars).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    combined.index.name = "timestamp"
    return combined

def get_latest_prices_batch():
    """Fetch latest prices for ALL stocks in one API call."""
    try:
        symbols = list(STOCKS.keys())
        req = StockLatestBarRequest(symbol_or_symbols=symbols, feed="iex")
        bars = data_client.get_stock_latest_bar(req)
        return {sym: float(bars[sym].close) for sym in bars}
    except Exception as e:
        log.warning("Batch price fetch error: %s" % e)
        return {}

# ═══════════════════════════════════════════════════════════════
# ML PREDICTION (exact match with backtest)
# ═══════════════════════════════════════════════════════════════
def ml_predict(m5, cfg):
    """
    Train ML on recent data and predict direction.
    FIXED: Matches backtest exactly — uses pre-computed F_all/tgt_all/atr_all
    and slices UP TO the latest bar (no lookahead bias).
    Returns: dict with dir, conf, price, atr, sl_price, tp_price
    or None if no signal.
    """
    if len(m5) < TW + 200:
        return None

    # Compute features, labels, ATR on ALL available data
    F_all = build_features(m5).fillna(0)
    atr_all = calc_atr(m5, 14)
    tgt_all = gen_labels(m5, cfg["sl"], cfg["tp"], cfg["mc"])

    # CRITICAL: Slice to latest bar only (matches backtest's .loc[:scan_time])
    # The latest bar IS the current bar since we just fetched up-to-now data
    scan_time = m5.index[-1]
    F_up = F_all.loc[:scan_time].fillna(0)
    tgt_up = tgt_all.loc[:scan_time]
    atr_up = atr_all.loc[:scan_time]

    # Get valid labeled bars (same as backtest)
    valid = F_up.notna().all(axis=1) & tgt_up.notna()
    Fv = F_up[valid]; tv = tgt_up[valid]

    if len(Fv) < TW:
        return None

    # Train on last TW valid bars (exact backtest logic)
    tr_end = len(Fv) - 1; tr_start = max(0, tr_end - TW)
    Xtr = Fv.iloc[tr_start:tr_end].values; ytr = tv.iloc[tr_start:tr_end].values

    if len(np.unique(ytr)) < 2:
        return None

    sc = StandardScaler(); Xs = sc.fit_transform(Xtr)
    gb = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.05,
                                    min_samples_leaf=25, subsample=0.8, random_state=42)
    rf = RandomForestClassifier(n_estimators=80, max_depth=4, min_samples_leaf=25,
                                random_state=42, n_jobs=-1)
    gb.fit(Xs, ytr); rf.fit(Xs, ytr)

    # Predict on the LATEST bar's features (same as backtest's F_up.iloc[[-1]])
    latest = F_up.iloc[[-1]].values; X = sc.transform(latest)
    p = (gb.predict_proba(X)[0][1] + rf.predict_proba(X)[0][1]) / 2

    price = float(m5["close"].iloc[-1])
    atr_val = float(atr_up.iloc[-1])
    if np.isnan(atr_val) or atr_val <= 0:
        return None

    conf = max(p, 1 - p)
    direction = "LONG" if p >= 0.5 else "SHORT"

    if conf < CONF:
        return None

    # Calculate SL/TP prices
    sl_dist = cfg["sl"] * atr_val
    tp_dist = cfg["tp"] * atr_val

    if direction == "LONG":
        sl_price = price - sl_dist
        tp_price = price + tp_dist
    else:
        sl_price = price + sl_dist
        tp_price = price - tp_dist

    return {
        "dir": direction,
        "conf": round(conf * 100, 1),
        "price": price,
        "atr": atr_val,
        "sl_price": sl_price,
        "tp_price": tp_price,
        "sl_dist": sl_dist,
    }

# ═══════════════════════════════════════════════════════════════
# TRADING ACTIONS
# ═══════════════════════════════════════════════════════════════
def has_position(symbol):
    """Check if we have an open position in this symbol."""
    try:
        pos = trade_client.get_open_position(symbol)
        return True, pos
    except Exception:
        return False, None

def has_pending_orders(symbol):
    """Check if we have pending bracket orders for this symbol."""
    try:
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
        orders = trade_client.get_orders(req)
        return len(orders) > 0
    except Exception:
        return False

def place_bracket_order(symbol, direction, qty, sl_price, tp_price):
    """Place a bracket order: entry + SL + TP. Whole shares only."""
    side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
    sl_rounded = round(sl_price, 2)
    tp_rounded = round(tp_price, 2)
    try:
        order = trade_client.submit_order(
            MarketOrderRequest(
                symbol=symbol,
                qty=int(qty),
                side=side,
                time_in_force=TimeInForce.GTC,
                order_class="bracket",
                take_profit=TakeProfitRequest(limit_price=tp_rounded),
                stop_loss=StopLossRequest(stop_price=sl_rounded),
            )
        )
        return order
    except Exception as e:
        log.error("Order failed %s: %s" % (symbol, e))
        return None

def adjust_sl_tp_to_fill(order, direction, sl_dist):
    """After market order fills, adjust SL/TP legs to be properly distanced from actual fill price.
    Always returns fill_price if available, even if leg adjustments fail."""
    # Step 1: Get the actual fill price (separate from leg adjustment)
    fill_price = None
    try:
        for _ in range(10):
            updated = trade_client.get_order_by_id(order.id)
            if updated.filled_avg_price is not None:
                break
            time.sleep(0.3)
        
        if updated.filled_avg_price is None:
            log.warning("   Could not get fill price for %s, SL/TP not adjusted" % order.symbol)
            return None
        
        fill_price = float(updated.filled_avg_price)
    except Exception as e:
        log.warning("   Failed to fetch fill price: %s" % e)
        return None
    
    # Step 2: Calculate correct SL/TP from actual fill
    if direction == "LONG":
        new_sl = round(fill_price - sl_dist, 2)
        new_tp = round(fill_price + (sl_dist * 3), 2)
    else:
        new_sl = round(fill_price + sl_dist, 2)
        new_tp = round(fill_price - (sl_dist * 3), 2)
    
    # Step 3: Adjust each leg independently (one failure doesn't block the other)
    if updated.legs:
        for leg in updated.legs:
            leg_type = str(leg.type)
            try:
                if "stop" in leg_type.lower():
                    trade_client.replace_order_by_id(
                        leg.id,
                        ReplaceOrderRequest(stop_price=new_sl, qty=int(updated.qty))
                    )
                    log.info("   SL adjusted: → $%.2f (fill=$%.2f, dist=$%.2f)" % (new_sl, fill_price, sl_dist))
                elif "limit" in leg_type.lower():
                    trade_client.replace_order_by_id(
                        leg.id,
                        ReplaceOrderRequest(limit_price=new_tp, qty=int(updated.qty))
                    )
                    log.info("   TP adjusted: → $%.2f (fill=$%.2f, dist=$%.2f)" % (new_tp, fill_price, sl_dist * 3))
            except Exception as e:
                log.warning("   %s leg adjust skipped (unchanged or error): %s" % (leg_type, e))
    
    # Always return fill_price — caller needs it regardless of leg adjustment outcome
    return fill_price

def close_position_market(symbol):
    """Force close a position (for timeout)."""
    try:
        trade_client.close_position(symbol)
        log.info("TIMEOUT CLOSE: %s" % symbol)
        return True
    except Exception as e:
        log.warning("Close failed %s: %s" % (symbol, e))
        return False

def cancel_open_orders(symbol):
    """Cancel all open orders for a symbol."""
    try:
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
        orders = trade_client.get_orders(req)
        for o in orders:
            trade_client.cancel_order_by_id(o.id)
        return len(orders)
    except Exception:
        return 0

# ═══════════════════════════════════════════════════════════════
# TRADE LOGGING
# ═══════════════════════════════════════════════════════════════
def log_trade(sym, direction, entry_price, exit_price, result, pnl, conf):
    """Append trade to CSV log."""
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "symbol": sym,
        "direction": direction,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "result": result,
        "pnl": round(pnl, 4),
        "confidence": conf,
    }
    df = pd.DataFrame([row])
    if os.path.exists(TRADES_FILE):
        df.to_csv(TRADES_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(TRADES_FILE, index=False)

# ═══════════════════════════════════════════════════════════════
# CHECK TIMEOUT (MC=8 = 40 minutes)
# ═══════════════════════════════════════════════════════════════
def check_timeouts(state):
    """Close positions that have been open longer than MC * 5 minutes."""
    # Only process timeouts when market is open — close orders won't fill otherwise
    try:
        clock = trade_client.get_clock()
        if not clock.is_open:
            return
    except Exception:
        return  # Can't verify market status — skip timeouts this cycle

    now = datetime.now(timezone.utc)
    for sym in list(state["entry_times"].keys()):
        entry_time = datetime.fromisoformat(state["entry_times"][sym])
        cfg = STOCKS.get(sym, {})
        timeout_sec = cfg.get("mc", 8) * 5 * 60  # MC * 5 min

        if (now - entry_time).total_seconds() >= timeout_sec:
            has_pos, pos = has_position(sym)
            if has_pos:
                try:
                    # Cancel remaining SL/TP orders first
                    cancel_open_orders(sym)
                    time.sleep(0.5)
                    # Close at market
                    close_position_market(sym)
                    time.sleep(1.0)

                    # Verify position is actually closed before logging
                    still_open, _ = has_position(sym)
                    if still_open:
                        log.warning("⏰ TIMEOUT %s: close order sent but position still open — will retry next cycle" % sym)
                        continue  # Don't clean up tracking — retry next cycle

                    # Get actual fill price from the close order
                    entry_price = float(pos.avg_entry_price)
                    qty = abs(float(pos.qty))
                    side = str(pos.side).lower() if hasattr(pos.side, 'lower') else str(pos.side).split('.')[-1].lower()
                    # Try to get fill from Alpaca's recent orders
                    exit_price = entry_price  # fallback
                    try:
                        req = GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[sym], limit=5)
                        recent = trade_client.get_orders(req)
                        for o in recent:
                            if o.filled_avg_price is not None and float(o.filled_qty or 0) > 0:
                                if str(o.type).lower() in ("market", "ordertype.market"):
                                    exit_price = float(o.filled_avg_price)
                                    break
                    except Exception:
                        # Fallback: use batch price
                        prices = get_latest_prices_batch()
                        exit_price = prices.get(sym, entry_price)

                    if side == "long":
                        pnl = (exit_price - entry_price) * qty
                    else:
                        pnl = (entry_price - exit_price) * qty
                    state["capitals"][sym] = state["capitals"].get(sym, 100.0) + pnl
                    state["total_trades"] += 1
                    state["total_pnl"] += pnl
                    if pnl > 0: state["total_wins"] += 1
                    log_trade(sym, side, entry_price, exit_price, "TIMEOUT", pnl, 0)
                    log.info("⏰ TIMEOUT %s | entry=%.2f exit=%.2f | P&L=$%.3f" % (
                        sym, entry_price, exit_price, pnl))
                except Exception as e:
                    log.error("Timeout handling error %s: %s" % (sym, e))

            # Always clean up tracking (whether position existed or not)
            state["entry_times"].pop(sym, None)
            state.get("entry_prices", {}).pop(sym, None)
            state.get("entry_sides", {}).pop(sym, None)
            state.get("entry_confs", {}).pop(sym, None)

# ═══════════════════════════════════════════════════════════════
# CHECK CLOSED POSITIONS (detect SL/TP fills)
# ═══════════════════════════════════════════════════════════════
def check_closed_trades(state):
    """Check if any tracked positions have been closed by SL/TP."""
    for sym in list(state["entry_times"].keys()):
        has_pos, _ = has_position(sym)
        if not has_pos and not has_pending_orders(sym):
            # Position was closed (SL or TP hit)
            trade_logged = False
            try:
                req = GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[sym], limit=20)
                closed = trade_client.get_orders(req)
                
                # Find the order that actually FILLED (not cancelled replacements)
                # Sort by filled_at descending to get the MOST RECENT fill first
                fill_candidates = []
                for o in closed:
                    if o.filled_avg_price is not None and float(o.filled_qty or 0) > 0:
                        if str(o.type).lower() in ("ordertype.stop", "ordertype.limit", "stop", "limit"):
                            fill_candidates.append(o)
                
                # Pick the most recently filled one
                fill_order = None
                if fill_candidates:
                    fill_candidates.sort(key=lambda o: o.filled_at or o.updated_at or o.created_at, reverse=True)
                    fill_order = fill_candidates[0]
                
                if fill_order is None:
                    # Fallback: just find any most recent order with a fill price
                    for o in sorted(closed, key=lambda o: o.filled_at or o.updated_at or o.created_at, reverse=True):
                        if o.filled_avg_price is not None and float(o.filled_qty or 0) > 0:
                            fill_order = o
                            break
                
                if fill_order:
                    result = "TP_HIT" if "limit" in str(fill_order.type).lower() else "SL_HIT"
                    fill_price = float(fill_order.filled_avg_price)
                    entry_price = float(state.get("entry_prices", {}).get(sym, 0))
                    side = state.get("entry_sides", {}).get(sym, "long")
                    qty = float(fill_order.filled_qty)

                    if side == "long":
                        pnl = (fill_price - entry_price) * qty
                    else:
                        pnl = (entry_price - fill_price) * qty

                    state["capitals"][sym] = state["capitals"].get(sym, 100.0) + pnl
                    state["total_trades"] += 1
                    state["total_pnl"] += pnl
                    if pnl > 0: state["total_wins"] += 1
                    log_trade(sym, side, entry_price, fill_price, result, pnl,
                             state.get("entry_confs", {}).get(sym, 0))
                    log.info("✅ %s %s | entry=%.2f exit=%.2f | P&L=$%.3f" % (
                        result, sym, entry_price, fill_price, pnl))
                    trade_logged = True
                else:
                    log.warning("⚠️ %s: Position closed but no fill found in orders" % sym)
                    
            except Exception as e:
                log.warning("Check closed error %s: %s" % (sym, e))

            # Clean up tracking — only if trade was logged or we're sure position is gone
            if trade_logged or (not has_position(sym)[0]):
                state["entry_times"].pop(sym, None)
                state.get("entry_prices", {}).pop(sym, None)
                state.get("entry_sides", {}).pop(sym, None)
                state.get("entry_confs", {}).pop(sym, None)

# ═══════════════════════════════════════════════════════════════
# MARKET HOURS CHECK
# ═══════════════════════════════════════════════════════════════
def is_market_open():
    """Check if US market is open."""
    try:
        clock = trade_client.get_clock()
        return clock.is_open
    except Exception:
        return False

# ═══════════════════════════════════════════════════════════════
# CANDLE SYNC — wait for M5 boundary + publication buffer
# ═══════════════════════════════════════════════════════════════
def wait_for_candle_close():
    """Sleep until the next M5 candle boundary + 3s buffer for Alpaca to publish the bar.
    Alpaca staff confirmed bars are available ~20ms-3s after bar period ends.
    We wait until boundary + 3s to be safe, then scan immediately.
    This reduces signal delay from ~2.6 min avg to ~3-5 seconds."""
    now = datetime.now(timezone.utc)
    # Next M5 boundary: ceiling to next 5-minute mark
    minute = now.minute
    next_boundary_min = ((minute // 5) + 1) * 5
    if next_boundary_min >= 60:
        next_boundary = (now.replace(minute=0, second=0, microsecond=0)
                         + timedelta(hours=1))
    else:
        next_boundary = now.replace(minute=next_boundary_min, second=0, microsecond=0)
    # Add 3s buffer for Alpaca bar publication
    target = next_boundary + timedelta(seconds=3)
    wait_secs = (target - now).total_seconds()
    if wait_secs <= 0:
        wait_secs = 0.1  # Already past boundary, scan immediately
    log.info("⏳ Next M5 candle at %s UTC, scanning at +3s (wait %.0fs)" % (
        next_boundary.strftime("%H:%M:%S"), wait_secs))
    time.sleep(wait_secs)

# ═══════════════════════════════════════════════════════════════
# MAIN SCAN LOOP
# ═══════════════════════════════════════════════════════════════
def run_scan_cycle(state):
    """One full scan cycle across all stocks."""
    now = datetime.now(timezone.utc)

    # 1. Check for timeout closes
    check_timeouts(state)

    # 2. Check for SL/TP fills on tracked positions
    check_closed_trades(state)

    # 3. Update data cache (fetch only new bars, not full 120 days)
    if not _cache_initialized:
        fetch_m5_all_stocks_initial()
    else:
        update_m5_cache()

    # 4. Batch fetch all latest prices at once
    live_prices = get_latest_prices_batch()

    # 5. Scan each stock for new signals
    for sym, cfg in STOCKS.items():
        # Skip if position already open
        if sym in state.get("entry_times", {}):
            continue

        # Skip if in cooldown
        cd = state.get("cooldowns", {}).get(sym)
        if cd and datetime.fromisoformat(cd) > now:
            continue

        # Skip if we already have a position or pending orders
        has_pos, _ = has_position(sym)
        if has_pos or has_pending_orders(sym):
            continue

        # Get cached M5 data
        log.info("🔍 Scanning %s..." % sym)
        m5 = get_cached_m5(sym)
        if m5 is None or len(m5) < TW + 200:
            log.info("   %s: Not enough data (%d bars)" % (sym, len(m5) if m5 is not None else 0))
            continue

        # Make a copy to avoid modifying cache
        m5 = m5.copy()

        # Drop the last bar if it might be partially formed (incomplete candle)
        # The backtest only uses complete bars from the CSV, so we match that
        # A bar is likely incomplete if it was created within the last 5 minutes
        if len(m5) > 1:
            last_bar_time = m5.index[-1]
            now_utc = datetime.now(timezone.utc)
            # If last bar started less than 5 min ago, it's still forming — drop it
            if (now_utc - last_bar_time.to_pydatetime()).total_seconds() < 300:
                m5 = m5.iloc[:-1]

        signal = ml_predict(m5, cfg)
        if signal is None:
            log.info("   %s: No signal (conf below %.0f%%)" % (sym, CONF * 100))
            continue

        # Get fresh live price from batch fetch
        live_price = live_prices.get(sym)
        if live_price is None:
            live_price = signal["price"]

        # STALE SIGNAL CHECK: skip if market moved too far from signal price
        # If gap > 3 × SL distance (1.5 × ATR), the signal is very stale
        price_gap = abs(signal["price"] - live_price)
        if price_gap > signal["sl_dist"] * 3:
            log.info("   %s: SKIP — price moved too far (gap=$%.2f > 3×SL=$%.2f)" % (
                sym, price_gap, signal["sl_dist"] * 3))
            continue

        # ANCHOR SL/TP TO LIVE PRICE (not signal price)
        # This ensures SL is always 0.5×ATR from actual entry, R:R always 3:1
        if signal["dir"] == "LONG":
            sl_price = live_price - signal["sl_dist"]
            tp_price = live_price + (signal["sl_dist"] * 3)  # TP = 1.5×ATR = 3× SL dist
        else:
            sl_price = live_price + signal["sl_dist"]
            tp_price = live_price - (signal["sl_dist"] * 3)

        # Calculate position size: risk 1% of allocated capital
        cap = state["capitals"].get(sym, cfg["capital"])
        risk_amount = cap * RISK_PCT / 100
        if risk_amount <= 0 or signal["sl_dist"] <= 0:
            continue

        # Qty = risk_amount / sl_distance (in price terms per share)
        qty_raw = risk_amount / signal["sl_dist"]
        # Bracket orders require whole shares — round to nearest int (min 1)
        qty = max(1, round(qty_raw))

        # Recalculate actual risk with whole shares
        actual_risk = qty * signal["sl_dist"]

        # Notional with whole shares
        notional = qty * live_price

        # Ensure SL/TP pass Alpaca validation (must be on correct side of base_price)
        # Use wider margin (0.02) to account for price drift between live_price and Alpaca's base_price
        margin = max(0.02, signal["sl_dist"] * 0.1)  # at least $0.02 or 10% of SL distance
        if signal["dir"] == "LONG":
            if sl_price >= live_price - margin:
                sl_final = round(live_price - margin, 2)
            else:
                sl_final = round(sl_price, 2)
            if tp_price <= live_price + margin:
                tp_final = round(live_price + margin, 2)
            else:
                tp_final = round(tp_price, 2)
        else:
            if sl_price <= live_price + margin:
                sl_final = round(live_price + margin, 2)
            else:
                sl_final = round(sl_price, 2)
            if tp_price >= live_price - margin:
                tp_final = round(live_price - margin, 2)
            else:
                tp_final = round(tp_price, 2)

        log.info("📊 SIGNAL %s %s | conf=%.1f%% | sig=%.2f live=%.2f gap=%.2f | SL=%.2f TP=%.2f | sl_d=%.2f | qty=%d ($%.0f)" % (
            sym, signal["dir"], signal["conf"], signal["price"], live_price, price_gap,
            sl_final, tp_final, signal["sl_dist"], qty, notional))

        order = place_bracket_order(sym, signal["dir"], qty, sl_final, tp_final)
        if order:
            log.info("✅ ORDER PLACED %s | id=%s | status=%s" % (sym, order.id, order.status))
            
            # CRITICAL: Adjust SL/TP to actual fill price
            # Market order fill can differ from live_price, so SL/TP must be recalculated
            fill_price = adjust_sl_tp_to_fill(order, signal["dir"], signal["sl_dist"])
            if fill_price:
                log.info("   Fill: $%.2f (live was $%.2f, diff=$%.2f)" % (
                    fill_price, live_price, abs(fill_price - live_price)))
                # Store actual fill price, not signal price
                state.setdefault("entry_prices", {})[sym] = fill_price
            else:
                # Last resort: query fill one more time before falling back
                try:
                    recheck = trade_client.get_order_by_id(order.id)
                    if recheck.filled_avg_price is not None:
                        fallback_fill = float(recheck.filled_avg_price)
                        log.warning("   Using re-fetched fill: $%.2f (adjust failed)" % fallback_fill)
                        state.setdefault("entry_prices", {})[sym] = fallback_fill
                    else:
                        log.warning("   No fill price available, using live_price $%.2f as fallback" % live_price)
                        state.setdefault("entry_prices", {})[sym] = live_price
                except Exception:
                    log.warning("   Fill re-fetch failed, using live_price $%.2f as fallback" % live_price)
                    state.setdefault("entry_prices", {})[sym] = live_price
            
            # Track the position
            state.setdefault("entry_times", {})[sym] = now.isoformat()
            state.setdefault("entry_sides", {})[sym] = "long" if signal["dir"] == "LONG" else "short"
            state.setdefault("entry_confs", {})[sym] = signal["conf"]
            state.setdefault("cooldowns", {})[sym] = (now + timedelta(seconds=COOLDOWN_SEC)).isoformat()
        else:
            log.error("❌ ORDER FAILED %s" % sym)

    save_state(state)

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    log.info("=" * 60)
    log.info("  ALPACA PAPER TRADER — US STOCKS ML STRATEGY")
    log.info("  Stocks: %s" % ", ".join(STOCKS.keys()))
    log.info("  Capital: $%.0f per stock | Risk: %.0f%%/trade" % (
        list(STOCKS.values())[0]["capital"], RISK_PCT))
    log.info("  Config: conf%.0f | SL=%.1f×ATR | TP=%.1f×ATR | MC=%d" % (
        CONF*100, list(STOCKS.values())[0]["sl"], list(STOCKS.values())[0]["tp"],
        list(STOCKS.values())[0]["mc"]))
    log.info("  Scan interval: %ds | Cooldown: %ds" % (SCAN_INTERVAL, COOLDOWN_SEC))
    log.info("  State: %s" % STATE_DIR)
    log.info("  Trades log: %s" % TRADES_FILE)
    log.info("=" * 60)

    # Verify connection
    try:
        acct = trade_client.get_account()
        log.info("📊 Account: equity=$%s cash=$%s buying_power=$%s" % (
            acct.equity, acct.cash, acct.buying_power))
    except Exception as e:
        log.error("Cannot connect to Alpaca: %s" % e)
        sys.exit(1)

    state = load_state()
    log.info("State loaded: %d trades, $%.2f total P&L" % (
        state["total_trades"], state["total_pnl"]))

    scan_count = 0
    while True:
        try:
            if is_market_open():
                # Wait for the next M5 candle to close + 3s publication buffer
                wait_for_candle_close()
                scan_count += 1
                log.info("─── Scan #%d | %s ───" % (
                    scan_count, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")))
                run_scan_cycle(state)

                # Print summary
                total_cap = sum(state["capitals"].values())
                start_cap = sum(cfg["capital"] for cfg in STOCKS.values())
                trades = state["total_trades"]
                wins = state["total_wins"]
                wr = wins / trades * 100 if trades > 0 else 0
                log.info("📈 Portfolio: $%.2f (%+.2f, %+.1f%%) | Trades: %d | WR: %.1f%%" % (
                    total_cap, total_cap - start_cap,
                    (total_cap - start_cap) / start_cap * 100, trades, wr))
            else:
                # Check timeouts even when market is closed
                check_timeouts(state)
                check_closed_trades(state)
                save_state(state)
                log.info("🔒 Market closed. Waiting... (%s UTC)" % (
                    datetime.now(timezone.utc).strftime("%H:%M")))
                time.sleep(60)  # Check every minute when market is closed

        except KeyboardInterrupt:
            log.info("Shutting down...")
            save_state(state)
            break
        except Exception as e:
            log.error("Scan error: %s" % e)
            time.sleep(60)
