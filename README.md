# Quantitative Trading & Analysis Toolkit

A collection of trading strategies, backtesting engines, market scanners, and analysis tools built on top of [OpenAlgo](https://github.com/marketcalls/openalgo) and the Alpaca API.

## What's In Here

### Trading Strategies

| Strategy | Description | Market |
|---|---|---|
| **BTST Bollinger Band Scanner** | Buy-Today-Sell-Tomorrow strategy using Bollinger Band breakouts. Scans NSE universe, enters on BB squeeze breakouts, exits next day. | Indian Equities (NSE) |
| **Crypto RSI + MomBB** | Dual crypto strategies — RSI mean-reversion and Momentum Bollinger Band. Runs on Delta Exchange futures. | Crypto Futures |
| **Binary Options ML System** | Production-grade ensemble ML system (GradientBoosting + RandomForest + XGBoost) with 60+ features, walk-forward validation, multi-timeframe analysis across 8 forex pairs. | Forex |
| **Alpaca Paper Trader** | Paper trading system with real-time position management, slippage tracking, and PnL monitoring via Alpaca API. | US Equities |

### Backtesting & Analysis

| Tool | Description |
|---|---|
| **Multi-Year Backtester** | Walk-forward backtesting framework with per-pair model training, train/validate/test splits, and vectorized prediction |
| **Slippage Analysis Suite** | Measures execution slippage between signal and fill across different order types and market conditions |
| **Timing Analysis** | Analyzes optimal entry/exit timing across different sessions and timeframes |
| **Risk/Reward Checker** | Validates trade setups against configurable R:R thresholds before entry |
| **QuantStats Reports** | Auto-generates full performance reports with Sharpe, Sortino, drawdown analysis |

### Market Data & Scanners

| Tool | Description |
|---|---|
| **OpenAlgo Scanner** | Scans NSE equity universe for BTST setups using real-time data via OpenAlgo API |
| **Bulk Data Downloader** | Downloads historical data for large symbol universes with rate limiting and caching |
| **Deep Scan** | Multi-pass scanner that filters stocks through progressively stricter technical criteria |

### TradingView Indicators

| Indicator | Description |
|---|---|
| **Support/Resistance Indicator** | Pine Script indicator that auto-detects and plots key S/R levels from price action |
| **S/R Simple** | Lightweight version for faster chart loading |

### Monitoring

| Tool | Description |
|---|---|
| **Trading Dashboard** | Streamlit dashboard monitoring all active strategies — BTST, Crypto RSI, and Crypto MomBB — with live position tracking, PnL, and trade logs via SSH to VPS |
| **PnL Checker** | Quick PnL snapshot across all running strategies |

## Tech Stack

- **Languages:** Python, Pine Script
- **ML:** scikit-learn, XGBoost, pandas, NumPy
- **APIs:** OpenAlgo, Alpaca, yfinance
- **Visualization:** Streamlit, QuantStats, Matplotlib
- **Data:** PostgreSQL (via OpenAlgo), Parquet files for historical data
- **Deployment:** VPS with SSH-based monitoring

## Project Structure

```
├── openalgo_scanner/          # Trading strategies and backtesting
│   ├── binary_production.py   # ML ensemble system (60+ features, 3 models)
│   ├── btst_bb_scanner.py     # BTST Bollinger Band scanner
│   ├── deployed_btst_v2.py    # Production BTST strategy
│   ├── crypto_backtest.py     # Crypto strategy backtesting
│   └── ...                    # Additional strategies and utilities
├── dashboard.py               # Streamlit trading dashboard
├── paper_trader_alpaca_original.py  # Alpaca paper trading system
├── slippage_analysis.py       # Execution slippage measurement
├── timing_analysis.py         # Entry/exit timing analysis
├── tradingview_sr_indicator.pine    # TradingView S/R indicator
└── requirements.txt
```

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENALGO_API_KEY="your_openalgo_key"
export ALPACA_API_KEY="your_alpaca_key"
export ALPACA_SECRET_KEY="your_alpaca_secret"
export VPS_HOST="your_vps_ip"
export VPS_PASS="your_vps_password"

# Run the dashboard
streamlit run dashboard.py

# Run a backtest
python openalgo_scanner/binary_production.py
```

## License

MIT
