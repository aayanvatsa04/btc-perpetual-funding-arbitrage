# Funding Rate Arbitrage — Quantitative Trading PoC

A fully automated delta-neutral carry strategy on BTC/USDT perpetual futures, built from scratch in Python. Models funding rate mean reversion using an Ornstein-Uhlenbeck process, backtested over 2 years of real Bybit market data, and deployed as a live paper trading bot.

## Strategy Overview

Crypto perpetual futures use a **funding rate** mechanism — every 8 hours, one side pays the other to keep the contract price anchored to spot. When rates are abnormally high, longs pay shorts; when low or negative, shorts pay longs.

The core insight: **funding rates are mean-reverting by design**. The exchange mechanism itself creates the rubber-band effect. This is modelled as an Ornstein-Uhlenbeck process:

```
dr(t) = θ(μ - r(t))dt + σ dW(t)
```

Where θ is the mean reversion speed, μ is the long-run equilibrium, and σ is volatility. When the current rate deviates more than 1.5 standard deviations from equilibrium, we enter a **delta-neutral** position:

- **Short the perpetual** → collect funding payments from longs
- **Long the equivalent spot** → hedge out all directional price exposure

We collect funding until the rate reverts, then close both legs simultaneously.

## Backtest Results (2 years, BTCUSDT, real Bybit data)

| Metric | Value |
|--------|-------|
| Period | June 2024 – June 2026 |
| Trades | 10 |
| Win rate | 60% |
| Total PnL | +$9.38 USDT |
| Sharpe ratio | **2.26** |
| Max drawdown | -$1.08 USDT |
| Avg holding | 5.3 funding periods (1.8 days) |

Sharpe of 2.26 at $1,000 notional using maker fees (0.020% per leg). All 10 exits were signal exits — mean reversion confirmed on every trade. 8 of 10 trades concentrated in the November–December 2024 BTC bull run when funding rates were genuinely elevated, confirming the strategy is a regime-dependent carry harvester.

## Architecture

```
funding_arb/
├── data/              # Bybit public REST client, pagination, SQLite cache
│   ├── http_client.py
│   ├── funding_rate_fetcher.py
│   ├── price_fetcher.py
│   ├── cache.py
│   └── market_data_service.py
│
├── models/            # Ornstein-Uhlenbeck parameter estimation
│   └── ou_model.py    # OLS-based AR(1) fit → θ, μ, σ, z-score, half-life
│
├── signal/            # Entry/exit decision logic and risk gates
│   └── signal_generator.py  # z-score threshold, fee check, basis stop, kill switch
│
├── backtest/          # Walk-forward backtest engine
│   └── engine.py      # Simulates trades on historical data, computes Sharpe/drawdown
│
└── execution/         # Live and paper trading
    ├── auth_client.py     # HMAC-SHA256 authenticated Bybit client
    ├── order_manager.py   # PostOnly limit orders, fill polling, cancellation
    ├── paper_trader.py    # Paper trading: simulated fills at real live prices
    ├── position_tracker.py # State persistence (JSON), funding PnL, trade log
    └── engine.py          # Main loop: wakes every 8h, evaluates signal, executes
```

**128 unit tests** across all layers. Every module is dependency-injected and fully mockable — no network calls during testing.

## Key Design Decisions

**Maker orders (PostOnly):** This strategy has no urgency — you have 8 hours until the next funding settlement. Posting limit orders at mid price guarantees maker fees (0.020% vs 0.055% taker), cutting round-trip cost from $2.20 to $0.80 at $1,000 notional. This is what makes the strategy economically viable.

**Walk-forward OU fitting:** At each funding interval, the OU model is fitted on the trailing 270-period (90-day) window and used to score the current period. Never peeking at future data — same methodology as a real production signal.

**State persistence:** Position state is written to JSON after every update. If the bot crashes between funding intervals, it resumes managing the open position on restart with no data loss.

**Regime dependence acknowledged:** The strategy fires during elevated-funding regimes (bull markets with high long leverage). In low-volatility periods like mid-2026, rates are too small to clear fees at retail notional. This is documented honestly — the strategy is profitable when and where the carry exists, and flat otherwise.

## Setup

```bash
git clone https://github.com/aayanvatsa04/btc-perpetual-funding-arbitrage
cd btc-perpetual-funding-arbitrage
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run the test suite:
```bash
python -m pytest tests/ -v
```

Run the 2-year backtest on real Bybit data:
```bash
python scripts/run_backtest.py
```

Run the paper trading bot (live market data, simulated fills):
```bash
python scripts/run_paper_trader.py
```

## Requirements

- Python 3.10+
- No paid APIs — Bybit public endpoints only for historical data and paper trading
- For live testnet execution: Bybit API keys in `.env` (see `scripts/run_bot.py`)

## Results Files

After running, `results/` contains:
- `backtest_trades.csv` — full trade log with PnL breakdown per trade
- `equity_curve.csv` — cumulative PnL at each funding interval
- `paper_trades.csv` — live paper trading trade log
- `paper_bot.log` — timestamped bot activity log
