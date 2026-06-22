"""
Paper trading bot: runs against real live Bybit market data,
simulates fills at real prices, records every trade to a CSV log.

No API keys required. No real money at risk.
Safe to run from Singapore -- uses only public Bybit endpoints.

Usage:
    python scripts/run_paper_trader.py

What it does:
    - Wakes up every 8 hours at 00:05, 08:05, 16:05 UTC
    - Fetches the real just-settled BTC funding rate
    - Runs the OU model and signal check
    - If signal fires: records a simulated fill at the real mid price
    - Tracks position state in results/paper_position_state.json
    - Appends every closed trade to results/paper_trades.csv
    - Logs everything to console and results/paper_bot.log

How to run it continuously:
    Option A (simplest): keep your laptop plugged in with sleep disabled
        System Preferences → Battery → Never sleep when on power adapter

    Option B (recommended): free Oracle Cloud VM
        oracle.com/cloud/free → create Ubuntu VM → SSH in → run there

Stopping the bot:
    Press Ctrl+C between funding intervals. Exits cleanly.
    If you stop while in a position, the state is preserved in
    paper_position_state.json and resumed on next start.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from funding_arb.execution.engine import ExecutionConfig, ExecutionEngine
from funding_arb.execution.paper_trader import PaperOrderManager
from funding_arb.signal.signal_generator import SignalConfig

# ---------------------------------------------------------------------------
# Logging: console + file
# ---------------------------------------------------------------------------

LOG_FILE = Path("results/paper_bot.log")
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ],
)

# ---------------------------------------------------------------------------
# Configuration — keep in sync with run_backtest.py
# ---------------------------------------------------------------------------

CONFIG = ExecutionConfig(
    symbol    = "BTCUSDT",
    ou_window = 270,
    signal_config = SignalConfig(
        entry_z_threshold             = 1.5,
        exit_z_threshold              = 0.5,
        max_holding_periods           = 21,
        taker_fee_bps                 = 2.0,    # maker fee assumption
        min_holding_periods_for_fee_check = 3,
        notional_usdt                 = 1000.0,
        max_entry_basis_bps           = 50.0,
        max_basis_change_bps          = 100.0,
        daily_loss_limit_usdt         = 100.0,
    ),
    dry_run    = False,   # paper mode: real trade logs, simulated fills
    state_file = Path("results/paper_position_state.json"),
    trade_log  = Path("results/paper_trades.csv"),
)

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    paper_mgr = PaperOrderManager()
    engine    = ExecutionEngine(config=CONFIG, order_manager=paper_mgr)
    engine.run()
