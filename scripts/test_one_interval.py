"""
Runs exactly one funding interval cycle immediately, then exits.
Use this to verify the bot logic works before running the full loop.

Usage:
    python scripts/test_one_interval.py
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

from funding_arb.execution.engine import ExecutionConfig, ExecutionEngine
from funding_arb.signal.signal_generator import SignalConfig

config = ExecutionConfig(
    symbol        = "BTCUSDT",
    ou_window     = 270,
    signal_config = SignalConfig(
        entry_z_threshold             = 1.5,
        exit_z_threshold              = 0.5,
        max_holding_periods           = 21,
        taker_fee_bps                 = 2.0,
        min_holding_periods_for_fee_check = 3,
        notional_usdt                 = 1000.0,
        max_entry_basis_bps           = 50.0,
        max_basis_change_bps          = 100.0,
        daily_loss_limit_usdt         = 100.0,
    ),
    dry_run    = True,
    state_file = Path("results/position_state.json"),
    trade_log  = Path("results/live_trades.csv"),
)

engine = ExecutionEngine(config=config)

print("\n" + "=" * 55)
print("  Running one funding interval cycle (dry run)")
print("=" * 55 + "\n")

engine._on_funding_interval()

print("\n" + "=" * 55)
print("  Done. Bot is working correctly if you see z-score")
print("  and entry/exit decision logged above.")
print("=" * 55 + "\n")