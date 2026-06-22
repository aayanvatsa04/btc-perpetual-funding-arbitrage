"""
Funding rate arbitrage bot — live execution on Bybit testnet.

=======================================================================
SETUP (do this once before running)
=======================================================================

1. Create a Bybit testnet account:
   https://testnet.bybit.com

2. Generate API keys:
   Account → API Management → Create New Key
   Permissions needed: Read, Trade (on Unified Trading Account)
   IP restriction: leave blank for testnet

3. Add testnet funds:
   Assets → Deposit → BTC or USDT (testnet faucet is in the same menu)
   You need USDT to trade USDT-margined perps and spot.
   Add at least $5,000 USDT to give yourself room to trade.

4. Create the .env file in the project root (funding_arb_poc/):
   BYBIT_TESTNET_API_KEY=your_key_here
   BYBIT_TESTNET_API_SECRET=your_secret_here
   Never commit this file. It's already in .gitignore.

5. Install the dotenv dependency if not already installed:
   pip install python-dotenv

=======================================================================
RUNNING THE BOT
=======================================================================

Dry run (no real orders, validates signal logic):
    python scripts/run_bot.py --dry-run

Live trading on testnet (places real orders):
    python scripts/run_bot.py

The bot logs to the console and to results/bot.log.
Completed trades are appended to results/live_trades.csv.
Position state is saved to results/position_state.json.

=======================================================================
MONITORING
=======================================================================

Watch the log for lines like:
    "ENTER" → signal fired, orders being placed
    "HOLD"  → in a position, collecting funding
    "EXIT"  → position closing, trade recorded

Check results/live_trades.csv after each closed trade for the PnL record.

=======================================================================
STOPPING THE BOT
=======================================================================

Press Ctrl+C. The bot exits cleanly between funding intervals.
If you stop while orders are open, check Bybit testnet manually
and close any open orders before restarting.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running directly: python scripts/run_bot.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Load .env file (API keys) before importing anything that reads os.environ
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    print("python-dotenv not installed. Run: pip install python-dotenv")
    sys.exit(1)

from funding_arb.execution.auth_client import BybitAuthClient
from funding_arb.execution.engine import ExecutionConfig, ExecutionEngine
from funding_arb.signal.signal_generator import SignalConfig

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file),
        ],
    )


# ---------------------------------------------------------------------------
# Configuration — keep in sync with run_backtest.py
# ---------------------------------------------------------------------------

BOT_CONFIG = ExecutionConfig(
    symbol     = "BTCUSDT",
    ou_window  = 270,
    signal_config = SignalConfig(
        entry_z_threshold             = 1.5,
        exit_z_threshold              = 0.5,
        max_holding_periods           = 21,
        taker_fee_bps                 = 2.0,    # maker fee
        min_holding_periods_for_fee_check = 3,
        notional_usdt                 = 1000.0,
        max_entry_basis_bps           = 50.0,
        max_basis_change_bps          = 100.0,
        daily_loss_limit_usdt         = 100.0,
    ),
    state_file = Path("results/position_state.json"),
    trade_log  = Path("results/live_trades.csv"),
)

LOG_FILE = Path("results/bot.log")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Funding rate arbitrage bot")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Log decisions without placing real orders (safe mode)",
    )
    args = parser.parse_args()

    _setup_logging(LOG_FILE)
    logger = logging.getLogger("run_bot")

    BOT_CONFIG.dry_run = not args.dry_run is False or True
    # Explicit flag override
    if args.dry_run:
        BOT_CONFIG.dry_run = True
        logger.info("Running in DRY RUN mode (no real orders)")
    else:
        BOT_CONFIG.dry_run = False
        logger.info("Running in LIVE mode (real orders on testnet)")

    auth_client = None
    if not BOT_CONFIG.dry_run:
        try:
            auth_client = BybitAuthClient()
            logger.info("Authenticated with Bybit testnet successfully.")
        except ValueError as e:
            logger.error(str(e))
            sys.exit(1)

    engine = ExecutionEngine(
        config      = BOT_CONFIG,
        auth_client = auth_client,
    )
    engine.run()


if __name__ == "__main__":
    main()
