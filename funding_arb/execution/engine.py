"""
Live execution engine: the main loop of the trading bot.

Wakes up every 8 hours (5 minutes after each Bybit funding settlement),
fetches the just-settled funding rate, runs the OU model and signal layer,
and executes trades via the order manager.

--- Timing ---

Bybit settles BTC/USDT perpetual funding at 00:00, 08:00, 16:00 UTC.
We wake at 00:05, 08:05, 16:05 -- 5 minutes after settlement -- to
ensure the settled rate is visible in the API before we fetch it.

--- What happens at each funding interval ---

If FLAT (no open position):
    1. Fetch last 270 funding rates from Bybit (via cache where possible)
    2. Fit OU model on the window, compute z-score for current rate
    3. Run signal check -- does z > 1.5 and fee check pass?
    4. If yes: place PostOnly limit orders on both legs, wait for fills
    5. If fills confirmed: save position state and go back to sleep

If IN A POSITION:
    1. Fetch current funding rate
    2. Update position: accumulate funding payment, increment periods held
    3. Fetch current prices for exit check
    4. Run exit signal check
    5. If should exit: place closing orders, record trade, clear state

--- Dry run mode ---

When dry_run=True (the default), the engine logs all decisions but does
NOT place any real orders. Use this to verify the signal logic is working
correctly before committing to live testnet orders.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from funding_arb.data.market_data_service import MarketDataService
from funding_arb.execution.auth_client import BybitAuthClient
from funding_arb.execution.order_manager import OrderManager
from funding_arb.execution.position_tracker import LivePosition, PositionTracker
from funding_arb.models.ou_model import OUModel
from funding_arb.signal.signal_generator import (
    PositionSide,
    SignalConfig,
    SignalGenerator,
)

logger = logging.getLogger(__name__)

# Bybit BTC/USDT perpetual funding settlement hours (UTC)
_FUNDING_HOURS = (0, 8, 16)
_WAKEUP_OFFSET_MINUTES = 5   # wake 5 min after settlement


@dataclass
class ExecutionConfig:
    """All parameters for the live execution engine."""

    symbol: str = "BTCUSDT"

    ou_window: int = 270
    """Rolling window for OU fitting: 270 periods = 90 days."""

    signal_config: SignalConfig = field(default_factory=lambda: SignalConfig(
        entry_z_threshold             = 1.5,
        exit_z_threshold              = 0.5,
        max_holding_periods           = 21,
        taker_fee_bps                 = 2.0,    # maker fee
        min_holding_periods_for_fee_check = 3,
        notional_usdt                 = 1000.0,
        max_entry_basis_bps           = 50.0,
        max_basis_change_bps          = 100.0,
        daily_loss_limit_usdt         = 100.0,
    ))

    dry_run: bool = True
    """
    If True: log all decisions but place no real orders.
    Set to False only when you're confident the bot is working correctly.
    """

    state_file: Path = Path("results/position_state.json")
    trade_log:  Path = Path("results/live_trades.csv")


class ExecutionEngine:
    """
    Main live trading loop.

    Orchestrates the data layer, OU model, signal layer, order manager,
    and position tracker into a single autonomous agent.
    """

    def __init__(
        self,
        config:           ExecutionConfig,
        auth_client:      Optional[BybitAuthClient] = None,
        market_service:   Optional[MarketDataService] = None,
        order_manager=None,
    ) -> None:
        self.config         = config
        self.ou_model       = OUModel()
        self.signal_gen     = SignalGenerator(config.signal_config)
        self.market_service = market_service or MarketDataService()
        self.tracker        = PositionTracker(config.state_file, config.trade_log)

        # Accept a pre-built order manager (e.g. PaperOrderManager),
        # otherwise build a real OrderManager from the auth client.
        if order_manager is not None:
            self.order_mgr = order_manager
        elif not config.dry_run and auth_client is not None:
            self.order_mgr: Optional[OrderManager] = OrderManager(auth_client)
        else:
            self.order_mgr = None

    # -----------------------------------------------------------------------
    # Public: main loop
    # -----------------------------------------------------------------------

    def run(self) -> None:
        """
        Main bot loop. Runs indefinitely until interrupted (Ctrl+C).

        At each iteration:
          1. Sleep until the next funding settlement + offset
          2. Execute one funding interval cycle
        """
        mode = "DRY RUN" if self.config.dry_run else "LIVE"
        logger.info("=" * 60)
        logger.info("  Funding Rate Arb Bot starting [%s MODE]", mode)
        logger.info("  Symbol: %s  |  Notional: $%.0f per leg",
                    self.config.symbol, self.config.signal_config.notional_usdt)
        logger.info("=" * 60)

        while True:
            try:
                next_wakeup = self._next_wakeup_time()
                sleep_secs  = (next_wakeup - datetime.now(timezone.utc)).total_seconds()
                logger.info(
                    "Next funding interval at %s UTC  (sleeping %.1f minutes)",
                    next_wakeup.strftime("%Y-%m-%d %H:%M"), sleep_secs / 60,
                )
                time.sleep(max(sleep_secs, 0))
                self._on_funding_interval()

            except KeyboardInterrupt:
                logger.info("Bot stopped by user.")
                break
            except Exception as e:
                logger.error("Unexpected error in main loop: %s", e, exc_info=True)
                logger.info("Sleeping 60 seconds before retry ...")
                time.sleep(60)

    # -----------------------------------------------------------------------
    # One funding interval cycle
    # -----------------------------------------------------------------------

    def _on_funding_interval(self) -> None:
        """
        Execute one full funding interval cycle.
        Called immediately after each funding settlement + offset.
        """
        now = datetime.now(timezone.utc)
        logger.info("-" * 50)
        logger.info("Funding interval: %s UTC", now.strftime("%Y-%m-%d %H:%M"))

        # Fetch recent funding rate history (uses local cache where possible)
        history_start = now - timedelta(days=self.config.ou_window // 3 + 5)
        funding_df = self.market_service.get_funding_rates(
            self.config.symbol, history_start, now
        )

        if len(funding_df) < self.config.ou_window:
            logger.warning(
                "Only %d funding records available, need %d for OU window. Skipping.",
                len(funding_df), self.config.ou_window,
            )
            return

        # Fit OU model on rolling window, compute z-score for latest rate
        rates_series = funding_df.set_index("funding_time")["funding_rate"]
        window_data  = rates_series.iloc[-self.config.ou_window:]
        current_rate = float(rates_series.iloc[-1])

        try:
            params  = self.ou_model.fit(window_data.values)
            z_score = self.ou_model.z_score(current_rate, params)
        except ValueError as e:
            logger.warning("OU model fitting failed: %s. Skipping interval.", e)
            return

        logger.info(
            "Funding rate: %+.6f  |  z-score: %+.2f  |  "
            "OU: θ=%.3f μ=%.6f σ_eq=%.6f  half-life=%.1f periods",
            current_rate, z_score,
            params.theta, params.mu, params.sigma_eq, params.half_life,
        )

        # Load current position state
        position = self.tracker.load()

        if position is not None:
            self._manage_existing_position(position, current_rate, z_score, now)
        else:
            self._check_for_entry(current_rate, z_score, now)

    # -----------------------------------------------------------------------
    # Managing an existing position
    # -----------------------------------------------------------------------

    def _manage_existing_position(
        self,
        position:     LivePosition,
        funding_rate: float,
        z_score:      float,
        now:          datetime,
    ) -> None:
        """Accumulate funding and check whether to exit."""
        notional = self.config.signal_config.notional_usdt

        # Accumulate funding payment for this period
        position = self.tracker.update_funding(position, funding_rate, notional)

        # Fetch current prices for the exit check and basis monitoring
        perp_price, spot_price = self._get_current_prices()
        if perp_price is None:
            logger.warning("Could not fetch current prices. Holding position.")
            return

        side = PositionSide(position.side)

        exit_sig = self.signal_gen.check_exit(
            z_score          = z_score,
            periods_held     = position.periods_held,
            perp_price       = perp_price,
            spot_price       = spot_price,
            entry_perp_price = position.entry_perp_price,
            entry_spot_price = position.entry_spot_price,
            side             = side,
            daily_pnl_usdt   = position.daily_pnl_usdt,
        )

        logger.info(
            "Position check: z=%+.2f  periods=%d  basis=%.1f bps  daily_pnl=%+.2f  → %s",
            z_score, position.periods_held,
            self.signal_gen.basis_bps(perp_price, spot_price),
            position.daily_pnl_usdt,
            "EXIT" if exit_sig.should_exit else "HOLD",
        )

        if exit_sig.should_exit:
            self._execute_exit(position, perp_price, spot_price, z_score, exit_sig.reason)

    def _execute_exit(
        self,
        position:    LivePosition,
        perp_price:  float,
        spot_price:  float,
        z_score:     float,
        reason:      str,
    ) -> None:
        """Place closing orders and record the completed trade."""
        notional = self.config.signal_config.notional_usdt
        fees     = self.signal_gen.round_trip_fees_usdt(notional)

        if self.config.dry_run:
            # Dry run: log decision and clear state so bot does not get stuck
            logger.info("[DRY RUN] Would exit position. Reason: %s", reason)
            logger.info(
                "[DRY RUN] Estimated PnL: funding=%+.2f  fees=-%.2f  "
                "approx_total=%+.2f USDT",
                position.funding_pnl_usdt, fees,
                position.funding_pnl_usdt - fees,
            )
            self.tracker.clear()
            return

        # Live or paper: use order manager to place real or simulated closing orders
        side       = PositionSide(position.side)
        perp_close = "Buy"  if side == PositionSide.SHORT_PERP_LONG_SPOT else "Sell"
        spot_close = "Sell" if side == PositionSide.SHORT_PERP_LONG_SPOT else "Buy"

        result = self.order_mgr.exit_position(
            symbol    = self.config.symbol,
            qty       = position.qty,
            perp_side = perp_close,
            spot_side = spot_close,
        )
        if result is None:
            logger.error("Exit orders failed. State preserved. Manual check needed.")
            return

        perp_fill, spot_fill = result

        summary = self.tracker.close_position(
            position        = position,
            exit_perp_price = perp_fill.avg_price,
            exit_spot_price = spot_fill.avg_price,
            exit_z_score    = z_score,
            exit_reason     = reason,
            fees_usdt       = fees,
            notional        = notional,
        )

        logger.info(
            "Trade closed: total PnL = %+.2f USDT  [%s]",
            summary["total_pnl_usdt"], reason,
        )

    # -----------------------------------------------------------------------
    # Checking for a new entry
    # -----------------------------------------------------------------------

    def _check_for_entry(
        self,
        funding_rate: float,
        z_score:      float,
        now:          datetime,
    ) -> None:
        """Evaluate entry signal and execute if conditions are met."""
        perp_price, spot_price = self._get_current_prices()
        if perp_price is None:
            logger.warning("Could not fetch prices for entry check. Skipping.")
            return

        entry_sig = self.signal_gen.check_entry(
            z_score      = z_score,
            funding_rate = funding_rate,
            perp_price   = perp_price,
            spot_price   = spot_price,
        )

        logger.info(
            "Entry check: z=%+.2f  rate=%+.6f  basis=%.1f bps  → %s",
            z_score, funding_rate,
            self.signal_gen.basis_bps(perp_price, spot_price),
            "ENTER" if entry_sig.should_enter else f"NO ENTRY ({entry_sig.reason})",
        )

        if not entry_sig.should_enter:
            return

        self._execute_entry(entry_sig.side, funding_rate, z_score, perp_price, spot_price)

    def _execute_entry(
        self,
        side:         PositionSide,
        funding_rate: float,
        z_score:      float,
        perp_price:   float,
        spot_price:   float,
    ) -> None:
        """Place entry orders and save position state."""
        notional   = self.config.signal_config.notional_usdt
        perp_side  = "Sell" if side == PositionSide.SHORT_PERP_LONG_SPOT else "Buy"
        spot_side  = "Buy"  if side == PositionSide.SHORT_PERP_LONG_SPOT else "Sell"

        if self.config.dry_run:
            qty = self.order_mgr.compute_qty(notional, perp_price) if self.order_mgr else round(notional / perp_price, 3)
            logger.info(
                "[DRY RUN] Would enter %s: perp %s %.3f @ %.1f  spot %s %.3f @ %.1f",
                side.value, perp_side, qty, perp_price, spot_side, qty, spot_price,
            )
            # In dry run, save a synthetic position so exit logic can be tested
            self.tracker.open_position(
                side               = side,
                entry_perp_price   = perp_price,
                entry_spot_price   = spot_price,
                entry_z_score      = z_score,
                entry_funding_rate = funding_rate,
                qty                = qty,
                perp_order_id      = "DRY_RUN_PERP",
                spot_order_id      = "DRY_RUN_SPOT",
            )
            return

        result = self.order_mgr.enter_position(
            symbol        = self.config.symbol,
            notional_usdt = notional,
            perp_side     = perp_side,
            spot_side     = spot_side,
        )

        if result is None:
            logger.error("Entry orders failed. Staying flat.")
            return

        perp_fill, spot_fill = result
        self.tracker.open_position(
            side               = side,
            entry_perp_price   = perp_fill.avg_price,
            entry_spot_price   = spot_fill.avg_price,
            entry_z_score      = z_score,
            entry_funding_rate = funding_rate,
            qty                = perp_fill.qty,
            perp_order_id      = perp_fill.order_id,
            spot_order_id      = spot_fill.order_id,
        )

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _get_current_prices(self) -> tuple[Optional[float], Optional[float]]:
        """
        Fetch current perp and spot prices.
        Uses the order manager's ticker if available (live mode),
        otherwise falls back to the most recent cached kline close price.
        """
        try:
            if self.order_mgr is not None:
                perp_price = self.order_mgr.get_mid_price(self.config.symbol, "linear")
                spot_price = self.order_mgr.get_mid_price(self.config.symbol, "spot")
            else:
                # Dry run: use cached kline data
                now   = datetime.now(timezone.utc)
                start = now - timedelta(hours=2)
                perp_df = self.market_service.get_klines(self.config.symbol, "linear", start, now)
                spot_df = self.market_service.get_klines(self.config.symbol, "spot",   start, now)
                if perp_df.empty or spot_df.empty:
                    return None, None
                perp_price = float(perp_df.iloc[-1]["close"])
                spot_price = float(spot_df.iloc[-1]["close"])

            return perp_price, spot_price

        except Exception as e:
            logger.error("Failed to fetch prices: %s", e)
            return None, None

    def _next_wakeup_time(self) -> datetime:
        """
        Compute the next time the bot should wake up.
        That's the next funding settlement hour + _WAKEUP_OFFSET_MINUTES.
        """
        now  = datetime.now(timezone.utc)
        today = now.replace(second=0, microsecond=0)

        candidates = []
        for h in _FUNDING_HOURS:
            candidate = today.replace(hour=h, minute=_WAKEUP_OFFSET_MINUTES)
            candidates.append(candidate)
            candidates.append(candidate + timedelta(days=1))

        future = [c for c in candidates if c > now]
        return min(future)
