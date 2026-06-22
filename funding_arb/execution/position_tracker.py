"""
Position tracker: maintains live position state and PnL across bot restarts.

--- Why we need a state file ---

The bot runs continuously, waking every 8 hours. If it crashes or is
restarted between funding intervals, it needs to remember:
  - Are we currently in a position?
  - When did we enter?
  - What prices did we enter at?
  - How many periods have we held?
  - How much funding have we collected so far?

We store this in a JSON file (position_state.json). On startup, the
engine checks this file. If a position is recorded, it resumes managing
it as if it never restarted. If no file exists, it starts fresh.

--- PnL tracking ---

We track three PnL components separately, exactly like the backtest:
  funding_pnl  : cumulative funding payments collected
  price_pnl    : unrealised basis change (computed at exit)
  fees_paid    : round-trip maker fees

The trade log is appended to a CSV file after each closed trade. This
is your evidence for the Optiver form.
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from funding_arb.signal.signal_generator import PositionSide

logger = logging.getLogger(__name__)

_DEFAULT_STATE_FILE = Path(__file__).resolve().parents[2] / "results" / "position_state.json"
_DEFAULT_TRADE_LOG  = Path(__file__).resolve().parents[2] / "results" / "live_trades.csv"


@dataclass
class LivePosition:
    """
    Full state of the currently open position.
    All fields are JSON-serialisable (strings and floats, not enums/datetimes).
    """

    side:                str       # PositionSide.value string
    entry_time:          str       # ISO 8601 UTC timestamp
    entry_perp_price:    float
    entry_spot_price:    float
    entry_z_score:       float
    entry_funding_rate:  float
    periods_held:        int
    qty:                 float     # BTC quantity on each leg
    perp_entry_order_id: str
    spot_entry_order_id: str

    # Accumulated PnL components (updated at each funding interval)
    funding_pnl_usdt:    float = 0.0
    daily_pnl_usdt:      float = 0.0
    current_date:        str   = ""   # ISO date string, for daily PnL reset


class PositionTracker:
    """
    Loads, saves, and updates live position state.
    Appends completed trades to a CSV trade log.
    """

    def __init__(
        self,
        state_file: Path = _DEFAULT_STATE_FILE,
        trade_log:  Path = _DEFAULT_TRADE_LOG,
    ) -> None:
        self.state_file = state_file
        self.trade_log  = trade_log
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_trade_log_header()

    # -----------------------------------------------------------------------
    # State: load / save / clear
    # -----------------------------------------------------------------------

    def load(self) -> Optional[LivePosition]:
        """
        Load position state from disk.
        Returns None if no position file exists (flat / no position).
        """
        if not self.state_file.exists():
            return None
        try:
            data = json.loads(self.state_file.read_text())
            pos  = LivePosition(**data)
            logger.info(
                "Loaded open position: %s entered %s held %d periods",
                pos.side, pos.entry_time, pos.periods_held,
            )
            return pos
        except Exception as e:
            logger.error("Failed to load position state: %s", e)
            return None

    def save(self, position: LivePosition) -> None:
        """Persist position state to disk."""
        self.state_file.write_text(json.dumps(asdict(position), indent=2))

    def clear(self) -> None:
        """Delete the position state file (we are now flat)."""
        if self.state_file.exists():
            self.state_file.unlink()
            logger.info("Position state cleared (flat).")

    # -----------------------------------------------------------------------
    # Position lifecycle
    # -----------------------------------------------------------------------

    def open_position(
        self,
        side:               PositionSide,
        entry_perp_price:   float,
        entry_spot_price:   float,
        entry_z_score:      float,
        entry_funding_rate: float,
        qty:                float,
        perp_order_id:      str,
        spot_order_id:      str,
    ) -> LivePosition:
        """
        Create and save a new LivePosition after both legs fill.
        """
        now = datetime.now(timezone.utc)
        position = LivePosition(
            side                 = side.value,
            entry_time           = now.isoformat(),
            entry_perp_price     = entry_perp_price,
            entry_spot_price     = entry_spot_price,
            entry_z_score        = entry_z_score,
            entry_funding_rate   = entry_funding_rate,
            periods_held         = 0,
            qty                  = qty,
            perp_entry_order_id  = perp_order_id,
            spot_entry_order_id  = spot_order_id,
            funding_pnl_usdt     = 0.0,
            daily_pnl_usdt       = 0.0,
            current_date         = now.date().isoformat(),
        )
        self.save(position)
        logger.info(
            "Opened %s position: perp=%.1f spot=%.1f qty=%.3f z=%.2f",
            side.value, entry_perp_price, entry_spot_price, qty, entry_z_score,
        )
        return position

    def update_funding(
        self,
        position:     LivePosition,
        funding_rate: float,
        notional:     float,
    ) -> LivePosition:
        """
        Accumulate the funding payment for one settled period.

        SHORT_PERP_LONG_SPOT: we receive funding when rate > 0
        LONG_PERP_SHORT_SPOT: we receive funding when rate < 0

        In both cases: funding_pnl += sign × funding_rate × notional
        where sign = +1 for SHORT_PERP, -1 for LONG_PERP
        """
        sign    = +1 if position.side == PositionSide.SHORT_PERP_LONG_SPOT.value else -1
        payment = sign * funding_rate * notional

        position.funding_pnl_usdt += payment
        position.periods_held     += 1

        # Reset daily PnL if calendar day has changed
        now      = datetime.now(timezone.utc)
        today    = now.date().isoformat()
        if position.current_date != today:
            position.daily_pnl_usdt = 0.0
            position.current_date   = today

        position.daily_pnl_usdt += payment

        self.save(position)
        logger.info(
            "Period %d: funding payment %+.4f USDT (rate=%+.6f)  "
            "Cumulative funding PnL: %+.4f USDT",
            position.periods_held, payment, funding_rate,
            position.funding_pnl_usdt,
        )
        return position

    def close_position(
        self,
        position:        LivePosition,
        exit_perp_price: float,
        exit_spot_price: float,
        exit_z_score:    float,
        exit_reason:     str,
        fees_usdt:       float,    # round-trip fees (positive number, will be stored negative)
        notional:        float,
    ) -> dict:
        """
        Compute final PnL, append to trade log, and clear state.

        Returns a summary dict of the completed trade.
        """
        # Price PnL: basis change between entry and exit
        price_pnl = self._compute_price_pnl(
            position, exit_perp_price, exit_spot_price, notional
        )
        total_pnl = position.funding_pnl_usdt + price_pnl - fees_usdt

        summary = {
            "entry_time":          position.entry_time,
            "exit_time":           datetime.now(timezone.utc).isoformat(),
            "side":                position.side,
            "entry_perp_price":    position.entry_perp_price,
            "entry_spot_price":    position.entry_spot_price,
            "exit_perp_price":     exit_perp_price,
            "exit_spot_price":     exit_spot_price,
            "entry_z_score":       round(position.entry_z_score, 4),
            "exit_z_score":        round(exit_z_score, 4),
            "periods_held":        position.periods_held,
            "qty":                 position.qty,
            "funding_pnl_usdt":    round(position.funding_pnl_usdt, 4),
            "price_pnl_usdt":      round(price_pnl, 4),
            "fees_usdt":           round(-fees_usdt, 4),
            "total_pnl_usdt":      round(total_pnl, 4),
            "exit_reason":         exit_reason,
        }

        self._append_trade_log(summary)
        self.clear()

        logger.info(
            "Closed position: funding=%+.2f price=%+.2f fees=-%.2f total=%+.2f USDT  [%s]",
            position.funding_pnl_usdt, price_pnl, fees_usdt, total_pnl, exit_reason,
        )
        return summary

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _compute_price_pnl(
        self,
        position:        LivePosition,
        exit_perp_price: float,
        exit_spot_price: float,
        notional:        float,
    ) -> float:
        """Basis change PnL, same formula as BacktestEngine._compute_price_pnl."""
        if position.side == PositionSide.SHORT_PERP_LONG_SPOT.value:
            perp_pnl = notional * (position.entry_perp_price - exit_perp_price) / position.entry_perp_price
            spot_pnl = notional * (exit_spot_price - position.entry_spot_price) / position.entry_spot_price
        else:
            perp_pnl = notional * (exit_perp_price - position.entry_perp_price) / position.entry_perp_price
            spot_pnl = notional * (position.entry_spot_price - exit_spot_price) / position.entry_spot_price
        return perp_pnl + spot_pnl

    def _ensure_trade_log_header(self) -> None:
        if not self.trade_log.exists():
            with open(self.trade_log, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "entry_time", "exit_time", "side",
                    "entry_perp_price", "entry_spot_price",
                    "exit_perp_price", "exit_spot_price",
                    "entry_z_score", "exit_z_score",
                    "periods_held", "qty",
                    "funding_pnl_usdt", "price_pnl_usdt",
                    "fees_usdt", "total_pnl_usdt", "exit_reason",
                ])
                writer.writeheader()

    def _append_trade_log(self, summary: dict) -> None:
        with open(self.trade_log, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
            writer.writerow(summary)
        logger.info("Trade appended to %s", self.trade_log)
