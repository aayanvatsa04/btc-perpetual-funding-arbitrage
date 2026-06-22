"""
Backtest engine: replays historical market data through the OU model
and signal layer to produce a realistic PnL record.

--- How a backtest works ---

A backtest is like a time machine. We take historical data (funding rates
and prices from the past) and pretend we are living through it again,
making trading decisions at each point using only information available
up to that moment -- never peeking at future data.

At each 8-hour funding interval we ask:
  - If we're flat: does the signal layer say to enter?
  - If we're in a position: has a condition triggered to exit?
  - What funding payment did we collect (or pay) this period?

By the end we have a complete trade log and an equity curve -- a record
of our running PnL over time. This lets us compute statistics like Sharpe
ratio and max drawdown, which tell us whether the strategy is actually
good or just got lucky.

--- Why we backtest before going live ---

The backtest is not perfect (it assumes we always get filled at the
mid price, ignores market impact, etc.). But it catches obviously broken
strategies before they cost real money. If the backtest shows 50 losing
trades in a row, we fix the model first.

--- Design note: the engine is stateless and injectable ---

BacktestEngine accepts its OUModel and SignalGenerator as constructor
arguments (dependency injection). In tests, we pass in mock versions
with controlled outputs. In production, we pass in real ones.
This is the same pattern used throughout the data layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from funding_arb.models.ou_model import OUModel
from funding_arb.signal.signal_generator import (
    PositionSide,
    SignalConfig,
    SignalGenerator,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    """Parameters that control the backtest run."""

    symbol: str = "BTCUSDT"

    ou_window: int = 90
    """
    Number of past funding periods fed into OUModel.fit() at each step.
    90 periods = 30 days of 8-hourly data.
    The first `ou_window` rows of the backtest will be skipped (burn-in).
    """

    signal_config: SignalConfig = field(default_factory=SignalConfig)
    """Entry/exit thresholds, fees, and risk parameters."""


# ---------------------------------------------------------------------------
# Trade record
# ---------------------------------------------------------------------------

@dataclass
class TradeRecord:
    """
    Full record of one round-trip trade (entry + exit).

    Built incrementally: entry fields are set when we open,
    exit fields are filled in when we close.
    """

    # -- Entry ---------------------------------------------------------------
    entry_time: pd.Timestamp
    side: PositionSide
    entry_perp_price: float
    entry_spot_price: float
    entry_z_score: float
    entry_funding_rate: float

    # -- Exit (filled on close) ----------------------------------------------
    exit_time: Optional[pd.Timestamp] = None
    exit_perp_price: Optional[float] = None
    exit_spot_price: Optional[float] = None
    exit_z_score: Optional[float] = None
    exit_reason: str = ""

    # -- PnL components ------------------------------------------------------
    periods_held: int = 0

    funding_pnl_usdt: float = 0.0
    """
    Sum of funding payments collected (or paid) while holding.
    For SHORT_PERP_LONG_SPOT this is positive when funding rate > 0.
    For LONG_PERP_SHORT_SPOT this is positive when funding rate < 0.
    """

    price_pnl_usdt: float = 0.0
    """
    PnL from the basis change between entry and exit.
    Ideally near zero (delta-neutral), but basis can drift.
    """

    fees_usdt: float = 0.0
    """Round-trip taker fees -- always negative."""

    total_pnl_usdt: float = 0.0
    """funding_pnl + price_pnl + fees_usdt (fees already negative)."""


# ---------------------------------------------------------------------------
# Results container
# ---------------------------------------------------------------------------

@dataclass
class BacktestResults:
    """Everything the backtest produces."""

    trades: List[TradeRecord]
    equity_curve: pd.Series
    """Cumulative PnL in USDT at each funding interval."""

    z_scores: pd.DataFrame
    """Rolling z-scores for the full period (useful for debugging signals)."""

    # -- Summary statistics --------------------------------------------------
    total_pnl_usdt: float
    n_trades: int
    win_rate: float
    avg_holding_periods: float
    sharpe_ratio: float
    max_drawdown_usdt: float
    avg_funding_per_trade_usdt: float

    def summary(self) -> str:
        """Print-friendly summary of backtest results."""
        lines = [
            "=" * 52,
            "  BACKTEST RESULTS",
            "=" * 52,
            f"  Trades              : {self.n_trades}",
            f"  Win rate            : {self.win_rate:.1%}",
            f"  Total PnL           : {self.total_pnl_usdt:+.2f} USDT",
            f"  Sharpe ratio        : {self.sharpe_ratio:.2f}",
            f"  Max drawdown        : {self.max_drawdown_usdt:.2f} USDT",
            f"  Avg holding (periods): {self.avg_holding_periods:.1f}",
            f"  Avg funding / trade : {self.avg_funding_per_trade_usdt:+.2f} USDT",
            "=" * 52,
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

# Direction sign for funding collection:
#   SHORT_PERP_LONG_SPOT collects when funding_rate > 0  → sign = +1
#   LONG_PERP_SHORT_SPOT collects when funding_rate < 0  → sign = -1
_FUNDING_SIGN = {
    PositionSide.SHORT_PERP_LONG_SPOT: +1,
    PositionSide.LONG_PERP_SHORT_SPOT: -1,
}


class BacktestEngine:
    """
    Replays historical funding rate and price data through the OU model
    and signal layer, simulating trades and accumulating PnL.
    """

    def __init__(
        self,
        config: Optional[BacktestConfig] = None,
        ou_model: Optional[OUModel] = None,
        signal_gen: Optional[SignalGenerator] = None,
    ) -> None:
        self.config     = config     or BacktestConfig()
        self.ou_model   = ou_model   or OUModel()
        self.signal_gen = signal_gen or SignalGenerator(self.config.signal_config)

    # -----------------------------------------------------------------------
    # Public entry point
    # -----------------------------------------------------------------------

    def run(
        self,
        funding_rates: pd.DataFrame,
        perp_klines: pd.DataFrame,
        spot_klines: pd.DataFrame,
    ) -> BacktestResults:
        """
        Run the backtest over the provided historical data.

        Parameters
        ----------
        funding_rates : DataFrame with columns [symbol, funding_time, funding_rate]
                        Rows sorted ascending by funding_time.
        perp_klines   : DataFrame with columns [symbol, open_time, close, ...]
                        Hourly perpetual candles.
        spot_klines   : DataFrame with columns [symbol, open_time, close, ...]
                        Hourly spot candles.

        Returns
        -------
        BacktestResults with full trade log and summary statistics.
        """
        # Step 1: Merge prices onto funding timestamps
        data = self._align_data(funding_rates, perp_klines, spot_klines)
        if data.empty:
            raise ValueError("No data after aligning funding rates with prices.")

        # Step 2: Compute rolling z-scores for the full period.
        # We always fit on the past and score the present (walk-forward).
        rates_series = data["funding_rate"]
        z_df = self.ou_model.rolling_z_scores(rates_series, window=self.config.ou_window)
        data = data.join(z_df)

        # Step 3: Main simulation loop
        trades, equity_changes = self._simulate(data)

        # Step 4: Compute summary statistics
        equity_curve = equity_changes.cumsum()
        results = self._compute_results(trades, equity_curve, z_df)
        return results

    # -----------------------------------------------------------------------
    # Step 1: align prices to funding timestamps
    # -----------------------------------------------------------------------

    def _align_data(
        self,
        funding_rates: pd.DataFrame,
        perp_klines: pd.DataFrame,
        spot_klines: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Join the nearest perp and spot close prices onto each funding timestamp.

        Bybit funding settles at 00:00, 08:00, 16:00 UTC. Our hourly klines
        have candles at each of those times too, so in normal conditions this
        is an exact join. merge_asof handles any gaps gracefully by using the
        most recent available candle (forward-fill semantics).
        """
        funding = funding_rates.sort_values("funding_time").copy()

        perp = perp_klines[["open_time", "close"]].rename(
            columns={"open_time": "funding_time", "close": "perp_price"}
        ).sort_values("funding_time")

        spot = spot_klines[["open_time", "close"]].rename(
            columns={"open_time": "funding_time", "close": "spot_price"}
        ).sort_values("funding_time")

        merged = pd.merge_asof(
            funding, perp, on="funding_time", direction="nearest"
        )
        merged = pd.merge_asof(
            merged, spot, on="funding_time", direction="nearest"
        )

        merged = merged.dropna(subset=["perp_price", "spot_price"])
        merged = merged.set_index("funding_time")
        return merged

    # -----------------------------------------------------------------------
    # Step 2 (internal): compute price PnL for one closed trade
    # -----------------------------------------------------------------------

    def _compute_price_pnl(
        self,
        trade: TradeRecord,
        exit_perp_price: float,
        exit_spot_price: float,
    ) -> float:
        """
        PnL from the price legs of the position (basis change).

        For each leg we invested `notional` USDT, so returns are
        computed as a fraction of notional.

        SHORT_PERP_LONG_SPOT:
            perp leg: profit if perp FALLS  → (entry - exit) / entry × N
            spot leg: profit if spot RISES  → (exit - entry) / entry × N

        LONG_PERP_SHORT_SPOT:
            perp leg: profit if perp RISES  → (exit - entry) / entry × N
            spot leg: profit if spot FALLS  → (entry - exit) / entry × N
        """
        N = self.config.signal_config.notional_usdt

        if trade.side == PositionSide.SHORT_PERP_LONG_SPOT:
            perp_pnl = N * (trade.entry_perp_price - exit_perp_price) / trade.entry_perp_price
            spot_pnl = N * (exit_spot_price - trade.entry_spot_price) / trade.entry_spot_price
        else:
            perp_pnl = N * (exit_perp_price - trade.entry_perp_price) / trade.entry_perp_price
            spot_pnl = N * (trade.entry_spot_price - exit_spot_price) / trade.entry_spot_price

        return perp_pnl + spot_pnl

    # -----------------------------------------------------------------------
    # Step 3: main simulation loop
    # -----------------------------------------------------------------------

    def _simulate(
        self, data: pd.DataFrame
    ) -> tuple[List[TradeRecord], pd.Series]:
        """
        Walk forward through the aligned data, simulating entries, funding
        collection, and exits one funding interval at a time.

        Returns
        -------
        trades        : list of completed TradeRecords
        equity_changes: Series of per-period PnL changes (not cumulative)
        """
        equity_changes = pd.Series(0.0, index=data.index)
        trades: List[TradeRecord] = []
        current_trade: Optional[TradeRecord] = None

        daily_pnl    = 0.0
        current_date = None

        for timestamp, row in data.iterrows():
            # -- Reset daily PnL at the start of each UTC calendar day -------
            row_date = timestamp.date()
            if current_date != row_date:
                daily_pnl    = 0.0
                current_date = row_date

            z            = row.get("z_score", float("nan"))
            funding_rate = float(row["funding_rate"])
            perp_price   = float(row["perp_price"])
            spot_price   = float(row["spot_price"])

            # Skip burn-in periods where z-score hasn't been computed yet
            if math.isnan(z):
                continue

            # ================================================================
            # Branch A: currently in a position
            # ================================================================
            if current_trade is not None:
                # Collect (or pay) funding for this period
                sign            = _FUNDING_SIGN[current_trade.side]
                funding_payment = sign * funding_rate * self.config.signal_config.notional_usdt
                current_trade.funding_pnl_usdt += funding_payment
                current_trade.periods_held     += 1
                daily_pnl                      += funding_payment
                equity_changes[timestamp]       = funding_payment

                # Check whether to exit
                exit_sig = self.signal_gen.check_exit(
                    z_score          = z,
                    periods_held     = current_trade.periods_held,
                    perp_price       = perp_price,
                    spot_price       = spot_price,
                    entry_perp_price = current_trade.entry_perp_price,
                    entry_spot_price = current_trade.entry_spot_price,
                    side             = current_trade.side,
                    daily_pnl_usdt   = daily_pnl,
                )

                if exit_sig.should_exit:
                    price_pnl = self._compute_price_pnl(
                        current_trade, perp_price, spot_price
                    )
                    fees = self.signal_gen.round_trip_fees_usdt()

                    current_trade.exit_time       = timestamp
                    current_trade.exit_perp_price = perp_price
                    current_trade.exit_spot_price = spot_price
                    current_trade.exit_z_score    = z
                    current_trade.exit_reason     = exit_sig.reason
                    current_trade.price_pnl_usdt  = price_pnl
                    current_trade.fees_usdt       = -fees
                    current_trade.total_pnl_usdt  = (
                        current_trade.funding_pnl_usdt + price_pnl - fees
                    )

                    # Price PnL and fees are realised at exit
                    equity_changes[timestamp] += price_pnl - fees
                    daily_pnl                 += price_pnl - fees

                    trades.append(current_trade)
                    current_trade = None

            # ================================================================
            # Branch B: flat -- check for entry
            # ================================================================
            else:
                entry_sig = self.signal_gen.check_entry(
                    z_score      = z,
                    funding_rate = funding_rate,
                    perp_price   = perp_price,
                    spot_price   = spot_price,
                )

                if entry_sig.should_enter:
                    current_trade = TradeRecord(
                        entry_time         = timestamp,
                        side               = entry_sig.side,
                        entry_perp_price   = perp_price,
                        entry_spot_price   = spot_price,
                        entry_z_score      = z,
                        entry_funding_rate = funding_rate,
                    )

        # -- Close any open position at end of backtest at last prices -------
        if current_trade is not None:
            last = data.iloc[-1]
            price_pnl = self._compute_price_pnl(
                current_trade, float(last["perp_price"]), float(last["spot_price"])
            )
            fees = self.signal_gen.round_trip_fees_usdt()

            current_trade.exit_time       = data.index[-1]
            current_trade.exit_perp_price = float(last["perp_price"])
            current_trade.exit_spot_price = float(last["spot_price"])
            current_trade.exit_z_score    = float(last.get("z_score", float("nan")))
            current_trade.exit_reason     = "End of backtest"
            current_trade.price_pnl_usdt  = price_pnl
            current_trade.fees_usdt       = -fees
            current_trade.total_pnl_usdt  = (
                current_trade.funding_pnl_usdt + price_pnl - fees
            )
            equity_changes[data.index[-1]] += price_pnl - fees
            trades.append(current_trade)

        return trades, equity_changes

    # -----------------------------------------------------------------------
    # Step 4: summary statistics
    # -----------------------------------------------------------------------

    def _compute_results(
        self,
        trades: List[TradeRecord],
        equity_curve: pd.Series,
        z_scores: pd.DataFrame,
    ) -> BacktestResults:
        n = len(trades)

        total_pnl = float(equity_curve.iloc[-1]) if not equity_curve.empty else 0.0

        win_rate = (
            sum(1 for t in trades if t.total_pnl_usdt > 0) / n if n > 0 else 0.0
        )

        avg_holding = (
            sum(t.periods_held for t in trades) / n if n > 0 else 0.0
        )

        avg_funding = (
            sum(t.funding_pnl_usdt for t in trades) / n if n > 0 else 0.0
        )

        sharpe = self._sharpe(equity_curve)
        max_dd = self._max_drawdown(equity_curve)

        return BacktestResults(
            trades                     = trades,
            equity_curve               = equity_curve,
            z_scores                   = z_scores,
            total_pnl_usdt             = total_pnl,
            n_trades                   = n,
            win_rate                   = win_rate,
            avg_holding_periods        = avg_holding,
            sharpe_ratio               = sharpe,
            max_drawdown_usdt          = max_dd,
            avg_funding_per_trade_usdt = avg_funding,
        )

    def _sharpe(self, equity_curve: pd.Series) -> float:
        """
        Annualised Sharpe ratio computed on per-period dollar PnL changes.

        Annualisation factor: 3 funding periods per day × 365 days = 1095.
        We use dollar PnL (not returns) because the notional is fixed --
        this is equivalent to a constant-notional return series.

        Sharpe = mean(period_pnl) / std(period_pnl) × sqrt(1095)
        """
        changes = equity_curve.diff().dropna()
        if changes.std() == 0 or len(changes) < 2:
            return 0.0
        periods_per_year = 3 * 365
        return float(changes.mean() / changes.std() * math.sqrt(periods_per_year))

    def _max_drawdown(self, equity_curve: pd.Series) -> float:
        """
        Maximum peak-to-trough decline in USDT.

        We compute the running maximum of the equity curve, then find the
        largest gap below that peak. Returns a negative number (a loss).

        Example: equity peaks at +50 USDT then falls to -20 USDT.
                 Max drawdown = -20 - 50 = -70 USDT.
        """
        if equity_curve.empty:
            return 0.0
        running_max = equity_curve.cummax()
        drawdowns   = equity_curve - running_max   # always <= 0
        return float(drawdowns.min())
