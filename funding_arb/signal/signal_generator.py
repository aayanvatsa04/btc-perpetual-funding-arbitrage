"""
Signal and risk layer for the funding rate arbitrage strategy.

This module answers two questions at every funding interval:
  1. Should we ENTER a trade right now?
  2. Should we EXIT our current trade?

It is deliberately stateless -- it takes the current market state as
input and returns a signal. The backtest engine and execution loop are
responsible for tracking position state (what we hold, how long we've
held it). This makes the logic fully unit-testable in isolation.

--- The trade in plain English ---

When the funding rate is unusually HIGH (z > +threshold):
    - Short the perpetual  → longs will PAY us every 8 hours
    - Long the same dollar amount of spot BTC  → hedge out price risk
    - We collect funding, don't care which way BTC moves

When the funding rate is unusually LOW / negative (z < -threshold):
    - Long the perpetual  → shorts will PAY us every 8 hours
    - Short the same dollar amount of spot BTC  → hedge out price risk

We exit when the rate reverts toward its equilibrium (z shrinks back
toward zero), or when a risk gate fires (time limit, basis blow-out,
daily loss).

--- What is basis? ---

Basis = (perp price - spot price) / spot price, expressed in bps.

Normally the perp trades very close to spot (basis near zero) because
arbitrageurs keep them aligned. But in stressed markets the gap can
widen. If we're short perp / long spot and the perp shoots up relative
to spot, we lose money on the basis even if funding is still positive.
The basis stop-loss catches this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SignalConfig:
    """
    All tunable parameters for entry/exit decisions and risk management.
    Defaults are conservative, suitable for the initial PoC.
    """

    # --- Entry / exit thresholds -------------------------------------------

    entry_z_threshold: float = 2.0
    """
    Enter when |z_score| exceeds this.
    z = 2.0 means the funding rate is 2 equilibrium-std-devs from its mean.
    Historically rare; more likely than not to revert soon.
    """

    exit_z_threshold: float = 0.75
    """
    Exit when |z_score| falls below this (rate has reverted toward normal).
    Set lower than entry_z_threshold to create a hysteresis band and avoid
    repeatedly entering/exiting on small fluctuations around the threshold.
    """

    # --- Holding period cap ------------------------------------------------

    max_holding_periods: int = 21
    """
    Maximum number of 8-hour funding periods to hold a position (default 7 days).
    Hard time-stop: even if z hasn't fully reverted, exit after this many periods.
    Prevents being stuck in a position if mean reversion takes unusually long.
    """

    # --- Fee parameters ----------------------------------------------------

    taker_fee_bps: float = 5.5
    """
    Bybit linear perpetual taker fee: 0.055% = 5.5 bps per leg.
    Applied to both legs (perp + spot) on both entry and exit.
    Round-trip total: 4 × taker_fee_bps across all 4 leg fills.
    """

    min_holding_periods_for_fee_check: int = 3
    """
    When checking whether a trade is worth entering, we ask:
    "If we hold for at least this many periods, does expected funding
    income cover round-trip fees?"
    3 periods = 24 hours is conservative -- in practice we often hold longer.
    """

    # --- Position sizing ---------------------------------------------------

    notional_usdt: float = 1000.0
    """
    Dollar size of each leg. We deploy this much on both the perp and
    the spot simultaneously, so total capital deployed is 2× this.
    Kept small for the PoC -- enough to generate 10+ real fills on testnet.
    """

    # --- Basis risk --------------------------------------------------------

    max_entry_basis_bps: float = 50.0
    """
    Don't enter if the current perp/spot basis already exceeds this.
    A large pre-existing basis means we're already exposed to convergence
    risk before we've collected any funding.
    """

    max_basis_change_bps: float = 100.0
    """
    Exit if the basis moves adversely by more than this many bps from
    where it was when we entered. 100 bps = 1% adverse basis move.
    This is the main intra-trade risk gate.
    """

    # --- Kill switch -------------------------------------------------------

    daily_loss_limit_usdt: float = 100.0
    """
    Exit immediately if cumulative daily PnL falls below this (negative).
    Hard stop on the session. Resets each calendar day.
    """


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class PositionSide(Enum):
    """Which legs we hold, determined by the direction of the z-score."""

    SHORT_PERP_LONG_SPOT = "short_perp_long_spot"
    """
    z > 0: funding rate is HIGH → longs pay shorts.
    We short the perp (receive funding) and long spot (delta hedge).
    """

    LONG_PERP_SHORT_SPOT = "long_perp_short_spot"
    """
    z < 0: funding rate is LOW / negative → shorts pay longs.
    We long the perp (receive funding) and short spot (delta hedge).
    """


@dataclass
class EntrySignal:
    """
    Output of SignalGenerator.check_entry().
    Describes whether to enter, which side, and why.
    """

    should_enter: bool
    side: Optional[PositionSide]

    z_score: float
    funding_rate: float

    expected_funding_usdt: float
    """Expected funding income per period in USDT = funding_rate × notional."""

    round_trip_fees_usdt: float
    """Total fees for 4 leg fills (enter both + exit both) in USDT."""

    reason: str
    """Human-readable explanation -- useful for trade logs and debugging."""


@dataclass
class ExitSignal:
    """
    Output of SignalGenerator.check_exit().
    Describes whether to exit and why.
    """

    should_exit: bool
    reason: str


# ---------------------------------------------------------------------------
# Signal generator
# ---------------------------------------------------------------------------

class SignalGenerator:
    """
    Translates OU model z-scores and current market state into
    entry and exit decisions.

    Stateless: call check_entry() or check_exit() at each funding interval.
    """

    def __init__(self, config: Optional[SignalConfig] = None) -> None:
        self.config = config or SignalConfig()

    # -----------------------------------------------------------------------
    # Helper: basis
    # -----------------------------------------------------------------------

    def basis_bps(self, perp_price: float, spot_price: float) -> float:
        """
        Compute the perp/spot basis in basis points.

        basis_bps = (perp_price - spot_price) / spot_price × 10_000

        Positive: perp trading above spot (typical in bull markets).
        Negative: perp trading below spot (backwardation, rare).
        """
        if spot_price == 0.0:
            return 0.0
        return (perp_price - spot_price) / spot_price * 10_000.0

    # -----------------------------------------------------------------------
    # Helper: fees
    # -----------------------------------------------------------------------

    def round_trip_fees_usdt(self, notional: Optional[float] = None) -> float:
        """
        Total taker fees for entering AND exiting one delta-neutral position.

        4 fills in total:
            enter perp  (1 fill) + enter spot  (1 fill)
            exit  perp  (1 fill) + exit  spot  (1 fill)

        fee_per_fill = taker_fee_bps / 10_000 × notional
        round_trip   = 4 × fee_per_fill
        """
        n = notional if notional is not None else self.config.notional_usdt
        fee_per_fill = self.config.taker_fee_bps / 10_000.0 * n
        return 4.0 * fee_per_fill

    # -----------------------------------------------------------------------
    # Entry decision
    # -----------------------------------------------------------------------

    def check_entry(
        self,
        z_score: float,
        funding_rate: float,
        perp_price: float,
        spot_price: float,
    ) -> EntrySignal:
        """
        Decide whether to open a new position at the current funding interval.

        Entry requires ALL of the following to be true:
            1. |z_score| > entry_z_threshold  (rate is unusually extreme)
            2. Expected funding × min_periods > round_trip_fees  (fee check)
            3. Current |basis_bps| < max_entry_basis_bps  (basis not already stretched)

        Parameters
        ----------
        z_score      : from OUModel.z_score() -- how extreme is the current rate
        funding_rate : raw funding rate (e.g. 0.0007 = 0.07% per period)
        perp_price   : current perpetual mid price in USDT
        spot_price   : current spot mid price in USDT
        """
        cfg = self.config
        notional = cfg.notional_usdt

        expected_per_period = abs(funding_rate) * notional
        rt_fees             = self.round_trip_fees_usdt(notional)
        current_basis       = self.basis_bps(perp_price, spot_price)

        # Gate 1: z-score threshold (strictly greater than, not >=)
        if abs(z_score) <= cfg.entry_z_threshold:
            return EntrySignal(
                should_enter=False, side=None,
                z_score=z_score, funding_rate=funding_rate,
                expected_funding_usdt=expected_per_period,
                round_trip_fees_usdt=rt_fees,
                reason=f"|z|={abs(z_score):.2f} < threshold={cfg.entry_z_threshold}",
            )

        # Gate 2: fee check
        # Skipped when min_holding_periods_for_fee_check == 0
        # (useful for backtesting signal quality independently of economics)
        if cfg.min_holding_periods_for_fee_check > 0:
            min_income = expected_per_period * cfg.min_holding_periods_for_fee_check
            if min_income <= rt_fees:
                return EntrySignal(
                    should_enter=False, side=None,
                    z_score=z_score, funding_rate=funding_rate,
                    expected_funding_usdt=expected_per_period,
                    round_trip_fees_usdt=rt_fees,
                    reason=(
                        f"Fee check failed: expected income "
                        f"{min_income:.4f} USDT over {cfg.min_holding_periods_for_fee_check} "
                        f"periods <= round-trip fees {rt_fees:.4f} USDT"
                    ),
                )

        # Gate 3: entry basis check -- don't enter if basis already stretched
        if abs(current_basis) > cfg.max_entry_basis_bps:
            return EntrySignal(
                should_enter=False, side=None,
                z_score=z_score, funding_rate=funding_rate,
                expected_funding_usdt=expected_per_period,
                round_trip_fees_usdt=rt_fees,
                reason=(
                    f"Entry basis {current_basis:.1f} bps exceeds "
                    f"max {cfg.max_entry_basis_bps} bps"
                ),
            )

        # All gates passed -- determine which side to take
        side = (
            PositionSide.SHORT_PERP_LONG_SPOT
            if z_score > 0
            else PositionSide.LONG_PERP_SHORT_SPOT
        )

        return EntrySignal(
            should_enter=True,
            side=side,
            z_score=z_score,
            funding_rate=funding_rate,
            expected_funding_usdt=expected_per_period,
            round_trip_fees_usdt=rt_fees,
            reason=(
                f"Entry: z={z_score:.2f}, funding={funding_rate:.6f}, "
                f"basis={current_basis:.1f} bps, side={side.value}"
            ),
        )

    # -----------------------------------------------------------------------
    # Exit decision
    # -----------------------------------------------------------------------

    def check_exit(
        self,
        z_score: float,
        periods_held: int,
        perp_price: float,
        spot_price: float,
        entry_perp_price: float,
        entry_spot_price: float,
        side: PositionSide,
        daily_pnl_usdt: float,
    ) -> ExitSignal:
        """
        Decide whether to close an existing position.

        Checks four exit conditions in priority order:
            1. Kill switch: daily loss limit breached
            2. Risk gate:   basis has moved adversely beyond the stop
            3. Time stop:   maximum holding period reached
            4. Signal exit: z-score has reverted below exit threshold

        Parameters
        ----------
        z_score           : current OU z-score
        periods_held      : number of 8-hour periods since entry
        perp_price        : current perp mid price
        spot_price        : current spot mid price
        entry_perp_price  : perp price at the time we entered
        entry_spot_price  : spot price at the time we entered
        side              : which side we're on (from entry signal)
        daily_pnl_usdt    : today's cumulative PnL in USDT (negative = loss)
        """
        cfg = self.config

        # --- Exit 1: kill switch -------------------------------------------
        if daily_pnl_usdt < -abs(cfg.daily_loss_limit_usdt):
            return ExitSignal(
                should_exit=True,
                reason=(
                    f"Kill switch: daily PnL {daily_pnl_usdt:.2f} USDT "
                    f"< limit -{cfg.daily_loss_limit_usdt:.2f} USDT"
                ),
            )

        # --- Exit 2: adverse basis move ------------------------------------
        # Compute how much the basis has moved against us since entry.
        # For SHORT_PERP_LONG_SPOT: adverse = basis widens (perp goes up vs spot)
        # For LONG_PERP_SHORT_SPOT: adverse = basis narrows / inverts
        entry_basis = self.basis_bps(entry_perp_price, entry_spot_price)
        current_basis = self.basis_bps(perp_price, spot_price)
        basis_change = current_basis - entry_basis

        # Adverse direction depends on which side we're on
        adverse_basis_change = (
            basis_change                # SHORT_PERP: adverse = basis increases
            if side == PositionSide.SHORT_PERP_LONG_SPOT
            else -basis_change          # LONG_PERP:  adverse = basis decreases
        )

        if adverse_basis_change > cfg.max_basis_change_bps:
            return ExitSignal(
                should_exit=True,
                reason=(
                    f"Basis stop: adverse basis change {adverse_basis_change:.1f} bps "
                    f"> limit {cfg.max_basis_change_bps} bps"
                ),
            )

        # --- Exit 3: time stop ---------------------------------------------
        if periods_held >= cfg.max_holding_periods:
            return ExitSignal(
                should_exit=True,
                reason=(
                    f"Time stop: held {periods_held} periods "
                    f">= max {cfg.max_holding_periods}"
                ),
            )

        # --- Exit 4: signal reversion --------------------------------------
        if abs(z_score) < cfg.exit_z_threshold:
            return ExitSignal(
                should_exit=True,
                reason=(
                    f"Signal exit: |z|={abs(z_score):.2f} "
                    f"< exit threshold {cfg.exit_z_threshold}"
                ),
            )

        # No exit condition triggered
        return ExitSignal(should_exit=False, reason="Hold")
