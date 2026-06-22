"""
Tests for SignalGenerator entry/exit logic, fee checks, and risk gates.

All tests use a fixed SignalConfig so the thresholds are predictable.
No real market data needed -- we construct synthetic price/rate inputs.
"""

from __future__ import annotations

import pytest

from funding_arb.signal.signal_generator import (
    EntrySignal,
    ExitSignal,
    PositionSide,
    SignalConfig,
    SignalGenerator,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def cfg() -> SignalConfig:
    return SignalConfig(
        entry_z_threshold=2.0,
        exit_z_threshold=0.75,
        max_holding_periods=21,
        taker_fee_bps=5.5,
        min_holding_periods_for_fee_check=3,
        notional_usdt=1000.0,
        max_entry_basis_bps=50.0,
        max_basis_change_bps=100.0,
        daily_loss_limit_usdt=100.0,
    )


@pytest.fixture
def gen(cfg) -> SignalGenerator:
    return SignalGenerator(cfg)


# Prices that give a near-zero basis (0.01 bps) -- normal market conditions
PERP_PRICE  = 100_010.0
SPOT_PRICE  = 100_000.0

# A funding rate high enough to pass the fee check at notional=1000
# fee_check: abs(funding) * notional * min_periods > round_trip_fees
# round_trip = 4 * 5.5/10000 * 1000 = 2.20 USDT
# need: funding * 1000 * 3 > 2.20 → funding > 0.000733
HIGH_FUNDING  =  0.0010   # comfortably above threshold, z > 0 → SHORT_PERP
LOW_FUNDING   = -0.0010   # comfortably above threshold, z < 0 → LONG_PERP
TINY_FUNDING  =  0.0001   # too small to cover fees


# ---------------------------------------------------------------------------
# Basis helper
# ---------------------------------------------------------------------------

class TestBasisBps:
    def test_positive_basis(self, gen):
        # perp above spot → positive basis
        b = gen.basis_bps(100_100.0, 100_000.0)
        assert b == pytest.approx(10.0)   # 10 bps

    def test_negative_basis(self, gen):
        b = gen.basis_bps(99_900.0, 100_000.0)
        assert b == pytest.approx(-10.0)

    def test_zero_basis(self, gen):
        b = gen.basis_bps(100_000.0, 100_000.0)
        assert b == pytest.approx(0.0)

    def test_zero_spot_returns_zero(self, gen):
        # Guard against division by zero
        b = gen.basis_bps(100_000.0, 0.0)
        assert b == 0.0


# ---------------------------------------------------------------------------
# Fee helper
# ---------------------------------------------------------------------------

class TestRoundTripFees:
    def test_fee_formula(self, gen):
        # 4 fills × (5.5/10000) × 1000 = 4 × 0.55 = 2.20 USDT
        assert gen.round_trip_fees_usdt() == pytest.approx(2.20)

    def test_fee_scales_with_notional(self, gen):
        assert gen.round_trip_fees_usdt(notional=2000.0) == pytest.approx(4.40)

    def test_fee_with_custom_notional(self, gen):
        assert gen.round_trip_fees_usdt(notional=500.0) == pytest.approx(1.10)


# ---------------------------------------------------------------------------
# Entry signal
# ---------------------------------------------------------------------------

class TestCheckEntry:
    # --- Happy path: entries that should fire ---

    def test_enters_short_perp_when_z_positive(self, gen):
        sig = gen.check_entry(
            z_score=2.5, funding_rate=HIGH_FUNDING,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
        )
        assert sig.should_enter is True
        assert sig.side == PositionSide.SHORT_PERP_LONG_SPOT

    def test_enters_long_perp_when_z_negative(self, gen):
        sig = gen.check_entry(
            z_score=-2.5, funding_rate=LOW_FUNDING,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
        )
        assert sig.should_enter is True
        assert sig.side == PositionSide.LONG_PERP_SHORT_SPOT

    def test_entry_signal_contains_fee_and_funding_info(self, gen):
        sig = gen.check_entry(
            z_score=2.5, funding_rate=HIGH_FUNDING,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
        )
        assert sig.expected_funding_usdt == pytest.approx(HIGH_FUNDING * 1000.0)
        assert sig.round_trip_fees_usdt == pytest.approx(2.20)

    # --- Gate 1: z-score threshold ---

    def test_no_entry_when_z_below_threshold(self, gen):
        sig = gen.check_entry(
            z_score=1.5, funding_rate=HIGH_FUNDING,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
        )
        assert sig.should_enter is False
        assert sig.side is None

    def test_no_entry_when_z_exactly_at_threshold(self, gen):
        sig = gen.check_entry(
            z_score=2.0, funding_rate=HIGH_FUNDING,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
        )
        # 2.0 is NOT strictly greater than 2.0
        assert sig.should_enter is False

    def test_no_entry_when_z_zero(self, gen):
        sig = gen.check_entry(
            z_score=0.0, funding_rate=HIGH_FUNDING,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
        )
        assert sig.should_enter is False

    # --- Gate 2: fee check ---

    def test_no_entry_when_funding_too_small_to_cover_fees(self, gen):
        # TINY_FUNDING × 1000 × 3 = 0.30 USDT < 2.20 USDT round-trip fees
        sig = gen.check_entry(
            z_score=3.0, funding_rate=TINY_FUNDING,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
        )
        assert sig.should_enter is False
        assert "Fee check failed" in sig.reason

    # --- Gate 3: entry basis check ---

    def test_no_entry_when_basis_too_stretched(self, gen):
        # basis = (101000 - 100000) / 100000 * 10000 = 100 bps > max 50 bps
        sig = gen.check_entry(
            z_score=3.0, funding_rate=HIGH_FUNDING,
            perp_price=101_000.0, spot_price=100_000.0,
        )
        assert sig.should_enter is False
        assert "basis" in sig.reason.lower()

    def test_entry_allowed_when_basis_just_within_limit(self, gen):
        # basis = 40 bps < 50 bps limit
        perp = 100_000.0 * (1 + 40 / 10_000)
        sig = gen.check_entry(
            z_score=3.0, funding_rate=HIGH_FUNDING,
            perp_price=perp, spot_price=100_000.0,
        )
        assert sig.should_enter is True

    # --- Reason string is always populated ---

    def test_reason_always_populated(self, gen):
        for z in [-3.0, -1.0, 0.0, 1.0, 3.0]:
            sig = gen.check_entry(
                z_score=z, funding_rate=HIGH_FUNDING,
                perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
            )
            assert len(sig.reason) > 0


# ---------------------------------------------------------------------------
# Exit signal
# ---------------------------------------------------------------------------

# Shared entry context for exit tests
ENTRY_PERP  = 100_010.0
ENTRY_SPOT  = 100_000.0
SIDE_SHORT  = PositionSide.SHORT_PERP_LONG_SPOT
SIDE_LONG   = PositionSide.LONG_PERP_SHORT_SPOT


class TestCheckExit:
    # --- Exit 1: kill switch ---

    def test_exits_when_daily_loss_limit_breached(self, gen):
        sig = gen.check_exit(
            z_score=2.5, periods_held=2,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_SHORT, daily_pnl_usdt=-150.0,
        )
        assert sig.should_exit is True
        assert "Kill switch" in sig.reason

    def test_no_kill_switch_when_loss_within_limit(self, gen):
        # -50 USDT is within the 100 USDT daily limit
        sig = gen.check_exit(
            z_score=2.5, periods_held=2,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_SHORT, daily_pnl_usdt=-50.0,
        )
        assert sig.should_exit is False

    # --- Exit 2: basis stop ---

    def test_exits_when_basis_moves_adversely_for_short_perp(self, gen):
        # SHORT_PERP_LONG_SPOT: adverse = perp rises relative to spot
        # Entry basis ≈ 1 bps; move perp up by 110 bps → adverse change > 100 bps
        new_perp = SPOT_PRICE * (1 + 111 / 10_000)
        sig = gen.check_exit(
            z_score=2.0, periods_held=2,
            perp_price=new_perp, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_SHORT, daily_pnl_usdt=0.0,
        )
        assert sig.should_exit is True
        assert "Basis stop" in sig.reason

    def test_exits_when_basis_moves_adversely_for_long_perp(self, gen):
        # LONG_PERP_SHORT_SPOT: adverse = perp falls relative to spot
        # Entry basis ≈ 1 bps; move perp down by 110 bps → adverse change > 100 bps
        new_perp = SPOT_PRICE * (1 - 109 / 10_000)
        sig = gen.check_exit(
            z_score=-2.0, periods_held=2,
            perp_price=new_perp, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_LONG, daily_pnl_usdt=0.0,
        )
        assert sig.should_exit is True
        assert "Basis stop" in sig.reason

    def test_no_basis_stop_within_limit(self, gen):
        # 10 bps adverse move, limit is 100 bps
        new_perp = SPOT_PRICE * (1 + 11 / 10_000)
        sig = gen.check_exit(
            z_score=2.5, periods_held=2,
            perp_price=new_perp, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_SHORT, daily_pnl_usdt=0.0,
        )
        assert sig.should_exit is False

    # --- Exit 3: time stop ---

    def test_exits_when_max_holding_periods_reached(self, gen):
        sig = gen.check_exit(
            z_score=2.5, periods_held=21,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_SHORT, daily_pnl_usdt=0.0,
        )
        assert sig.should_exit is True
        assert "Time stop" in sig.reason

    def test_no_time_stop_before_max_periods(self, gen):
        sig = gen.check_exit(
            z_score=2.5, periods_held=20,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_SHORT, daily_pnl_usdt=0.0,
        )
        assert sig.should_exit is False

    # --- Exit 4: signal reversion ---

    def test_exits_when_z_reverts_below_exit_threshold(self, gen):
        sig = gen.check_exit(
            z_score=0.4, periods_held=5,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_SHORT, daily_pnl_usdt=0.0,
        )
        assert sig.should_exit is True
        assert "Signal exit" in sig.reason

    def test_exits_when_z_reverts_negative_but_small(self, gen):
        sig = gen.check_exit(
            z_score=-0.3, periods_held=5,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_SHORT, daily_pnl_usdt=0.0,
        )
        assert sig.should_exit is True

    def test_holds_when_z_still_above_exit_threshold(self, gen):
        sig = gen.check_exit(
            z_score=1.5, periods_held=5,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_SHORT, daily_pnl_usdt=0.0,
        )
        assert sig.should_exit is False
        assert sig.reason == "Hold"

    # --- Priority ordering ---

    def test_kill_switch_takes_priority_over_other_exits(self, gen):
        # Both kill switch and time stop would fire -- kill switch wins
        sig = gen.check_exit(
            z_score=0.1, periods_held=21,
            perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
            entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
            side=SIDE_SHORT, daily_pnl_usdt=-200.0,
        )
        assert sig.should_exit is True
        assert "Kill switch" in sig.reason

    # --- Reason always populated ---

    def test_reason_always_populated(self, gen):
        for z in [-3.0, 0.0, 3.0]:
            sig = gen.check_exit(
                z_score=z, periods_held=5,
                perp_price=PERP_PRICE, spot_price=SPOT_PRICE,
                entry_perp_price=ENTRY_PERP, entry_spot_price=ENTRY_SPOT,
                side=SIDE_SHORT, daily_pnl_usdt=0.0,
            )
            assert len(sig.reason) > 0
