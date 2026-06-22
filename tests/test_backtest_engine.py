"""
Tests for the BacktestEngine.

Strategy: use synthetic data throughout so tests are fast, deterministic,
and don't require any network access or real market data.

Two types of tests:
  1. Unit tests for internal helpers (_compute_price_pnl, _sharpe, etc.)
  2. Integration tests for the full run() method using synthetic DataFrames
     with a MockSignalGen that gives us precise control over entry/exit signals.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from funding_arb.backtest.engine import (
    BacktestConfig,
    BacktestEngine,
    BacktestResults,
    TradeRecord,
)
from funding_arb.models.ou_model import OUModel, simulate_ou
from funding_arb.signal.signal_generator import (
    EntrySignal,
    ExitSignal,
    PositionSide,
    SignalConfig,
    SignalGenerator,
)


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _make_timestamps(n: int, freq: str = "8h") -> pd.DatetimeIndex:
    return pd.date_range("2025-01-01", periods=n, freq=freq, tz="UTC")


def _make_funding_df(n: int, rate: float = 0.0001, seed: int = 0) -> pd.DataFrame:
    """Synthetic funding rate DataFrame with a constant or OU-generated rate."""
    times = _make_timestamps(n, "8h")
    rates = simulate_ou(n, theta=0.2, mu=rate, sigma=rate * 0.5, seed=seed)
    return pd.DataFrame(
        {"symbol": "BTCUSDT", "funding_time": times, "funding_rate": rates}
    )


def _make_klines_df(n_funding: int, price: float = 50_000.0, spread: float = 5.0) -> pd.DataFrame:
    """
    Synthetic hourly klines covering the same period as n_funding funding intervals.
    Funding is every 8 hours, so we need 8 × n_funding hourly candles.
    """
    n_candles = 8 * n_funding + 8   # a little extra to ensure full coverage
    times = _make_timestamps(n_candles, "1h")
    closes = np.full(n_candles, price + spread)
    return pd.DataFrame(
        {"symbol": "BTCUSDT", "open_time": times, "close": closes}
    )


# ---------------------------------------------------------------------------
# Mock signal generator for controlled integration tests
# ---------------------------------------------------------------------------

class _ControlledSignalGen:
    """
    A mock SignalGenerator that returns a predefined sequence of entry/exit signals.

    entry_schedule : set of integer indices (into the post-burn-in rows) where
                     we should enter a trade.
    exit_after     : number of periods to hold before exiting via signal reversion.
    """

    def __init__(
        self,
        entry_schedule: set,
        exit_after: int,
        notional: float = 1000.0,
        fee_bps: float = 5.5,
    ):
        self._entry_schedule = entry_schedule
        self._exit_after     = exit_after
        self._notional       = notional
        self._fee_bps        = fee_bps
        self._call_count     = 0       # counts check_entry calls (flat periods)
        self._hold_count     = 0       # counts check_exit calls (holding periods)

    def check_entry(self, z_score, funding_rate, perp_price, spot_price):
        idx = self._call_count
        self._call_count += 1
        if idx in self._entry_schedule:
            return EntrySignal(
                should_enter=True,
                side=PositionSide.SHORT_PERP_LONG_SPOT,
                z_score=z_score,
                funding_rate=funding_rate,
                expected_funding_usdt=abs(funding_rate) * self._notional,
                round_trip_fees_usdt=self.round_trip_fees_usdt(),
                reason="Controlled entry",
            )
        return EntrySignal(
            should_enter=False, side=None,
            z_score=z_score, funding_rate=funding_rate,
            expected_funding_usdt=0.0,
            round_trip_fees_usdt=self.round_trip_fees_usdt(),
            reason="No entry",
        )

    def check_exit(self, z_score, periods_held, perp_price, spot_price,
                   entry_perp_price, entry_spot_price, side, daily_pnl_usdt):
        if periods_held >= self._exit_after:
            return ExitSignal(should_exit=True, reason="Controlled exit")
        return ExitSignal(should_exit=False, reason="Hold")

    def round_trip_fees_usdt(self, notional=None):
        n = notional or self._notional
        return 4 * (self._fee_bps / 10_000) * n


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def engine() -> BacktestEngine:
    return BacktestEngine(config=BacktestConfig(ou_window=30))


@pytest.fixture
def small_data():
    """120 funding periods (~40 days) of synthetic data."""
    n = 120
    funding = _make_funding_df(n, rate=0.0005)
    perp    = _make_klines_df(n, price=50_000.0, spread=5.0)   # perp slightly above spot
    spot    = _make_klines_df(n, price=50_000.0, spread=0.0)
    return funding, perp, spot


# ---------------------------------------------------------------------------
# Unit tests: _compute_price_pnl
# ---------------------------------------------------------------------------

class TestComputePricePnL:
    """Verify the basis PnL formula for both trade directions."""

    def _trade(self, side, entry_perp, entry_spot):
        return TradeRecord(
            entry_time=pd.Timestamp("2025-01-01", tz="UTC"),
            side=side,
            entry_perp_price=entry_perp,
            entry_spot_price=entry_spot,
            entry_z_score=2.5,
            entry_funding_rate=0.001,
        )

    def test_short_perp_zero_pnl_when_prices_unchanged(self, engine):
        trade = self._trade(PositionSide.SHORT_PERP_LONG_SPOT, 50_010.0, 50_000.0)
        pnl = engine._compute_price_pnl(trade, 50_010.0, 50_000.0)
        assert pnl == pytest.approx(0.0, abs=1e-6)

    def test_short_perp_profits_when_basis_narrows(self, engine):
        # Enter: perp=50010, spot=50000 (basis=2 bps)
        # Exit:  perp=50000, spot=50000 (basis=0 bps) → basis narrowed, good for us
        trade = self._trade(PositionSide.SHORT_PERP_LONG_SPOT, 50_010.0, 50_000.0)
        pnl = engine._compute_price_pnl(trade, 50_000.0, 50_000.0)
        assert pnl > 0

    def test_short_perp_loses_when_basis_widens(self, engine):
        # Enter: perp=50010, spot=50000 (basis=2 bps)
        # Exit:  perp=50110, spot=50000 (basis=22 bps) → basis widened, bad for us
        trade = self._trade(PositionSide.SHORT_PERP_LONG_SPOT, 50_010.0, 50_000.0)
        pnl = engine._compute_price_pnl(trade, 50_110.0, 50_000.0)
        assert pnl < 0

    def test_long_perp_zero_pnl_when_prices_unchanged(self, engine):
        trade = self._trade(PositionSide.LONG_PERP_SHORT_SPOT, 49_990.0, 50_000.0)
        pnl = engine._compute_price_pnl(trade, 49_990.0, 50_000.0)
        assert pnl == pytest.approx(0.0, abs=1e-6)

    def test_long_perp_profits_when_basis_rises(self, engine):
        # Enter: perp below spot; exit: perp converges to spot → good for long perp
        trade = self._trade(PositionSide.LONG_PERP_SHORT_SPOT, 49_990.0, 50_000.0)
        pnl = engine._compute_price_pnl(trade, 50_000.0, 50_000.0)
        assert pnl > 0

    def test_pnl_scales_with_notional(self):
        cfg    = BacktestConfig(signal_config=SignalConfig(notional_usdt=2000.0))
        eng    = BacktestEngine(config=cfg)
        trade  = TradeRecord(
            entry_time=pd.Timestamp("2025-01-01", tz="UTC"),
            side=PositionSide.SHORT_PERP_LONG_SPOT,
            entry_perp_price=50_010.0, entry_spot_price=50_000.0,
            entry_z_score=2.5, entry_funding_rate=0.001,
        )
        pnl_1000 = BacktestEngine()._compute_price_pnl(trade, 50_000.0, 50_000.0)
        pnl_2000 = eng._compute_price_pnl(trade, 50_000.0, 50_000.0)
        assert pnl_2000 == pytest.approx(2 * pnl_1000, rel=1e-6)


# ---------------------------------------------------------------------------
# Unit tests: _sharpe
# ---------------------------------------------------------------------------

class TestSharpe:
    def test_sharpe_zero_when_flat(self, engine):
        curve = pd.Series([0.0, 0.0, 0.0, 0.0])
        assert engine._sharpe(curve) == 0.0

    def test_sharpe_positive_for_consistent_gains(self, engine):
        # Use a noisy but consistently positive return series
        rng = np.random.default_rng(42)
        changes = np.abs(rng.normal(0.5, 0.1, 200))   # always positive, with noise
        curve = pd.Series(np.cumsum(changes))
        assert engine._sharpe(curve) > 0

    def test_sharpe_negative_for_consistent_losses(self, engine):
        rng = np.random.default_rng(42)
        changes = -np.abs(rng.normal(0.5, 0.1, 200))  # always negative, with noise
        curve = pd.Series(np.cumsum(changes))
        assert engine._sharpe(curve) < 0

    def test_sharpe_handles_two_element_series(self, engine):
        curve = pd.Series([0.0, 1.0])
        result = engine._sharpe(curve)
        assert np.isfinite(result)


# ---------------------------------------------------------------------------
# Unit tests: _max_drawdown
# ---------------------------------------------------------------------------

class TestMaxDrawdown:
    def test_zero_drawdown_for_monotonically_rising_curve(self, engine):
        curve = pd.Series([0.0, 1.0, 2.0, 3.0])
        assert engine._max_drawdown(curve) == pytest.approx(0.0)

    def test_correct_drawdown(self, engine):
        # Peaks at 10, falls to 3 → drawdown = 3 - 10 = -7
        curve = pd.Series([0.0, 5.0, 10.0, 3.0, 6.0])
        assert engine._max_drawdown(curve) == pytest.approx(-7.0)

    def test_empty_series_returns_zero(self, engine):
        assert engine._max_drawdown(pd.Series([], dtype=float)) == 0.0

    def test_drawdown_negative_or_zero(self, engine):
        curve = pd.Series(np.random.randn(100).cumsum())
        assert engine._max_drawdown(curve) <= 0.0


# ---------------------------------------------------------------------------
# Integration tests: full run()
# ---------------------------------------------------------------------------

class TestBacktestRun:
    def test_no_trades_when_signal_gen_never_enters(self, small_data):
        funding, perp, spot = small_data
        mock_sig = _ControlledSignalGen(entry_schedule=set(), exit_after=5)
        eng = BacktestEngine(
            config=BacktestConfig(ou_window=30),
            signal_gen=mock_sig,
        )
        results = eng.run(funding, perp, spot)

        assert results.n_trades == 0
        assert results.total_pnl_usdt == pytest.approx(0.0)
        assert results.equity_curve.sum() == pytest.approx(0.0)

    def test_single_trade_executes_and_closes(self, small_data):
        funding, perp, spot = small_data
        # Enter on the very first eligible flat period, hold for 5 periods
        mock_sig = _ControlledSignalGen(entry_schedule={0}, exit_after=5)
        eng = BacktestEngine(
            config=BacktestConfig(ou_window=30),
            signal_gen=mock_sig,
        )
        results = eng.run(funding, perp, spot)

        assert results.n_trades == 1
        trade = results.trades[0]
        assert trade.periods_held == 5
        assert trade.exit_reason == "Controlled exit"
        assert trade.exit_time is not None

    def test_trade_record_pnl_components_consistent(self, small_data):
        funding, perp, spot = small_data
        mock_sig = _ControlledSignalGen(entry_schedule={0}, exit_after=3)
        eng = BacktestEngine(config=BacktestConfig(ou_window=30), signal_gen=mock_sig)
        results = eng.run(funding, perp, spot)

        assert results.n_trades >= 1
        t = results.trades[0]
        # total = funding + price + fees (fees already negative in record)
        expected_total = t.funding_pnl_usdt + t.price_pnl_usdt + t.fees_usdt
        assert t.total_pnl_usdt == pytest.approx(expected_total, abs=1e-6)

    def test_equity_curve_length_matches_data(self, small_data):
        funding, perp, spot = small_data
        mock_sig = _ControlledSignalGen(entry_schedule={0}, exit_after=3)
        eng = BacktestEngine(config=BacktestConfig(ou_window=30), signal_gen=mock_sig)
        results = eng.run(funding, perp, spot)

        # Equity curve index aligns with funding timestamps
        assert len(results.equity_curve) == len(funding)

    def test_two_sequential_trades(self, small_data):
        funding, perp, spot = small_data
        # Enter at flat periods 0 and 1 (after first trade exits, second enters)
        mock_sig = _ControlledSignalGen(entry_schedule={0, 1}, exit_after=3)
        eng = BacktestEngine(config=BacktestConfig(ou_window=30), signal_gen=mock_sig)
        results = eng.run(funding, perp, spot)

        assert results.n_trades >= 2

    def test_results_has_all_expected_fields(self, small_data):
        funding, perp, spot = small_data
        mock_sig = _ControlledSignalGen(entry_schedule={0}, exit_after=3)
        eng = BacktestEngine(config=BacktestConfig(ou_window=30), signal_gen=mock_sig)
        results = eng.run(funding, perp, spot)

        assert isinstance(results, BacktestResults)
        assert isinstance(results.equity_curve, pd.Series)
        assert isinstance(results.trades, list)
        assert isinstance(results.sharpe_ratio, float)
        assert isinstance(results.max_drawdown_usdt, float)
        assert isinstance(results.win_rate, float)

    def test_win_rate_between_zero_and_one(self, small_data):
        funding, perp, spot = small_data
        mock_sig = _ControlledSignalGen(entry_schedule={0, 5, 10}, exit_after=3)
        eng = BacktestEngine(config=BacktestConfig(ou_window=30), signal_gen=mock_sig)
        results = eng.run(funding, perp, spot)

        assert 0.0 <= results.win_rate <= 1.0

    def test_summary_string_non_empty(self, small_data):
        funding, perp, spot = small_data
        mock_sig = _ControlledSignalGen(entry_schedule={0}, exit_after=3)
        eng = BacktestEngine(config=BacktestConfig(ou_window=30), signal_gen=mock_sig)
        results = eng.run(funding, perp, spot)
        summary = results.summary()

        assert "BACKTEST RESULTS" in summary
        assert "Trades" in summary
        assert "Sharpe" in summary

    def test_max_drawdown_non_positive(self, small_data):
        funding, perp, spot = small_data
        mock_sig = _ControlledSignalGen(entry_schedule={0, 5}, exit_after=3)
        eng = BacktestEngine(config=BacktestConfig(ou_window=30), signal_gen=mock_sig)
        results = eng.run(funding, perp, spot)

        assert results.max_drawdown_usdt <= 0.0
