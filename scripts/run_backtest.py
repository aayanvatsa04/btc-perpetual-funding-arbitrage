"""
Run a full backtest of the funding rate arbitrage strategy on real Bybit data.

This script is the first time all four layers we've built work together:

    Data layer  →  OU model  →  Signal layer  →  Backtest engine

Usage:
    python scripts/run_backtest.py

What it does:
    1. Fetches the last 6 months of BTC/USDT funding rates and hourly
       prices from Bybit's public API (uses the local cache if already fetched)
    2. Runs the walk-forward backtest -- fitting the OU model on a rolling
       90-period window and generating signals at each funding interval
    3. Prints a full summary: stats, z-score diagnostics, trade-by-trade log
    4. Saves results to results/backtest_trades.csv and results/equity_curve.csv

How to read the output:
    - Sharpe ratio: how much return we earn per unit of risk.
      >1.0 is decent. >2.0 is good. Negative means we lost money.
    - Max drawdown: the worst peak-to-trough loss in USDT.
      A small max drawdown relative to total PnL is ideal.
    - Win rate: fraction of trades that made money.
      Even a 50% win rate can be profitable if winners are bigger than losers.
    - Avg holding periods: how many 8-hour periods each trade lasted on average.
      Low = strategy is exiting quickly. High = sitting in trades for days.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

# Allow running directly without PYTHONPATH (pip install -e . handles this normally)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from funding_arb.backtest.engine import BacktestConfig, BacktestEngine
from funding_arb.data.market_data_service import MarketDataService
from funding_arb.signal.signal_generator import SignalConfig

# ---------------------------------------------------------------------------
# Configuration -- tweak these to experiment
# ---------------------------------------------------------------------------

SYMBOL = "BTCUSDT"
# LOOKBACK_DAYS = 180     # how far back to fetch data (6 months gives ~540 funding periods)
LOOKBACK_DAYS = 730   # 2 years instead of 6 months
# OU_WINDOW     = 90      # rolling window for OU fitting (30 days of 8-hourly data)
OU_WINDOW = 270   # 90 days instead of 30 days

SIGNAL_CONFIG = SignalConfig(
    entry_z_threshold             = 1.5,   # lowered from 2.0
    exit_z_threshold              = 0.5,   # lowered proportionally
    max_holding_periods           = 21,
    taker_fee_bps                 = 2.0,   # maker fee instead of taker
    min_holding_periods_for_fee_check = 3, # fee gate still ON
    notional_usdt                 = 1000.0,
    max_entry_basis_bps           = 50.0,
    max_basis_change_bps          = 100.0,
    daily_loss_limit_usdt         = 100.0,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _section(title: str) -> None:
    width = 68
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}")


def _print_z_diagnostics(z_scores: pd.DataFrame) -> None:
    """
    Print statistics about the rolling z-scores.

    This tells us whether the OU model is behaving sensibly:
    - Z-scores should be roughly normally distributed (mean ~0, std ~1)
    - Values beyond ±2 should be uncommon (~5% of the time by definition)
    - If z-scores are always tiny, there's no signal to trade on
    - If z-scores are constantly extreme, the model may be misfitted
    """
    valid = z_scores["z_score"].dropna()
    if valid.empty:
        print("  No z-scores computed (insufficient data after burn-in).")
        return

    extreme_pct = (valid.abs() > 2.0).mean() * 100

    print(f"  Observations (post burn-in) : {len(valid):,}")
    print(f"  Mean z-score                : {valid.mean():.3f}  (should be near 0)")
    print(f"  Std  z-score                : {valid.std():.3f}  (should be near 1)")
    print(f"  Min / Max                   : {valid.min():.2f} / {valid.max():.2f}")
    print(f"  |z| > 2.0 (entry zone)      : {extreme_pct:.1f}%  (expect ~5% for normal data)")

    if valid.std() < 0.3:
        print("\n  ⚠ Warning: z-scores have very low std. The OU model may be")
        print("    fitting a near-flat series. Check the funding rate data.")
    if extreme_pct > 20:
        print("\n  ⚠ Warning: z-scores are frequently extreme (>20% of periods).")
        print("    Consider raising the OU window or entry threshold.")


def _print_trade_log(trades: list) -> None:
    """Print one line per trade in a readable table."""
    if not trades:
        print("  No trades executed.")
        return

    header = (
        f"  {'#':>3}  {'Entry':>16}  {'Exit':>16}  "
        f"{'Side':>5}  {'Held':>4}  "
        f"{'Funding':>8}  {'Price':>7}  {'Fees':>6}  {'Total':>8}  Exit reason"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    for i, t in enumerate(trades, 1):
        side_short = "SHORT" if "short_perp" in t.side.value else "LONG "
        entry_str  = t.entry_time.strftime("%Y-%m-%d %H:%M")
        exit_str   = t.exit_time.strftime("%Y-%m-%d %H:%M") if t.exit_time else "Open"
        reason     = t.exit_reason[:22] if t.exit_reason else ""

        print(
            f"  {i:>3}  {entry_str:>16}  {exit_str:>16}  "
            f"{side_short:>5}  {t.periods_held:>4}  "
            f"{t.funding_pnl_usdt:>+8.2f}  {t.price_pnl_usdt:>+7.2f}  "
            f"{t.fees_usdt:>+6.2f}  {t.total_pnl_usdt:>+8.2f}  {reason}"
        )


def _print_best_worst(trades: list, n: int = 3) -> None:
    if not trades:
        return
    sorted_trades = sorted(trades, key=lambda t: t.total_pnl_usdt, reverse=True)

    print(f"\n  Top {min(n, len(trades))} best trades:")
    for t in sorted_trades[:n]:
        print(f"    {t.entry_time.date()} → {t.total_pnl_usdt:+.2f} USDT  "
              f"({t.periods_held} periods, {t.exit_reason[:30]})")

    print(f"\n  Top {min(n, len(trades))} worst trades:")
    for t in sorted_trades[-n:]:
        print(f"    {t.entry_time.date()} → {t.total_pnl_usdt:+.2f} USDT  "
              f"({t.periods_held} periods, {t.exit_reason[:30]})")


def _save_results(results, results_dir: Path) -> None:
    """Save trade log and equity curve as CSV files."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # Equity curve
    equity_path = results_dir / "equity_curve.csv"
    results.equity_curve.to_csv(equity_path, header=["cumulative_pnl_usdt"])

    # Trade log
    if results.trades:
        rows = []
        for t in results.trades:
            rows.append({
                "entry_time":         t.entry_time,
                "exit_time":          t.exit_time,
                "side":               t.side.value,
                "entry_perp_price":   t.entry_perp_price,
                "entry_spot_price":   t.entry_spot_price,
                "exit_perp_price":    t.exit_perp_price,
                "exit_spot_price":    t.exit_spot_price,
                "entry_z_score":      round(t.entry_z_score, 4),
                "exit_z_score":       round(t.exit_z_score, 4) if t.exit_z_score else None,
                "periods_held":       t.periods_held,
                "funding_pnl_usdt":   round(t.funding_pnl_usdt, 4),
                "price_pnl_usdt":     round(t.price_pnl_usdt, 4),
                "fees_usdt":          round(t.fees_usdt, 4),
                "total_pnl_usdt":     round(t.total_pnl_usdt, 4),
                "exit_reason":        t.exit_reason,
            })
        pd.DataFrame(rows).to_csv(results_dir / "backtest_trades.csv", index=False)

    print(f"\n  Saved: {equity_path.name}")
    print(f"  Saved: backtest_trades.csv  ({len(results.trades)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    end   = datetime.now(timezone.utc)
    start = end - timedelta(days=LOOKBACK_DAYS)

    # -----------------------------------------------------------------------
    # 1. Fetch data
    # -----------------------------------------------------------------------
    _section("DATA FETCH")
    print(f"  Symbol        : {SYMBOL}")
    print(f"  Period        : {start.date()} → {end.date()}  ({LOOKBACK_DAYS} days)")
    print()

    service = MarketDataService()

    print("  Fetching funding rates ...", end=" ", flush=True)
    funding_df = service.get_funding_rates(SYMBOL, start, end)
    print(f"{len(funding_df):,} records")

    print("  Fetching perp  klines  ...", end=" ", flush=True)
    perp_df = service.get_klines(SYMBOL, "linear", start, end)
    print(f"{len(perp_df):,} candles")

    print("  Fetching spot  klines  ...", end=" ", flush=True)
    spot_df = service.get_klines(SYMBOL, "spot", start, end)
    print(f"{len(spot_df):,} candles")

    if funding_df.empty:
        print("\n  ERROR: No funding rate data returned. Check your connection.")
        return

    # Print a few live funding rates so we can see the data is real
    print()
    print("  Most recent funding rates:")
    for _, row in funding_df.tail(3).iterrows():
        print(f"    {row['funding_time']}  →  {row['funding_rate']:+.6f}  "
              f"({row['funding_rate'] * 100:+.4f}%)")

    # -----------------------------------------------------------------------
    # 2. Run backtest
    # -----------------------------------------------------------------------
    _section("BACKTEST CONFIG")
    print(f"  OU window            : {OU_WINDOW} periods ({OU_WINDOW // 3} days)")
    print(f"  Entry z threshold    : {SIGNAL_CONFIG.entry_z_threshold}")
    print(f"  Exit  z threshold    : {SIGNAL_CONFIG.exit_z_threshold}")
    print(f"  Max holding periods  : {SIGNAL_CONFIG.max_holding_periods} "
          f"({SIGNAL_CONFIG.max_holding_periods // 3} days)")
    print(f"  Notional             : ${SIGNAL_CONFIG.notional_usdt:,.0f} per leg")
    print(f"  Taker fee            : {SIGNAL_CONFIG.taker_fee_bps} bps "
          f"({SIGNAL_CONFIG.taker_fee_bps / 100:.3f}%)")
    print(f"  Round-trip fee       : ${4 * SIGNAL_CONFIG.taker_fee_bps / 10_000 * SIGNAL_CONFIG.notional_usdt:.2f} "
          f"per trade")
    print(f"  Daily loss limit     : ${SIGNAL_CONFIG.daily_loss_limit_usdt:.0f}")

    print("\n  Running ... ", end="", flush=True)
    config = BacktestConfig(
        symbol=SYMBOL,
        ou_window=OU_WINDOW,
        signal_config=SIGNAL_CONFIG,
    )
    engine  = BacktestEngine(config=config)
    results = engine.run(funding_df, perp_df, spot_df)
    print("done.")

    # -----------------------------------------------------------------------
    # 3. Print results
    # -----------------------------------------------------------------------
    _section("SUMMARY")
    print(results.summary())

    _section("Z-SCORE DIAGNOSTICS")
    _print_z_diagnostics(results.z_scores)

    _section("TRADE LOG")
    _print_trade_log(results.trades)

    if results.n_trades > 1:
        _section("BEST & WORST TRADES")
        _print_best_worst(results.trades, n=3)

    # -----------------------------------------------------------------------
    # 4. Save
    # -----------------------------------------------------------------------
    _section("SAVING RESULTS")
    _save_results(results, RESULTS_DIR)

    # -----------------------------------------------------------------------
    # 5. Interpretation guide
    # -----------------------------------------------------------------------
    _section("HOW TO READ THESE RESULTS")
    print("""
  COLUMNS IN THE TRADE LOG:
  ─────────────────────────
  Held      Number of 8-hour funding periods the trade was open.
            Multiply by 8 to get hours, divide by 3 to get days.

  Funding   PnL collected from funding payments while holding.
            This is the core income source of the strategy.
            Positive = we collected, negative = we paid.

  Price     PnL from the perp/spot basis change (should be small).
            If consistently large and negative, the hedge is leaking.

  Fees      Round-trip taker fees. Always negative ($2.20 per trade
            at $1000 notional and 5.5 bps taker fee per leg).

  Total     Funding + Price + Fees. The bottom line per trade.

  EXIT REASONS TO WATCH FOR:
  ──────────────────────────
  Signal exit      → z reverted below 0.75. The normal, healthy exit.
  Time stop        → held 21 periods without reversion. Investigate why.
  Basis stop       → basis moved 100 bps against us. Risk gate fired.
  Kill switch      → daily loss limit hit. Should be rare.
  End of backtest  → position still open when history ran out.
    """)


if __name__ == "__main__":
    main()
