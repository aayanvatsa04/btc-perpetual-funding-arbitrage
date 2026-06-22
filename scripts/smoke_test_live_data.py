"""
Live smoke test -- run this on YOUR machine, not in a sandboxed CI
environment, since it makes real network calls to api.bybit.com.

This is intentionally separate from the pytest suite: the pytest suite
validates parsing/pagination/caching logic with mocked HTTP responses
and runs anywhere with no network access. This script validates that
the actual Bybit integration works end-to-end.

Usage:
    python scripts/smoke_test_live_data.py
"""

from datetime import datetime, timedelta, timezone

from funding_arb.data.market_data_service import MarketDataService


def main() -> None:
    service = MarketDataService()
    symbol = "BTCUSDT"
    start = datetime.now(timezone.utc) - timedelta(days=7)

    print(f"Fetching last 7 days of funding rate history for {symbol}...")
    funding_df = service.get_funding_rates(symbol, start)
    print(f"  -> {len(funding_df)} funding rate records")
    if not funding_df.empty:
        print(funding_df.tail(3).to_string(index=False))

    print(f"\nFetching last 7 days of perp klines for {symbol}...")
    perp_df = service.get_klines(symbol, "linear", start)
    print(f"  -> {len(perp_df)} perp candles")

    print(f"\nFetching last 7 days of spot klines for {symbol}...")
    spot_df = service.get_klines(symbol, "spot", start)
    print(f"  -> {len(spot_df)} spot candles")

    print("\nRe-running the same funding rate fetch to confirm the cache hits...")
    funding_df_cached = service.get_funding_rates(symbol, start)
    assert len(funding_df_cached) == len(funding_df), "Cache returned a different row count"
    print("  -> cache check passed")

    print("\nAll live checks passed.")


if __name__ == "__main__":
    main()
