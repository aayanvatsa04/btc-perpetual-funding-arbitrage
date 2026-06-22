"""Tests for MarketDataCache round-tripping data through SQLite."""

from pathlib import Path

import pandas as pd
import pytest

from funding_arb.data.cache import MarketDataCache


@pytest.fixture
def cache(tmp_path: Path) -> MarketDataCache:
    return MarketDataCache(db_path=tmp_path / "test_cache.sqlite3")


class TestMarketDataCacheFundingRates:
    def test_round_trip(self, cache: MarketDataCache):
        df = pd.DataFrame(
            {
                "symbol": ["BTCUSDT", "BTCUSDT"],
                "funding_time": pd.to_datetime(
                    ["2026-01-01T00:00:00Z", "2026-01-01T08:00:00Z"], utc=True
                ),
                "funding_rate": [0.0001, -0.0002],
            }
        )

        cache.upsert_funding_rates(df)
        result = cache.get_funding_rates("BTCUSDT")

        assert len(result) == 2
        assert result.iloc[0]["funding_rate"] == pytest.approx(0.0001)

    def test_upsert_is_idempotent(self, cache: MarketDataCache):
        df = pd.DataFrame(
            {
                "symbol": ["BTCUSDT"],
                "funding_time": pd.to_datetime(["2026-01-01T00:00:00Z"], utc=True),
                "funding_rate": [0.0001],
            }
        )

        cache.upsert_funding_rates(df)
        cache.upsert_funding_rates(df)  # same row inserted twice
        result = cache.get_funding_rates("BTCUSDT")

        assert len(result) == 1

    def test_unknown_symbol_returns_empty_frame(self, cache: MarketDataCache):
        result = cache.get_funding_rates("ETHUSDT")
        assert result.empty


class TestMarketDataCacheKlines:
    def test_round_trip(self, cache: MarketDataCache):
        df = pd.DataFrame(
            {
                "symbol": ["BTCUSDT"],
                "open_time": pd.to_datetime(["2026-01-01T00:00:00Z"], utc=True),
                "open": [42000.0],
                "high": [42500.0],
                "low": [41800.0],
                "close": [42300.0],
                "volume": [120.5],
            }
        )

        cache.upsert_klines(df, category="linear")
        result = cache.get_klines("BTCUSDT", "linear")

        assert len(result) == 1
        assert result.iloc[0]["close"] == pytest.approx(42300.0)

    def test_spot_and_perp_categories_are_isolated(self, cache: MarketDataCache):
        perp_df = pd.DataFrame(
            {
                "symbol": ["BTCUSDT"], "open_time": pd.to_datetime(["2026-01-01T00:00:00Z"], utc=True),
                "open": [42000.0], "high": [42500.0], "low": [41800.0],
                "close": [42300.0], "volume": [120.5],
            }
        )
        spot_df = perp_df.copy()
        spot_df["close"] = 42280.0  # slightly different basis

        cache.upsert_klines(perp_df, category="linear")
        cache.upsert_klines(spot_df, category="spot")

        perp_result = cache.get_klines("BTCUSDT", "linear")
        spot_result = cache.get_klines("BTCUSDT", "spot")

        assert perp_result.iloc[0]["close"] == pytest.approx(42300.0)
        assert spot_result.iloc[0]["close"] == pytest.approx(42280.0)
