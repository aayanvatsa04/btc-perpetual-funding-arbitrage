"""Tests for PriceFetcher's response parsing and pagination logic."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from funding_arb.data.price_fetcher import PriceFetcher


def _bybit_kline_payload(rows: list[list[str]]) -> dict:
    return {"retCode": 0, "retMsg": "OK", "result": {"list": rows}}


class TestPriceFetcher:
    def test_fetch_window_parses_single_page(self):
        mock_client = MagicMock()
        mock_client.get.return_value = _bybit_kline_payload(
            [
                ["1700000000000", "42000", "42500", "41800", "42300", "120.5", "5000000"],
                ["1700003600000", "42300", "42600", "42100", "42450", "98.2", "4100000"],
            ]
        )
        fetcher = PriceFetcher(client=mock_client)

        df = fetcher.fetch_window("BTCUSDT", "linear", 0, 1_800_000_000_000)

        assert list(df.columns) == ["symbol", "open_time", "open", "high", "low", "close", "volume"]
        assert len(df) == 2
        assert df.iloc[0]["close"] == pytest.approx(42300.0)
        assert df["open_time"].is_monotonic_increasing

    def test_fetch_window_handles_empty_result(self):
        mock_client = MagicMock()
        mock_client.get.return_value = _bybit_kline_payload([])
        fetcher = PriceFetcher(client=mock_client)

        df = fetcher.fetch_window("BTCUSDT", "linear", 0, 1_800_000_000_000)

        assert df.empty

    def test_fetch_klines_paginates_until_start_reached(self):
        page_1 = _bybit_kline_payload(
            [["1700007200000", "42500", "42700", "42400", "42600", "50", "2000000"]]
        )
        page_2 = _bybit_kline_payload(
            [["1700000000000", "42000", "42200", "41900", "42150", "60", "2500000"]]
        )
        mock_client = MagicMock()
        mock_client.get.side_effect = [page_1, page_2]

        fetcher = PriceFetcher(client=mock_client)
        start = datetime.fromtimestamp(1700000000, tz=timezone.utc)
        end = datetime.fromtimestamp(1700007200, tz=timezone.utc)

        df = fetcher.fetch_klines("BTCUSDT", "linear", start, end)

        assert mock_client.get.call_count == 2
        assert len(df) == 2
        assert df["open_time"].is_monotonic_increasing
