"""Tests for FundingRateFetcher's response parsing and pagination logic."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from funding_arb.data.funding_rate_fetcher import FundingRateFetcher


def _bybit_payload(records: list[dict]) -> dict:
    return {"retCode": 0, "retMsg": "OK", "result": {"list": records}}


class TestFundingRateFetcher:
    def test_fetch_window_parses_single_page(self):
        mock_client = MagicMock()
        mock_client.get.return_value = _bybit_payload(
            [
                {"symbol": "BTCUSDT", "fundingRate": "0.0001", "fundingRateTimestamp": "1700000000000"},
                {"symbol": "BTCUSDT", "fundingRate": "-0.0002", "fundingRateTimestamp": "1700028800000"},
            ]
        )
        fetcher = FundingRateFetcher(client=mock_client)

        df = fetcher.fetch_window("BTCUSDT", 0, 1_800_000_000_000)

        assert list(df.columns) == ["symbol", "funding_rate", "funding_time"]
        assert len(df) == 2
        assert df.iloc[0]["funding_rate"] == pytest.approx(0.0001)
        assert df["funding_time"].is_monotonic_increasing

    def test_fetch_window_handles_empty_result(self):
        mock_client = MagicMock()
        mock_client.get.return_value = _bybit_payload([])
        fetcher = FundingRateFetcher(client=mock_client)

        df = fetcher.fetch_window("BTCUSDT", 0, 1_800_000_000_000)

        assert df.empty
        assert list(df.columns) == ["symbol", "funding_rate", "funding_time"]

    def test_fetch_history_paginates_until_start_reached(self):
        # First call returns the more recent batch; pagination then
        # triggers a second call that returns older records reaching
        # back to (or past) the requested start time.
        page_1 = _bybit_payload(
            [{"symbol": "BTCUSDT", "fundingRate": "0.0001", "fundingRateTimestamp": "1700100000000"}]
        )
        page_2 = _bybit_payload(
            [{"symbol": "BTCUSDT", "fundingRate": "0.0002", "fundingRateTimestamp": "1700000000000"}]
        )
        mock_client = MagicMock()
        mock_client.get.side_effect = [page_1, page_2]

        fetcher = FundingRateFetcher(client=mock_client)
        start = datetime.fromtimestamp(1700000000, tz=timezone.utc)
        end = datetime.fromtimestamp(1700100000, tz=timezone.utc)

        df = fetcher.fetch_history("BTCUSDT", start, end)

        assert mock_client.get.call_count == 2
        assert len(df) == 2
        assert df["funding_time"].is_monotonic_increasing

    def test_fetch_history_returns_empty_frame_when_no_data(self):
        mock_client = MagicMock()
        mock_client.get.return_value = _bybit_payload([])
        fetcher = FundingRateFetcher(client=mock_client)

        df = fetcher.fetch_history(
            "BTCUSDT",
            datetime.fromtimestamp(1700000000, tz=timezone.utc),
            datetime.fromtimestamp(1700100000, tz=timezone.utc),
        )

        assert df.empty
