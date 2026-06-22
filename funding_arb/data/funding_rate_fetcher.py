"""
Fetches historical funding rate data from Bybit's public REST API.

Endpoint reference:
GET /v5/market/funding/history
https://bybit-exchange.github.io/docs/v5/market/history-fund-rate
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from funding_arb import config
from funding_arb.data.http_client import BybitHTTPClient

_COLUMNS = ["symbol", "funding_rate", "funding_time"]


class FundingRateFetcher:
    """Pulls and paginates historical funding rate data for a single symbol."""

    def __init__(self, client: Optional[BybitHTTPClient] = None) -> None:
        self.client = client or BybitHTTPClient()

    def fetch_window(
        self,
        symbol: str,
        start_time_ms: int,
        end_time_ms: int,
        limit: int = config.MAX_FUNDING_RECORDS_PER_REQUEST,
    ) -> pd.DataFrame:
        """
        Fetch a single page of funding rate history.

        Bybit returns records in descending time order, capped at `limit`
        per call, so a single call only covers a few weeks of 8-hourly
        data. Use `fetch_history` to paginate over a longer range.
        """
        params = {
            "category": "linear",
            "symbol": symbol,
            "startTime": start_time_ms,
            "endTime": end_time_ms,
            "limit": limit,
        }

        payload = self.client.get("/v5/market/funding/history", params)
        records = payload.get("result", {}).get("list", [])

        if not records:
            return pd.DataFrame(columns=_COLUMNS)

        df = pd.DataFrame(records)
        df = df.rename(
            columns={
                "fundingRate": "funding_rate",
                "fundingRateTimestamp": "funding_time",
            }
        )
        df["funding_rate"] = df["funding_rate"].astype(float)
        df["funding_time"] = pd.to_datetime(
            df["funding_time"].astype("int64"), unit="ms", utc=True
        )
        return df[_COLUMNS].sort_values("funding_time").reset_index(drop=True)

    def fetch_history(
        self,
        symbol: str,
        start: datetime,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Fetch the full funding rate history between `start` and `end`,
        transparently paginating backwards across multiple API calls.
        """
        end = end or datetime.now(timezone.utc)
        start_ms = int(start.timestamp() * 1000)
        cursor_end_ms = int(end.timestamp() * 1000)
        start_ts = pd.Timestamp(start, tz="UTC") if start.tzinfo is None else pd.Timestamp(start)

        all_frames = []

        # Bybit's startTime/endTime window with a fixed limit returns the
        # most recent `limit` records inside that window, so we page
        # backwards from `end` towards `start`, shrinking the window
        # each iteration until we've covered the full requested range.
        while True:
            df = self.fetch_window(symbol, start_ms, cursor_end_ms)
            if df.empty:
                break

            all_frames.append(df)
            earliest = df["funding_time"].min()

            if earliest <= start_ts:
                break

            cursor_end_ms = int(earliest.timestamp() * 1000) - 1
            time.sleep(0.2)  # stay well under Bybit's public rate limit

        if not all_frames:
            return pd.DataFrame(columns=_COLUMNS)

        result = pd.concat(all_frames, ignore_index=True)
        result = result.drop_duplicates(subset=["funding_time"]).sort_values("funding_time")
        result = result[result["funding_time"] >= start_ts]
        return result.reset_index(drop=True)
