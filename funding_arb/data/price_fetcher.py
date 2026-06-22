"""
Fetches perpetual and spot price data from Bybit's public REST API.

Used to:
  1. Compute the perp/spot basis (needed to size and monitor the
     delta-neutral hedge).
  2. Mark open positions to market between funding settlements.

Endpoint reference:
GET /v5/market/kline
https://bybit-exchange.github.io/docs/v5/market/kline
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from funding_arb import config
from funding_arb.data.http_client import BybitHTTPClient

_COLUMNS = ["symbol", "open_time", "open", "high", "low", "close", "volume"]

# Bybit kline intervals are minute counts given as strings.
INTERVAL_1H = "60"


class PriceFetcher:
    """Pulls OHLC kline data for a perp ("linear") or spot symbol."""

    def __init__(self, client: Optional[BybitHTTPClient] = None) -> None:
        self.client = client or BybitHTTPClient()

    def fetch_window(
        self,
        symbol: str,
        category: str,
        start_ms: int,
        end_ms: int,
        interval: str = INTERVAL_1H,
        limit: int = config.MAX_KLINE_RECORDS_PER_REQUEST,
    ) -> pd.DataFrame:
        """Fetch a single page of OHLC candles."""
        params = {
            "category": category,
            "symbol": symbol,
            "interval": interval,
            "start": start_ms,
            "end": end_ms,
            "limit": limit,
        }

        payload = self.client.get("/v5/market/kline", params)
        rows = payload.get("result", {}).get("list", [])

        if not rows:
            return pd.DataFrame(columns=_COLUMNS)

        # Bybit kline rows: [start, open, high, low, close, volume, turnover]
        df = pd.DataFrame(
            rows,
            columns=["open_time", "open", "high", "low", "close", "volume", "turnover"],
        )
        df["symbol"] = symbol
        df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        return df[_COLUMNS].sort_values("open_time").reset_index(drop=True)

    def fetch_klines(
        self,
        symbol: str,
        category: str,
        start: datetime,
        end: Optional[datetime] = None,
        interval: str = INTERVAL_1H,
    ) -> pd.DataFrame:
        """
        Fetch candles between `start` and `end`, paginating backwards
        across multiple API calls as needed.
        """
        end = end or datetime.now(timezone.utc)
        start_ms = int(start.timestamp() * 1000)
        cursor_end_ms = int(end.timestamp() * 1000)
        start_ts = pd.Timestamp(start, tz="UTC") if start.tzinfo is None else pd.Timestamp(start)

        all_frames = []

        while True:
            df = self.fetch_window(symbol, category, start_ms, cursor_end_ms, interval)
            if df.empty:
                break

            all_frames.append(df)
            earliest = df["open_time"].min()

            if earliest <= start_ts:
                break

            cursor_end_ms = int(earliest.timestamp() * 1000) - 1
            time.sleep(0.2)

        if not all_frames:
            return pd.DataFrame(columns=_COLUMNS)

        result = pd.concat(all_frames, ignore_index=True)
        result = result.drop_duplicates(subset=["open_time"]).sort_values("open_time")
        result = result[result["open_time"] >= start_ts]
        return result.reset_index(drop=True)
