"""
High-level interface for retrieving market data: checks the local cache
first, fetches only what's missing from Bybit, and persists fresh data
back to the cache.

Downstream modules (the OU model, the backtest engine) should import
MarketDataService rather than talking to the fetchers or cache directly
-- this is the one seam where "where does the data come from" is
decided.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from funding_arb.data.cache import MarketDataCache
from funding_arb.data.funding_rate_fetcher import FundingRateFetcher
from funding_arb.data.price_fetcher import PriceFetcher


class MarketDataService:
    def __init__(
        self,
        cache: Optional[MarketDataCache] = None,
        funding_fetcher: Optional[FundingRateFetcher] = None,
        price_fetcher: Optional[PriceFetcher] = None,
    ) -> None:
        self.cache = cache or MarketDataCache()
        self.funding_fetcher = funding_fetcher or FundingRateFetcher()
        self.price_fetcher = price_fetcher or PriceFetcher()

    def get_funding_rates(
        self, symbol: str, start: datetime, end: Optional[datetime] = None
    ) -> pd.DataFrame:
        end = end or datetime.now(timezone.utc)
        start_ts = pd.Timestamp(start, tz="UTC") if start.tzinfo is None else pd.Timestamp(start)
        end_ts = pd.Timestamp(end, tz="UTC") if end.tzinfo is None else pd.Timestamp(end)

        cached = self.cache.get_funding_rates(symbol)
        if not cached.empty:
            window = cached[
                (cached["funding_time"] >= start_ts) & (cached["funding_time"] <= end_ts)
            ]
            # Only trust the cache if it actually reaches back to the
            # requested start -- otherwise we'd silently return a
            # truncated window instead of the full history asked for.
            if not window.empty and window["funding_time"].min() <= start_ts:
                return window.reset_index(drop=True)

        fresh = self.funding_fetcher.fetch_history(symbol, start, end)
        self.cache.upsert_funding_rates(fresh)
        return fresh

    def get_klines(
        self,
        symbol: str,
        category: str,
        start: datetime,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        end = end or datetime.now(timezone.utc)
        start_ts = pd.Timestamp(start, tz="UTC") if start.tzinfo is None else pd.Timestamp(start)
        end_ts = pd.Timestamp(end, tz="UTC") if end.tzinfo is None else pd.Timestamp(end)

        cached = self.cache.get_klines(symbol, category)
        if not cached.empty:
            window = cached[
                (cached["open_time"] >= start_ts) & (cached["open_time"] <= end_ts)
            ]
            if not window.empty and window["open_time"].min() <= start_ts:
                return window.reset_index(drop=True)

        fresh = self.price_fetcher.fetch_klines(symbol, category, start, end)
        self.cache.upsert_klines(fresh, category)
        return fresh
