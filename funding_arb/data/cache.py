"""
Lightweight SQLite cache for funding rate and price data, so repeated
backtests don't re-hit Bybit's API for data already on disk.

Uses only the standard library's sqlite3 module -- no extra dependency
for something this simple.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd

from funding_arb import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS funding_rates (
    symbol TEXT NOT NULL,
    funding_time TEXT NOT NULL,
    funding_rate REAL NOT NULL,
    PRIMARY KEY (symbol, funding_time)
);

CREATE TABLE IF NOT EXISTS klines (
    symbol TEXT NOT NULL,
    category TEXT NOT NULL,
    open_time TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    PRIMARY KEY (symbol, category, open_time)
);
"""


class MarketDataCache:
    """Read/write cache backed by a single local SQLite file."""

    def __init__(self, db_path: Path = config.CACHE_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- funding rates --------------------------------------------------

    def upsert_funding_rates(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        rows = [
            (row.symbol, row.funding_time.isoformat(), row.funding_rate)
            for row in df.itertuples(index=False)
        ]
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO funding_rates "
                "(symbol, funding_time, funding_rate) VALUES (?, ?, ?)",
                rows,
            )

    def get_funding_rates(self, symbol: str) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT symbol, funding_time, funding_rate FROM funding_rates "
                "WHERE symbol = ? ORDER BY funding_time",
                conn,
                params=(symbol,),
            )
        if not df.empty:
            df["funding_time"] = pd.to_datetime(df["funding_time"], utc=True)
        return df

    # -- klines -----------------------------------------------------------

    def upsert_klines(self, df: pd.DataFrame, category: str) -> None:
        if df.empty:
            return
        rows = [
            (
                row.symbol, category, row.open_time.isoformat(),
                row.open, row.high, row.low, row.close, row.volume,
            )
            for row in df.itertuples(index=False)
        ]
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO klines "
                "(symbol, category, open_time, open, high, low, close, volume) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def get_klines(self, symbol: str, category: str) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT symbol, open_time, open, high, low, close, volume "
                "FROM klines WHERE symbol = ? AND category = ? ORDER BY open_time",
                conn,
                params=(symbol, category),
            )
        if not df.empty:
            df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
        return df
