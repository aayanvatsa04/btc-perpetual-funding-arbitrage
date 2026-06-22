"""
Configuration constants for the funding rate arbitrage data layer.
"""

from pathlib import Path

# Bybit REST API base URLs. Funding rate and kline history are identical
# on mainnet and testnet (both mirror real market data) -- only order
# execution differs between the two. We fetch history from mainnet for
# a cleaner, fully-populated dataset, and reserve testnet for the
# execution layer later.
BYBIT_MAINNET_URL = "https://api.bybit.com"
BYBIT_TESTNET_URL = "https://api-testnet.bybit.com"

# Default trading universe for the PoC. BTCUSDT is the most liquid perp
# on Bybit and has the tightest perp/spot basis, which keeps the
# delta-neutral hedge cheap to maintain.
DEFAULT_SYMBOL = "BTCUSDT"

# Bybit settles funding every 8 hours for most USDT perpetuals.
FUNDING_INTERVAL_HOURS = 8

# Local on-disk cache so repeated backtests don't refetch the same
# history from Bybit on every run.
CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"
CACHE_DB_PATH = CACHE_DIR / "market_data.sqlite3"

# Bybit returns at most 200 funding-rate records per request.
MAX_FUNDING_RECORDS_PER_REQUEST = 200

# Bybit returns at most 1000 kline records per request.
MAX_KLINE_RECORDS_PER_REQUEST = 1000

# Network resilience settings.
REQUEST_TIMEOUT_SECONDS = 10
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 1.5
