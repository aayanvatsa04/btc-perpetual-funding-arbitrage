"""
Thin HTTP client wrapping Bybit's public REST API with retry logic.

Shared by FundingRateFetcher and PriceFetcher so retry/backoff and
error-handling behaviour lives in exactly one place, rather than being
duplicated across every fetcher.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import requests

from funding_arb import config

logger = logging.getLogger(__name__)


class BybitHTTPClient:
    """Minimal GET-only client for Bybit's public (unauthenticated) endpoints.

    No API key is required for these endpoints -- funding rate history
    and kline data are public market data, not account data.
    """

    def __init__(self, base_url: str = config.BYBIT_MAINNET_URL) -> None:
        self.base_url = base_url
        self.session = requests.Session()

    def get(self, path: str, params: dict) -> dict:
        """
        Issue a GET request with retry + exponential backoff, and raise
        if Bybit's response envelope signals an error (retCode != 0).

        Bybit always returns HTTP 200 even for application-level errors,
        so a non-zero retCode is the real failure signal -- not the
        status code.
        """
        endpoint = f"{self.base_url}{path}"
        last_error: Optional[Exception] = None

        for attempt in range(1, config.MAX_RETRIES + 1):
            try:
                response = self.session.get(
                    endpoint, params=params, timeout=config.REQUEST_TIMEOUT_SECONDS
                )
                response.raise_for_status()
                payload = response.json()

                if payload.get("retCode") != 0:
                    raise RuntimeError(
                        f"Bybit API error {payload.get('retCode')}: "
                        f"{payload.get('retMsg')}"
                    )
                return payload

            except (requests.RequestException, RuntimeError) as exc:
                last_error = exc
                logger.warning(
                    "GET %s attempt %d/%d failed: %s",
                    path, attempt, config.MAX_RETRIES, exc,
                )
                if attempt < config.MAX_RETRIES:
                    time.sleep(config.RETRY_BACKOFF_SECONDS * attempt)

        raise ConnectionError(
            f"Failed GET {path} after {config.MAX_RETRIES} attempts"
        ) from last_error
