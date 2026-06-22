"""
Authenticated HTTP client for Bybit's private REST API endpoints.

The public API (funding rate history, klines) needs no authentication --
that's handled by BybitHTTPClient in the data layer. This client handles
the private endpoints: placing orders, checking positions, querying balances.

--- How Bybit authentication works ---

Every private API request must be signed with your API secret using
HMAC-SHA256. The signature proves to Bybit that the request came from
you and hasn't been tampered with.

The string you sign is:
    timestamp + api_key + recv_window + payload

Where payload is:
    - For GET requests: the URL query string (e.g. "symbol=BTCUSDT&category=linear")
    - For POST requests: the JSON request body as a compact string

The timestamp is milliseconds since Unix epoch. recv_window is how long
(in milliseconds) the request is valid for -- we use 5000 (5 seconds).
If Bybit receives the request more than 5 seconds after the timestamp,
it's rejected as potentially replayed.

--- API keys ---

Keys are loaded from a .env file (never hardcoded). The .env file is
gitignored so you never accidentally commit your credentials.

Create a file called .env in the project root with:
    BYBIT_TESTNET_API_KEY=your_key_here
    BYBIT_TESTNET_API_SECRET=your_secret_here

Generate testnet keys at: https://testnet.bybit.com → Account → API Management
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import time
from typing import Optional
from urllib.parse import urlencode

import requests

from funding_arb import config

logger = logging.getLogger(__name__)

_RECV_WINDOW = "5000"


class BybitAuthClient:
    """
    Authenticated client for Bybit's private v5 REST API endpoints.

    Handles HMAC-SHA256 request signing and injects the required
    authentication headers on every request.

    Parameters
    ----------
    api_key    : Bybit API key (from .env or passed directly in tests)
    api_secret : Bybit API secret (from .env or passed directly in tests)
    base_url   : defaults to testnet; override for mainnet
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        base_url: str = config.BYBIT_TESTNET_URL,
    ) -> None:
        self.api_key    = api_key    or os.environ.get("BYBIT_TESTNET_API_KEY", "")
        self.api_secret = api_secret or os.environ.get("BYBIT_TESTNET_API_SECRET", "")
        self.base_url   = base_url
        self.session    = requests.Session()

        if not self.api_key or not self.api_secret:
            raise ValueError(
                "Bybit API key and secret are required. "
                "Set BYBIT_TESTNET_API_KEY and BYBIT_TESTNET_API_SECRET in your .env file."
            )

    # -----------------------------------------------------------------------
    # Signature helpers
    # -----------------------------------------------------------------------

    def _timestamp(self) -> str:
        """Current time in milliseconds since Unix epoch, as a string."""
        return str(int(time.time() * 1000))

    def _sign(self, timestamp: str, payload: str) -> str:
        """
        Compute HMAC-SHA256 signature for a Bybit v5 API request.

        sign_str = timestamp + api_key + recv_window + payload
        signature = HMAC-SHA256(api_secret, sign_str)
        """
        sign_str  = timestamp + self.api_key + _RECV_WINDOW + payload
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            sign_str.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return signature

    def _auth_headers(self, timestamp: str, signature: str) -> dict:
        return {
            "X-BAPI-API-KEY":      self.api_key,
            "X-BAPI-TIMESTAMP":    timestamp,
            "X-BAPI-SIGN":         signature,
            "X-BAPI-RECV-WINDOW":  _RECV_WINDOW,
        }

    # -----------------------------------------------------------------------
    # HTTP methods
    # -----------------------------------------------------------------------

    def get(self, path: str, params: dict) -> dict:
        """
        Authenticated GET request.

        For GET, the payload to sign is the URL-encoded query string.
        """
        query_str = urlencode(params)
        timestamp = self._timestamp()
        signature = self._sign(timestamp, query_str)
        headers   = self._auth_headers(timestamp, signature)

        url      = f"{self.base_url}{path}"
        response = self.session.get(
            url, params=params, headers=headers,
            timeout=config.REQUEST_TIMEOUT_SECONDS,
        )
        return self._handle(response, path)

    def post(self, path: str, body: dict) -> dict:
        """
        Authenticated POST request.

        For POST, the payload to sign is the compact JSON body string.
        Compact means no spaces after separators:
            {"symbol":"BTCUSDT"} not {"symbol": "BTCUSDT"}
        """
        body_str  = json.dumps(body, separators=(",", ":"))
        timestamp = self._timestamp()
        signature = self._sign(timestamp, body_str)
        headers   = {
            **self._auth_headers(timestamp, signature),
            "Content-Type": "application/json",
        }

        url      = f"{self.base_url}{path}"
        response = self.session.post(
            url, data=body_str, headers=headers,
            timeout=config.REQUEST_TIMEOUT_SECONDS,
        )
        return self._handle(response, path)

    def _handle(self, response: requests.Response, path: str) -> dict:
        """
        Parse and validate the Bybit response envelope.

        Bybit always returns HTTP 200 -- the actual success/failure is
        encoded in the retCode field of the JSON body.
        retCode 0 means success; anything else is an error.
        """
        response.raise_for_status()
        payload = response.json()

        if payload.get("retCode") != 0:
            raise RuntimeError(
                f"Bybit API error on {path}: "
                f"retCode={payload.get('retCode')}, "
                f"retMsg={payload.get('retMsg')}"
            )

        return payload
