"""
Paper order manager: simulates trade execution using real live Bybit
market data without placing any actual orders.

--- What "paper trading" means here ---

At the moment a signal fires, we fetch the real current mid price from
Bybit's public API (no authentication needed -- same endpoint as the
data layer uses for klines). We record a simulated fill at that price,
assign it a paper order ID, and return it to the engine.

The engine then uses these fills exactly as it would real fills:
  - Position state is saved to position_state.json
  - Funding payments are accumulated at each real settlement
  - Trade PnL is computed from real entry/exit prices
  - Every closed trade is appended to live_trades.csv

The result is a trade log with:
  - Real timestamps (when the signal actually fired)
  - Real prices (what you'd actually have paid at that moment)
  - Real funding rates (what the exchange actually settled)

The only thing that's simulated is the exchange interaction itself.
For a low-frequency carry strategy trading $1,000 of the most liquid
perp in the world, fill assumption is essentially lossless.

--- Why no API keys are needed ---

We use BybitHTTPClient from the data layer, which talks to Bybit's
public unauthenticated endpoints. The ticker endpoint:
    GET /v5/market/tickers?category=linear&symbol=BTCUSDT
...is publicly accessible from anywhere (no geo-restriction for
read-only market data -- only trading is restricted in Singapore).
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

from funding_arb.data.http_client import BybitHTTPClient
from funding_arb.execution.order_manager import OrderFill

logger = logging.getLogger(__name__)

# Shared with OrderManager -- BTC-specific precision constants
_QTY_STEP   = 0.001   # minimum BTC order size and step
_PRICE_STEP = 0.1     # minimum price increment for BTCUSDT


class PaperOrderManager:
    """
    Drop-in replacement for OrderManager that simulates fills at real prices.

    Has exactly the same public interface as OrderManager so the engine
    doesn't know or care which one it's using. This is the dependency
    injection pattern in action -- the engine depends on the interface,
    not the implementation.

    No BybitAuthClient or API keys required.
    """

    def __init__(self, client: Optional[BybitHTTPClient] = None) -> None:
        self.client  = client or BybitHTTPClient()
        self._counter = 0   # monotonically increasing fill counter

    # -----------------------------------------------------------------------
    # Paper order ID generator
    # -----------------------------------------------------------------------

    def _next_order_id(self) -> str:
        """
        Generate a unique paper order ID.
        Format: PAPER_<unix_ms>_<counter>
        Makes it immediately obvious in logs and CSV that these are paper fills.
        """
        self._counter += 1
        return f"PAPER_{int(time.time() * 1000)}_{self._counter}"

    # -----------------------------------------------------------------------
    # Price fetching (real data, public API)
    # -----------------------------------------------------------------------

    def get_mid_price(self, symbol: str, category: str) -> float:
        """
        Fetch real current mid price from Bybit's public ticker endpoint.

        Mid = (best_bid + best_ask) / 2, rounded to price tick.
        This is the price we assume a paper fill executes at.
        """
        payload = self.client.get(
            "/v5/market/tickers",
            {"category": category, "symbol": symbol},
        )
        ticker    = payload["result"]["list"][0]
        best_bid  = float(ticker["bid1Price"])
        best_ask  = float(ticker["ask1Price"])
        mid       = (best_bid + best_ask) / 2.0
        return round(round(mid / _PRICE_STEP) * _PRICE_STEP, 1)

    # -----------------------------------------------------------------------
    # Quantity sizing (identical to OrderManager)
    # -----------------------------------------------------------------------

    def compute_qty(self, notional_usdt: float, price: float) -> float:
        """BTC quantity for a given USDT notional at current price."""
        raw = notional_usdt / price
        qty = round(int(raw / _QTY_STEP) * _QTY_STEP, 3)
        return max(qty, _QTY_STEP)

    # -----------------------------------------------------------------------
    # Simulated execution
    # -----------------------------------------------------------------------

    def enter_position(
        self,
        symbol:        str,
        notional_usdt: float,
        perp_side:     str,   # "Buy" or "Sell"
        spot_side:     str,
    ) -> Optional[Tuple[OrderFill, OrderFill]]:
        """
        Simulate entry fills at real current mid prices.

        Fetches live bid/ask from Bybit, computes mid, returns two
        OrderFill objects as if both legs filled instantly at that price.
        """
        perp_price = self.get_mid_price(symbol, "linear")
        spot_price = self.get_mid_price(symbol, "spot")
        qty        = self.compute_qty(notional_usdt, perp_price)

        logger.info(
            "[PAPER] Entry simulated: perp %s %.3f @ %.1f  |  spot %s %.3f @ %.1f",
            perp_side, qty, perp_price,
            spot_side, qty, spot_price,
        )

        perp_fill = OrderFill(
            order_id  = self._next_order_id(),
            symbol    = symbol,
            side      = perp_side,
            qty       = qty,
            avg_price = perp_price,
            category  = "linear",
        )
        spot_fill = OrderFill(
            order_id  = self._next_order_id(),
            symbol    = symbol,
            side      = spot_side,
            qty       = qty,
            avg_price = spot_price,
            category  = "spot",
        )
        return perp_fill, spot_fill

    def exit_position(
        self,
        symbol:    str,
        qty:       float,
        perp_side: str,
        spot_side: str,
    ) -> Optional[Tuple[OrderFill, OrderFill]]:
        """
        Simulate exit fills at real current mid prices.
        """
        perp_price = self.get_mid_price(symbol, "linear")
        spot_price = self.get_mid_price(symbol, "spot")

        logger.info(
            "[PAPER] Exit simulated: perp %s %.3f @ %.1f  |  spot %s %.3f @ %.1f",
            perp_side, qty, perp_price,
            spot_side, qty, spot_price,
        )

        perp_fill = OrderFill(
            order_id  = self._next_order_id(),
            symbol    = symbol,
            side      = perp_side,
            qty       = qty,
            avg_price = perp_price,
            category  = "linear",
        )
        spot_fill = OrderFill(
            order_id  = self._next_order_id(),
            symbol    = symbol,
            side      = spot_side,
            qty       = qty,
            avg_price = spot_price,
            category  = "spot",
        )
        return perp_fill, spot_fill
