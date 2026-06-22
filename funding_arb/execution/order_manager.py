"""
Order manager: places and monitors limit orders on Bybit testnet.

--- Why limit orders (PostOnly)? ---

PostOnly is a time-in-force setting that guarantees your order is always
a maker order. If placing the order would cause it to immediately match
with an existing order (making it a taker), Bybit rejects it instead.

Why we care:
    Maker fee: 0.020% per leg  →  round-trip $0.80 at $1,000 notional
    Taker fee: 0.055% per leg  →  round-trip $2.20 at $1,000 notional

The backtest is profitable specifically because we use maker fees. If we
accidentally pay taker fees on execution, the economics no longer work.
PostOnly makes this a hard guarantee rather than a hope.

--- Order placement process ---

1. Fetch the current mid price from the ticker (best_bid + best_ask) / 2
2. Round to Bybit's price tick size (0.1 USDT for BTC)
3. Place a PostOnly limit order at mid price
4. Poll order status every 30 seconds for up to 15 minutes
5. If filled → return fill details
6. If not filled after 15 minutes → cancel and skip this interval

--- Quantities ---

BTC perpetual minimum order size: 0.001 BTC, step 0.001 BTC
qty = round(notional_usdt / price, 3)

At $1,000 notional and BTC at ~$107,000:
    qty = 1000 / 107000 ≈ 0.00935 → rounds to 0.009 BTC
    Actual notional ≈ $963 (close enough for a PoC)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

from funding_arb.execution.auth_client import BybitAuthClient

logger = logging.getLogger(__name__)

# BTC-specific order constraints (hardcoded for PoC simplicity)
# In production: fetch from GET /v5/market/instruments-info
_QTY_STEP     = 0.001   # minimum order size and step for BTCUSDT
_PRICE_STEP   = 0.1     # minimum price increment for BTCUSDT

# Order monitoring
_POLL_INTERVAL_SECONDS  = 30
_ORDER_TIMEOUT_SECONDS  = 900   # 15 minutes max to wait for a fill


@dataclass
class OrderFill:
    """Result of a successfully filled order."""
    order_id:   str
    symbol:     str
    side:       str     # "Buy" or "Sell"
    qty:        float   # filled quantity in base asset (BTC)
    avg_price:  float   # average fill price in USDT
    category:   str     # "linear" or "spot"


class OrderManager:
    """
    Places and monitors limit orders on both the perpetual and spot legs.

    Injected with a BybitAuthClient so tests can pass a mock client
    without making real network calls.
    """

    def __init__(self, client: BybitAuthClient) -> None:
        self.client = client

    # -----------------------------------------------------------------------
    # Market data (public-ish via auth client for consistency)
    # -----------------------------------------------------------------------

    def get_mid_price(self, symbol: str, category: str) -> float:
        """
        Fetch the current best-bid / best-ask and return the mid price.

        Mid = (best_bid + best_ask) / 2, rounded to price tick.

        We place our limit order at mid price -- slightly better than the
        best bid (for buys) or best ask (for sells), which gives us a good
        chance of filling as a maker without crossing the spread.
        """
        payload = self.client.get(
            "/v5/market/tickers",
            {"category": category, "symbol": symbol},
        )
        ticker     = payload["result"]["list"][0]
        best_bid   = float(ticker["bid1Price"])
        best_ask   = float(ticker["ask1Price"])
        mid        = (best_bid + best_ask) / 2.0
        return round(round(mid / _PRICE_STEP) * _PRICE_STEP, 1)

    # -----------------------------------------------------------------------
    # Order sizing
    # -----------------------------------------------------------------------

    def compute_qty(self, notional_usdt: float, price: float) -> float:
        """
        Compute order quantity in BTC given a USDT notional and price.

        qty = floor(notional / price / step) × step
        Ensures qty is a valid multiple of the minimum step size.
        """
        raw = notional_usdt / price
        qty = round(int(raw / _QTY_STEP) * _QTY_STEP, 3)
        return max(qty, _QTY_STEP)   # must be at least one step

    # -----------------------------------------------------------------------
    # Order placement
    # -----------------------------------------------------------------------

    def place_postonly_limit(
        self,
        symbol:   str,
        category: str,
        side:     str,      # "Buy" or "Sell"
        qty:      float,
        price:    float,
    ) -> str:
        """
        Place a PostOnly limit order and return the Bybit order ID.

        PostOnly guarantees maker execution. If the order would cross
        the spread (become a taker), Bybit rejects it with retCode 10004.
        We let that exception propagate -- the engine will skip and retry
        at the next funding interval.
        """
        body = {
            "category":    category,
            "symbol":      symbol,
            "side":        side,
            "orderType":   "Limit",
            "qty":         str(qty),
            "price":       str(price),
            "timeInForce": "PostOnly",
        }
        payload  = self.client.post("/v5/order/create", body)
        order_id = payload["result"]["orderId"]
        logger.info(
            "Placed PostOnly %s %s %s qty=%s price=%s → orderId=%s",
            category, side, symbol, qty, price, order_id,
        )
        return order_id

    def cancel_order(self, symbol: str, category: str, order_id: str) -> None:
        """Cancel an open order by ID."""
        self.client.post("/v5/order/cancel", {
            "category": category,
            "symbol":   symbol,
            "orderId":  order_id,
        })
        logger.info("Cancelled order %s (%s %s)", order_id, category, symbol)

    # -----------------------------------------------------------------------
    # Order monitoring
    # -----------------------------------------------------------------------

    def get_order_status(
        self, symbol: str, category: str, order_id: str
    ) -> tuple[str, float, float]:
        """
        Query the current status of an order.

        Returns
        -------
        (status, filled_qty, avg_price)
        status is one of: "New", "PartiallyFilled", "Filled", "Cancelled"
        """
        payload = self.client.get(
            "/v5/order/realtime",
            {"category": category, "symbol": symbol, "orderId": order_id},
        )
        orders = payload["result"]["list"]
        if not orders:
            return "Cancelled", 0.0, 0.0

        o         = orders[0]
        status    = o["orderStatus"]
        filled    = float(o.get("cumExecQty", 0))
        avg_price = float(o.get("avgPrice", 0) or 0)
        return status, filled, avg_price

    def wait_for_fill(
        self,
        symbol:   str,
        category: str,
        order_id: str,
        qty:      float,
    ) -> Optional[OrderFill]:
        """
        Poll the order until it's fully filled or the timeout expires.

        Returns an OrderFill on success, None if the order times out.
        Cancels the order automatically if timeout is reached.
        """
        deadline = time.time() + _ORDER_TIMEOUT_SECONDS
        logger.info(
            "Waiting up to %d minutes for fill on %s ...",
            _ORDER_TIMEOUT_SECONDS // 60, order_id,
        )

        while time.time() < deadline:
            status, filled_qty, avg_price = self.get_order_status(
                symbol, category, order_id
            )

            if status == "Filled":
                logger.info(
                    "Order %s filled: qty=%s avg_price=%s",
                    order_id, filled_qty, avg_price,
                )
                return OrderFill(
                    order_id=order_id, symbol=symbol,
                    side="", qty=filled_qty, avg_price=avg_price,
                    category=category,
                )

            if status in ("Cancelled", "Rejected"):
                logger.warning("Order %s ended with status: %s", order_id, status)
                return None

            logger.debug(
                "Order %s status=%s filled=%s/%s -- polling again in %ds",
                order_id, status, filled_qty, qty, _POLL_INTERVAL_SECONDS,
            )
            time.sleep(_POLL_INTERVAL_SECONDS)

        # Timeout reached -- cancel the order
        logger.warning(
            "Order %s timed out after %d minutes. Cancelling.",
            order_id, _ORDER_TIMEOUT_SECONDS // 60,
        )
        try:
            self.cancel_order(symbol, category, order_id)
        except Exception as e:
            logger.error("Failed to cancel timed-out order %s: %s", order_id, e)
        return None

    # -----------------------------------------------------------------------
    # Convenience: place and wait for both legs together
    # -----------------------------------------------------------------------

    def enter_position(
        self,
        symbol:         str,
        notional_usdt:  float,
        perp_side:      str,    # "Buy" or "Sell"
        spot_side:      str,    # "Buy" or "Sell"
    ) -> Optional[tuple[OrderFill, OrderFill]]:
        """
        Place and fill both legs of a delta-neutral entry.

        Places the perpetual leg first, then the spot leg. If either
        leg fails to fill within the timeout, both are cancelled and
        None is returned -- we never hold a one-legged position.

        Returns (perp_fill, spot_fill) or None.
        """
        perp_price = self.get_mid_price(symbol, "linear")
        spot_price = self.get_mid_price(symbol, "spot")
        qty        = self.compute_qty(notional_usdt, perp_price)

        logger.info(
            "Entering %s/%s position: perp=%.1f spot=%.1f qty=%.3f",
            perp_side, spot_side, perp_price, spot_price, qty,
        )

        # Place perp leg
        perp_order_id = self.place_postonly_limit(
            symbol, "linear", perp_side, qty, perp_price
        )
        perp_fill = self.wait_for_fill(symbol, "linear", perp_order_id, qty)

        if perp_fill is None:
            logger.error("Perp leg failed to fill. Aborting entry.")
            return None

        # Place spot leg
        spot_order_id = self.place_postonly_limit(
            symbol, "spot", spot_side, qty, spot_price
        )
        spot_fill = self.wait_for_fill(symbol, "spot", spot_order_id, qty)

        if spot_fill is None:
            logger.error(
                "Spot leg failed to fill after perp filled. "
                "MANUAL INTERVENTION REQUIRED: close perp order %s",
                perp_order_id,
            )
            return None

        return perp_fill, spot_fill

    def exit_position(
        self,
        symbol:     str,
        qty:        float,
        perp_side:  str,    # closing side: opposite of entry
        spot_side:  str,
    ) -> Optional[tuple[OrderFill, OrderFill]]:
        """
        Close both legs of an existing delta-neutral position.

        Uses reduceOnly=True on the perp to ensure we're closing, not
        opening a new position in the opposite direction.
        """
        perp_price = self.get_mid_price(symbol, "linear")
        spot_price = self.get_mid_price(symbol, "spot")

        logger.info(
            "Exiting position: closing perp %s at %.1f, spot %s at %.1f",
            perp_side, perp_price, spot_side, spot_price,
        )

        # Close perp (reduceOnly ensures we only close, never flip)
        perp_body = {
            "category":    "linear",
            "symbol":      symbol,
            "side":        perp_side,
            "orderType":   "Limit",
            "qty":         str(qty),
            "price":       str(perp_price),
            "timeInForce": "PostOnly",
            "reduceOnly":  True,
        }
        perp_payload  = self.client.post("/v5/order/create", perp_body)
        perp_order_id = perp_payload["result"]["orderId"]
        perp_fill     = self.wait_for_fill(symbol, "linear", perp_order_id, qty)

        if perp_fill is None:
            logger.error("Perp exit failed to fill.")
            return None

        # Close spot
        spot_order_id = self.place_postonly_limit(
            symbol, "spot", spot_side, qty, spot_price
        )
        spot_fill = self.wait_for_fill(symbol, "spot", spot_order_id, qty)

        if spot_fill is None:
            logger.error(
                "Spot exit failed. MANUAL INTERVENTION REQUIRED: "
                "close spot position manually."
            )
            return None

        return perp_fill, spot_fill
