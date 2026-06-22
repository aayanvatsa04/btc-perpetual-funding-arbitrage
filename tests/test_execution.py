"""
Tests for the execution layer.

All tests mock the Bybit API -- no real network calls are made.
Covers: auth signing, order manager logic, position tracker,
and execution engine signal/state flow.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from funding_arb.execution.auth_client import BybitAuthClient
from funding_arb.execution.order_manager import OrderManager
from funding_arb.execution.paper_trader import PaperOrderManager
from funding_arb.execution.position_tracker import LivePosition, PositionTracker
from funding_arb.signal.signal_generator import PositionSide


# ---------------------------------------------------------------------------
# BybitAuthClient: signature and headers
# ---------------------------------------------------------------------------

class TestBybitAuthClient:
    def _client(self) -> BybitAuthClient:
        return BybitAuthClient(
            api_key="test_key",
            api_secret="test_secret",
            base_url="https://api-testnet.bybit.com",
        )

    def test_init_with_explicit_keys(self):
        client = self._client()
        assert client.api_key    == "test_key"
        assert client.api_secret == "test_secret"

    def test_raises_without_credentials(self):
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError, match="API key"):
                BybitAuthClient(api_key="", api_secret="")

    def test_timestamp_is_milliseconds(self):
        client = self._client()
        ts = client._timestamp()
        # Should be roughly current time in ms (13 digits)
        assert len(ts) == 13
        assert abs(int(ts) - int(time.time() * 1000)) < 5000

    def test_sign_returns_64_char_hex_string(self):
        client    = self._client()
        timestamp = "1700000000000"
        signature = client._sign(timestamp, "symbol=BTCUSDT")
        assert len(signature) == 64
        assert all(c in "0123456789abcdef" for c in signature)

    def test_sign_is_deterministic(self):
        client = self._client()
        ts     = "1700000000000"
        sig1   = client._sign(ts, "symbol=BTCUSDT")
        sig2   = client._sign(ts, "symbol=BTCUSDT")
        assert sig1 == sig2

    def test_sign_changes_with_different_payload(self):
        client = self._client()
        ts     = "1700000000000"
        sig1   = client._sign(ts, "symbol=BTCUSDT")
        sig2   = client._sign(ts, "symbol=ETHUSDT")
        assert sig1 != sig2

    def test_auth_headers_contain_required_fields(self):
        client  = self._client()
        headers = client._auth_headers("1700000000000", "abc123")
        assert "X-BAPI-API-KEY"     in headers
        assert "X-BAPI-TIMESTAMP"   in headers
        assert "X-BAPI-SIGN"        in headers
        assert "X-BAPI-RECV-WINDOW" in headers
        assert headers["X-BAPI-API-KEY"] == "test_key"

    def test_handle_raises_on_non_zero_ret_code(self):
        client = self._client()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "retCode": 10001, "retMsg": "params error"
        }
        mock_response.raise_for_status = MagicMock()
        with pytest.raises(RuntimeError, match="retCode=10001"):
            client._handle(mock_response, "/v5/order/create")

    def test_handle_returns_payload_on_success(self):
        client = self._client()
        payload = {"retCode": 0, "retMsg": "OK", "result": {"orderId": "abc"}}
        mock_response = MagicMock()
        mock_response.json.return_value = payload
        mock_response.raise_for_status = MagicMock()
        result = client._handle(mock_response, "/v5/order/create")
        assert result == payload


# ---------------------------------------------------------------------------
# OrderManager: quantity and price helpers
# ---------------------------------------------------------------------------

class TestOrderManager:
    def _manager(self) -> OrderManager:
        mock_client = MagicMock()
        return OrderManager(client=mock_client)

    def test_compute_qty_rounds_to_step(self):
        mgr = self._manager()
        qty = mgr.compute_qty(notional_usdt=1000.0, price=107_000.0)
        assert qty == pytest.approx(0.009)
        # Verify it's a valid multiple of the step (floating point safe)
        assert round(qty / 0.001) == pytest.approx(qty / 0.001, rel=1e-6)

    def test_compute_qty_minimum_is_one_step(self):
        mgr = self._manager()
        # Very expensive price → qty would be below minimum
        qty = mgr.compute_qty(notional_usdt=1.0, price=1_000_000.0)
        assert qty == pytest.approx(0.001)

    def test_compute_qty_scales_with_notional(self):
        mgr  = self._manager()
        qty1 = mgr.compute_qty(1000.0,  107_000.0)
        qty2 = mgr.compute_qty(2000.0,  107_000.0)
        assert qty2 == pytest.approx(qty1 * 2, abs=0.001)

    def test_get_mid_price_returns_midpoint(self):
        mock_client = MagicMock()
        mock_client.get.return_value = {
            "retCode": 0,
            "result": {"list": [{"bid1Price": "106990.0", "ask1Price": "107010.0"}]},
        }
        mgr = OrderManager(client=mock_client)
        mid = mgr.get_mid_price("BTCUSDT", "linear")
        assert mid == pytest.approx(107000.0)

    def test_place_postonly_returns_order_id(self):
        mock_client = MagicMock()
        mock_client.post.return_value = {
            "retCode": 0,
            "result": {"orderId": "order_abc123"},
        }
        mgr      = OrderManager(client=mock_client)
        order_id = mgr.place_postonly_limit("BTCUSDT", "linear", "Sell", 0.009, 107000.0)
        assert order_id == "order_abc123"

    def test_wait_for_fill_returns_fill_on_immediate_fill(self):
        mock_client = MagicMock()
        mock_client.get.return_value = {
            "retCode": 0,
            "result": {"list": [{
                "orderStatus": "Filled",
                "cumExecQty":  "0.009",
                "avgPrice":    "107000.0",
            }]},
        }
        mgr  = OrderManager(client=mock_client)
        fill = mgr.wait_for_fill("BTCUSDT", "linear", "order_abc", 0.009)
        assert fill is not None
        assert fill.qty       == pytest.approx(0.009)
        assert fill.avg_price == pytest.approx(107000.0)

    def test_wait_for_fill_returns_none_on_cancelled(self):
        mock_client = MagicMock()
        mock_client.get.return_value = {
            "retCode": 0,
            "result": {"list": [{
                "orderStatus": "Cancelled",
                "cumExecQty":  "0",
                "avgPrice":    "0",
            }]},
        }
        mgr  = OrderManager(client=mock_client)
        fill = mgr.wait_for_fill("BTCUSDT", "linear", "order_abc", 0.009)
        assert fill is None

    def test_cancel_order_calls_api(self):
        mock_client = MagicMock()
        mock_client.post.return_value = {"retCode": 0, "result": {}}
        mgr = OrderManager(client=mock_client)
        mgr.cancel_order("BTCUSDT", "linear", "order_abc")
        mock_client.post.assert_called_once_with(
            "/v5/order/cancel",
            {"category": "linear", "symbol": "BTCUSDT", "orderId": "order_abc"},
        )


# ---------------------------------------------------------------------------
# PositionTracker: state persistence and PnL
# ---------------------------------------------------------------------------

class TestPositionTracker:
    @pytest.fixture
    def tracker(self, tmp_path: Path) -> PositionTracker:
        return PositionTracker(
            state_file = tmp_path / "position_state.json",
            trade_log  = tmp_path / "live_trades.csv",
        )

    @pytest.fixture
    def open_position(self, tracker: PositionTracker) -> LivePosition:
        return tracker.open_position(
            side               = PositionSide.SHORT_PERP_LONG_SPOT,
            entry_perp_price   = 107_010.0,
            entry_spot_price   = 107_000.0,
            entry_z_score      = 1.8,
            entry_funding_rate = 0.0008,
            qty                = 0.009,
            perp_order_id      = "perp_001",
            spot_order_id      = "spot_001",
        )

    def test_open_creates_state_file(self, tracker, open_position, tmp_path):
        assert (tmp_path / "position_state.json").exists()

    def test_load_returns_none_when_flat(self, tracker):
        assert tracker.load() is None

    def test_load_returns_position_after_open(self, tracker, open_position):
        loaded = tracker.load()
        assert loaded is not None
        assert loaded.side == PositionSide.SHORT_PERP_LONG_SPOT.value
        assert loaded.entry_perp_price == pytest.approx(107_010.0)

    def test_clear_removes_state_file(self, tracker, open_position, tmp_path):
        tracker.clear()
        assert not (tmp_path / "position_state.json").exists()
        assert tracker.load() is None

    def test_update_funding_accumulates_correctly(self, tracker, open_position):
        notional = 1000.0
        rate     = 0.0008

        updated = tracker.update_funding(open_position, rate, notional)

        # SHORT_PERP: funding_pnl = +1 × rate × notional
        expected_payment = rate * notional
        assert updated.funding_pnl_usdt == pytest.approx(expected_payment)
        assert updated.periods_held     == 1

    def test_update_funding_negative_for_long_perp(self, tracker):
        # When LONG_PERP, positive rate means we PAY funding
        pos = tracker.open_position(
            side               = PositionSide.LONG_PERP_SHORT_SPOT,
            entry_perp_price   = 107_000.0,
            entry_spot_price   = 107_010.0,
            entry_z_score      = -1.8,
            entry_funding_rate = -0.0008,
            qty                = 0.009,
            perp_order_id      = "perp_002",
            spot_order_id      = "spot_002",
        )
        updated = tracker.update_funding(pos, funding_rate=0.0008, notional=1000.0)
        # LONG_PERP sign = -1: payment = -1 × 0.0008 × 1000 = -0.8 USDT
        assert updated.funding_pnl_usdt == pytest.approx(-0.8)

    def test_close_position_writes_to_trade_log(self, tracker, open_position, tmp_path):
        tracker.update_funding(open_position, 0.0008, 1000.0)

        loaded = tracker.load()
        tracker.close_position(
            position        = loaded,
            exit_perp_price = 107_000.0,
            exit_spot_price = 106_990.0,
            exit_z_score    = 0.3,
            exit_reason     = "Signal exit",
            fees_usdt       = 0.80,
            notional        = 1000.0,
        )

        log_path = tmp_path / "live_trades.csv"
        assert log_path.exists()
        content  = log_path.read_text()
        assert "Signal exit" in content
        assert "short_perp_long_spot" in content

    def test_close_position_clears_state(self, tracker, open_position):
        tracker.close_position(
            position        = open_position,
            exit_perp_price = 107_000.0,
            exit_spot_price = 107_000.0,
            exit_z_score    = 0.3,
            exit_reason     = "Test exit",
            fees_usdt       = 0.80,
            notional        = 1000.0,
        )
        assert tracker.load() is None

    def test_total_pnl_components_sum_correctly(self, tracker, open_position):
        # Accumulate 3 periods of funding
        pos = open_position
        for _ in range(3):
            pos = tracker.update_funding(pos, 0.0008, 1000.0)

        summary = tracker.close_position(
            position        = pos,
            exit_perp_price = 107_000.0,
            exit_spot_price = 107_000.0,
            exit_z_score    = 0.3,
            exit_reason     = "Test",
            fees_usdt       = 0.80,
            notional        = 1000.0,
        )

        expected = summary["funding_pnl_usdt"] + summary["price_pnl_usdt"] + summary["fees_usdt"]
        assert summary["total_pnl_usdt"] == pytest.approx(expected, abs=1e-4)


# ---------------------------------------------------------------------------
# PaperOrderManager
# ---------------------------------------------------------------------------

class TestPaperOrderManager:
    def _ticker_payload(self, bid: str, ask: str) -> dict:
        return {
            "retCode": 0,
            "result": {"list": [{"bid1Price": bid, "ask1Price": ask}]},
        }

    def test_get_mid_price_returns_midpoint(self):
        mock_client = MagicMock()
        mock_client.get.return_value = self._ticker_payload("106990.0", "107010.0")
        mgr = PaperOrderManager(client=mock_client)
        assert mgr.get_mid_price("BTCUSDT", "linear") == pytest.approx(107000.0)

    def test_compute_qty_same_as_order_manager(self):
        mgr = PaperOrderManager(client=MagicMock())
        assert mgr.compute_qty(1000.0, 107_000.0) == pytest.approx(0.009)

    def test_enter_position_returns_two_fills(self):
        mock_client = MagicMock()
        mock_client.get.return_value = self._ticker_payload("106990.0", "107010.0")
        mgr    = PaperOrderManager(client=mock_client)
        result = mgr.enter_position("BTCUSDT", 1000.0, "Sell", "Buy")

        assert result is not None
        perp_fill, spot_fill = result
        assert perp_fill.qty       == pytest.approx(0.009)
        assert perp_fill.avg_price == pytest.approx(107000.0)
        assert spot_fill.qty       == pytest.approx(0.009)

    def test_exit_position_returns_two_fills(self):
        mock_client = MagicMock()
        mock_client.get.return_value = self._ticker_payload("106990.0", "107010.0")
        mgr    = PaperOrderManager(client=mock_client)
        result = mgr.exit_position("BTCUSDT", 0.009, "Buy", "Sell")

        assert result is not None
        perp_fill, spot_fill = result
        assert perp_fill.qty == pytest.approx(0.009)

    def test_paper_order_ids_are_unique(self):
        mock_client = MagicMock()
        mock_client.get.return_value = self._ticker_payload("106990.0", "107010.0")
        mgr = PaperOrderManager(client=mock_client)

        r1 = mgr.enter_position("BTCUSDT", 1000.0, "Sell", "Buy")
        r2 = mgr.enter_position("BTCUSDT", 1000.0, "Sell", "Buy")

        ids = {r1[0].order_id, r1[1].order_id, r2[0].order_id, r2[1].order_id}
        assert len(ids) == 4   # all unique

    def test_paper_order_ids_start_with_paper(self):
        mock_client = MagicMock()
        mock_client.get.return_value = self._ticker_payload("106990.0", "107010.0")
        mgr  = PaperOrderManager(client=mock_client)
        fill, _ = mgr.enter_position("BTCUSDT", 1000.0, "Sell", "Buy")
        assert fill.order_id.startswith("PAPER_")

    def test_enter_calls_ticker_for_both_legs(self):
        mock_client = MagicMock()
        mock_client.get.return_value = self._ticker_payload("106990.0", "107010.0")
        mgr = PaperOrderManager(client=mock_client)
        mgr.enter_position("BTCUSDT", 1000.0, "Sell", "Buy")
        # Two ticker calls: one for perp (linear), one for spot
        assert mock_client.get.call_count == 2
