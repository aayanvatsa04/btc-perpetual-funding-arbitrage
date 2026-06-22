"""Tests for BybitHTTPClient retry, backoff, and error-handling behaviour."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from funding_arb.data.http_client import BybitHTTPClient


def _mock_response(json_payload: dict) -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = json_payload
    return mock_resp


class TestBybitHTTPClient:
    def test_get_success_returns_payload(self):
        client = BybitHTTPClient()
        success_payload = {"retCode": 0, "retMsg": "OK", "result": {"list": []}}

        with patch.object(client.session, "get", return_value=_mock_response(success_payload)):
            result = client.get("/v5/market/funding/history", {"symbol": "BTCUSDT"})

        assert result == success_payload

    def test_get_raises_on_api_error_code(self):
        client = BybitHTTPClient()
        error_payload = {"retCode": 10001, "retMsg": "params error", "result": {}}

        with patch.object(client.session, "get", return_value=_mock_response(error_payload)):
            with patch("funding_arb.data.http_client.time.sleep"):
                with pytest.raises(ConnectionError):
                    client.get("/v5/market/funding/history", {"symbol": "BTCUSDT"})

    def test_get_retries_then_succeeds(self):
        client = BybitHTTPClient()
        success_payload = {"retCode": 0, "retMsg": "OK", "result": {"list": []}}
        responses = [requests.ConnectionError("network blip"), _mock_response(success_payload)]

        with patch.object(client.session, "get", side_effect=responses):
            with patch("funding_arb.data.http_client.time.sleep"):
                result = client.get("/v5/market/funding/history", {"symbol": "BTCUSDT"})

        assert result == success_payload

    def test_get_raises_after_exhausting_retries(self):
        client = BybitHTTPClient()

        with patch.object(client.session, "get", side_effect=requests.ConnectionError("down")):
            with patch("funding_arb.data.http_client.time.sleep"):
                with pytest.raises(ConnectionError):
                    client.get("/v5/market/funding/history", {"symbol": "BTCUSDT"})
