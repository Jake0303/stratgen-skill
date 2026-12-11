"""Tests for free historical market data fetchers (Yahoo Finance, Stooq, Binance) & MCP resource."""

import io
import json
from pathlib import Path
from unittest.mock import patch

from stratgen_skill.mcp_server import StratGenMcpServer
from stratgen_skill.router import StratGenRouter


class _FakeHttpResponse:
    def __init__(self, body: bytes):
        self._buf = io.BytesIO(body)

    def read(self, *args, **kwargs):
        return self._buf.read(*args, **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_fetch_yahoo_stooq_and_binance_data(tmp_path: Path):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")

    # 1. Yahoo Finance v8 JSON fallback (NQ -> NQ=F)
    yahoo_payload = json.dumps(
        {
            "chart": {
                "result": [
                    {
                        "timestamp": [1704153600, 1704240000, 1704326400],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [16800.0, 16900.0, 16850.0],
                                    "high": [16950.0, 16980.0, 17020.0],
                                    "low": [16750.0, 16820.0, 16800.0],
                                    "close": [16900.0, 16850.0, 17000.0],
                                    "volume": [100000, 110000, 120000],
                                }
                            ]
                        },
                    }
                ]
            }
        }
    ).encode("utf-8")

    with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(yahoo_payload)):
        res_y = router.dispatch("fetch_yahoo_data", {"symbol": "NQ", "timeframe": "Daily", "start_date": "2024-01-01"})
    assert res_y["status"] == "success"
    assert res_y["remote_ticker"] == "NQ=F"
    assert res_y["bars"] == 3
    assert res_y["synthetic"] is False
    assert Path(res_y["stored_path"]).exists()

    # 2. Stooq Daily CSV (SPY -> spy.us)
    stooq_csv = b"Date,Open,High,Low,Close,Volume\n2024-01-02,472.1,475.0,470.5,474.2,50000000\n2024-01-03,473.0,474.5,468.2,469.5,55000000\n"
    with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(stooq_csv)):
        res_s = router.dispatch("fetch_stooq_data", {"symbol": "SPY"})
    assert res_s["status"] == "success"
    assert res_s["remote_ticker"] == "spy.us"
    assert res_s["bars"] == 2

    # 3. Binance Vision Crypto Klines (BTCUSD -> BTCUSDT)
    binance_json = json.dumps(
        [
            [1704067200000, "42000.0", "43000.0", "41800.0", "42800.0", "1500.5"],
            [1704153600000, "42800.0", "45000.0", "42500.0", "44900.0", "2200.0"],
        ]
    ).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(binance_json)):
        res_b = router.dispatch("fetch_binance_crypto_data", {"symbol": "BTCUSD", "timeframe": "1h", "limit": 100})
    assert res_b["status"] == "success"
    assert res_b["remote_ticker"] == "BTCUSDT"
    assert res_b["timeframe"] == "1h"
    assert res_b["bars"] == 2

    # 4. MCP resource `stratgen://data/sources` returns all 6 Free/BYO sources and Cloud Pro moat
    server = StratGenMcpServer(router=router, profile="all")
    r_resp = server.handle_jsonrpc({"jsonrpc": "2.0", "id": 10, "method": "resources/read", "params": {"uri": "stratgen://data/sources"}})
    data_doc = json.loads(r_resp["result"]["contents"][0]["text"])
    assert len(data_doc["free_local_sources"]) == 6
    assert "Tensor v2" in data_doc["cloud_pro_moat"]["name"]


def test_fetch_alpaca_and_databento_byo_keys(tmp_path: Path, monkeypatch):
    router = StratGenRouter(workspace_dir=tmp_path, mode="local")

    # Missing credentials return clean error messages
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    assert router.dispatch("fetch_alpaca_data", {"symbol": "SPY"})["status"] == "error"
    assert router.dispatch("fetch_databento_data", {"symbol": "NQ"})["status"] == "error"

    # 1. Alpaca 1m Nasdaq/NYSE stock fetch with env vars
    monkeypatch.setenv("APCA_API_KEY_ID", "PK_TEST_123")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "SK_TEST_456")
    alpaca_json = json.dumps(
        {
            "bars": [
                {"t": "2024-01-02T14:30:00Z", "o": 472.1, "h": 472.5, "l": 471.9, "c": 472.4, "v": 150000},
                {"t": "2024-01-02T14:31:00Z", "o": 472.4, "h": 472.9, "l": 472.2, "c": 472.8, "v": 120000},
            ],
            "next_page_token": None,
        }
    ).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(alpaca_json)):
        res_a = router.dispatch("fetch_alpaca_data", {"symbol": "SPY", "timeframe": "1m", "start_date": "2024-01-02"})
    assert res_a["status"] == "success"
    assert res_a["symbol"] == "SPY"
    assert res_a["timeframe"] == "1m"
    assert res_a["bars"] == 2
    assert Path(res_a["stored_path"]).exists()

    # 2. Databento 1m continuous CME futures fetch (NQ -> NQ.c.0) via stdlib CSV fallback
    import sys

    monkeypatch.setitem(sys.modules, "databento", None)
    monkeypatch.setenv("DATABENTO_API_KEY", "db-test-key-789")
    db_csv = (
        b"ts_event,open,high,low,close,volume\n"
        b"2024-01-02T14:30:00Z,16800.25,16815.50,16795.00,16810.00,4500\n"
        b"2024-01-02T14:31:00Z,16810.00,16825.00,16805.25,16820.75,3800\n"
    )
    with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(db_csv)):
        res_db = router.dispatch("fetch_databento_data", {"symbol": "NQ", "timeframe": "1m", "start_date": "2024-01-02"})
    assert res_db["status"] == "success"
    assert res_db["remote_ticker"] == "NQ.c.0"
    assert res_db["timeframe"] == "1m"
    assert res_db["bars"] == 2
    assert Path(res_db["stored_path"]).exists()
