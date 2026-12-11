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

    # 4. MCP resource `stratgen://data/sources` returns both Free sources and Cloud Pro moat
    server = StratGenMcpServer(router=router, profile="all")
    r_resp = server.handle_jsonrpc({"jsonrpc": "2.0", "id": 10, "method": "resources/read", "params": {"uri": "stratgen://data/sources"}})
    data_doc = json.loads(r_resp["result"]["contents"][0]["text"])
    assert len(data_doc["free_local_sources"]) == 4
    assert "Tensor v2" in data_doc["cloud_pro_moat"]["name"]
