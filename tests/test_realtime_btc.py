import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.realtime_btc_monitor import LiveBitcoinMempoolMonitor


def test_btc_peel_chain_and_watchlist_detection(tmp_path):
    bad_addr = "12QtD5BFwRsdNsAZY76UVE1xyCGNTojH9h"
    monitor = LiveBitcoinMempoolMonitor(
        watchlist={bad_addr: {"tag": "OFAC_Test", "risk_level": "CRITICAL"}},
        alert_btc_threshold=5.0,
        alert_log_path=tmp_path / "btc_alerts.jsonl",
    )

    sample_tx = {
        "txid": "abcd1234",
        "fee": 50000,
        "weight": 900,  # vsize = 225 -> ~222 sat/vB
        "vin": [{"prevout": {"scriptpubkey_address": bad_addr}}],
        "vout": [
            {"scriptpubkey_address": "bc1qchange000", "value": 900_000_000},  # 9.0 BTC (90%)
            {"scriptpubkey_address": "bc1qdest000", "value": 100_000_000},    # 1.0 BTC (10%)
        ],
        "status": {"confirmed": False},
    }

    alert = monitor.evaluate_transaction(sample_tx)
    assert alert is not None
    assert "WATCHLIST_HIT_INPUT:OFAC_Test" in alert["reasons"]
    assert "HIGH_VALUE_BTC(>=5.0 BTC)" in alert["reasons"]
    assert any("PEEL_CHAIN_CANDIDATE" in r for r in alert["reasons"])
    assert any("HIGH_FEE_URGENCY" in r for r in alert["reasons"])
