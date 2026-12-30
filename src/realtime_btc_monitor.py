import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Set

import joblib
import pandas as pd
import requests

from src.explainer import generate_str_edd_queue

MEMPOOL_API_BASE = "https://mempool.space/api"


def load_btc_watchlist(watchlist_path: str | Path) -> Dict[str, dict]:
    """Load Bitcoin watchlist preserving Base58 case while normalizing Bech32 (bc1) to lowercase."""
    path = Path(watchlist_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    normalized = {}
    for addr, meta in raw.items():
        key = addr.lower() if addr.lower().startswith("bc1") else addr
        normalized[key] = meta
    return normalized


class LiveBitcoinMempoolMonitor:
    """Real-time & Time-Window Bitcoin Mainnet monitor using Mempool.space REST API."""

    def __init__(
        self,
        watchlist: Dict[str, dict] | None = None,
        alert_btc_threshold: float = 5.0,
        high_fee_sat_vb: float = 50.0,
        fan_out_threshold: int = 10,
        consolidation_threshold: int = 10,
        alert_log_path: str | Path = "outputs/alerts/btc_realtime_alerts.jsonl",
        rate_limit_sec: float = 0.25,
    ):
        self.watchlist = watchlist or {}
        self.alert_btc_threshold = alert_btc_threshold
        self.high_fee_sat_vb = high_fee_sat_vb
        self.fan_out_threshold = fan_out_threshold
        self.consolidation_threshold = consolidation_threshold
        self.alert_log_path = Path(alert_log_path)
        self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.rate_limit_sec = rate_limit_sec

        self.seen_txids: Set[str] = set()
        self.last_tip_hash: str | None = None

    def _get_json(self, endpoint: str):
        time.sleep(self.rate_limit_sec)
        resp = requests.get(f"{MEMPOOL_API_BASE}{endpoint}", timeout=20)
        resp.raise_for_status()
        return resp.json()

    def _get_text(self, endpoint: str) -> str:
        time.sleep(self.rate_limit_sec)
        resp = requests.get(f"{MEMPOOL_API_BASE}{endpoint}", timeout=20)
        resp.raise_for_status()
        return resp.text.strip()

    @staticmethod
    def _norm_addr(addr: str | None) -> str:
        if not addr:
            return ""
        return addr.lower() if addr.lower().startswith("bc1") else addr

    def evaluate_transaction(self, tx: dict, tz_offset_hours: int = 3) -> dict | None:
        """Analyze a full Bitcoin transaction dict for AML/UTXO structural & watchlist alerts."""
        txid = tx.get("txid", "")
        vin = tx.get("vin") or []
        vout = tx.get("vout") or []

        if any(inp.get("is_coinbase") for inp in vin):
            return None

        input_addrs = []
        for inp in vin:
            addr = self._norm_addr((inp.get("prevout") or {}).get("scriptpubkey_address"))
            if addr:
                input_addrs.append(addr)

        output_addrs = []
        output_values_btc = []
        for out in vout:
            val_btc = int(out.get("value", 0)) / 1e8
            output_values_btc.append(val_btc)
            addr = self._norm_addr(out.get("scriptpubkey_address"))
            if addr:
                output_addrs.append(addr)

        total_btc = round(sum(output_values_btc), 6)
        fee_sats = int(tx.get("fee", 0))
        vsize = tx.get("vsize") or (tx.get("weight", 0) / 4.0) or tx.get("size", 1)
        fee_rate = round(fee_sats / max(float(vsize), 1.0), 2)

        reasons: List[str] = []

        for addr in set(input_addrs):
            if addr in self.watchlist:
                reasons.append(f"WATCHLIST_HIT_INPUT:{self.watchlist[addr].get('tag', addr)}")
        for addr in set(output_addrs):
            if addr in self.watchlist:
                reasons.append(f"WATCHLIST_HIT_OUTPUT:{self.watchlist[addr].get('tag', addr)}")

        if total_btc >= self.alert_btc_threshold:
            reasons.append(f"HIGH_VALUE_BTC(>={self.alert_btc_threshold} BTC)")

        unique_outputs = len(set(output_addrs))
        if unique_outputs >= self.fan_out_threshold:
            reasons.append(f"FAN_OUT_SMURFING({unique_outputs}_OUTPUTS)")

        if len(vin) >= self.consolidation_threshold and len(vout) <= 2:
            reasons.append(f"CONSOLIDATION_SWEEP({len(vin)}_IN->{len(vout)}_OUT)")

        if 1 <= len(vin) <= 2 and len(output_values_btc) == 2 and total_btc >= 0.05:
            max_ratio = max(output_values_btc) / max(total_btc, 1e-9)
            if max_ratio >= 0.85:
                reasons.append(f"PEEL_CHAIN_CANDIDATE({max_ratio * 100:.1f}%_CHANGE)")

        if fee_rate >= self.high_fee_sat_vb and total_btc >= 0.1:
            reasons.append(f"HIGH_FEE_URGENCY({fee_rate}_sat/vB)")

        if not reasons:
            return None

        status = tx.get("status") or {}
        block_time = status.get("block_time")
        local_tz = timezone(timedelta(hours=tz_offset_hours))
        if block_time:
            dt_utc = datetime.fromtimestamp(int(block_time), tz=timezone.utc)
            ts_utc = dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
            ts_local = dt_utc.astimezone(local_tz).strftime(f"%Y-%m-%d %H:%M:%S UTC+{tz_offset_hours}")
        else:
            dt_utc = datetime.now(timezone.utc)
            ts_utc = dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC (MEMPOOL)")
            ts_local = dt_utc.astimezone(local_tz).strftime(f"%Y-%m-%d %H:%M:%S UTC+{tz_offset_hours} (MEMPOOL)")

        return {
            "timestamp_utc": ts_utc,
            "timestamp_local": ts_local,
            "txid": txid,
            "confirmed": bool(status.get("confirmed", False)),
            "block_height": status.get("block_height"),
            "inputs_count": len(vin),
            "outputs_count": len(vout),
            "total_btc": total_btc,
            "fee_rate_sat_vb": fee_rate,
            "sample_inputs": list(dict.fromkeys(input_addrs))[:3],
            "sample_outputs": list(dict.fromkeys(output_addrs))[:3],
            "reasons": reasons,
        }

    def _emit_alert(self, alert: dict) -> None:
        status_label = f"Block {alert['block_height']}" if alert["confirmed"] else "UNCONFIRMED MEMPOOL"
        print(
            f"\n[BTC ALERT] {alert['timestamp_local']} ({alert['timestamp_utc']}) | {status_label} | "
            f"{alert['total_btc']} BTC | {alert['inputs_count']} in -> {alert['outputs_count']} out ({alert['fee_rate_sat_vb']} sat/vB)\n"
            f"            Rules: {', '.join(alert['reasons'])}\n"
            f"            TX   : https://mempool.space/tx/{alert['txid']}"
        )
        with self.alert_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(alert) + "\n")

    def find_blocks_in_window(self, start_ts: int, end_ts: int) -> List[dict]:
        """Locate all Bitcoin blocks whose timestamp falls within [start_ts, end_ts]."""
        tip_height = int(self._get_text("/blocks/tip/height"))
        try:
            near_end = self._get_json(f"/v1/mining/blocks/timestamp/{end_ts}")
            cursor_height = min(tip_height, int(near_end["height"]) + 3)
        except Exception:
            cursor_height = tip_height

        matched_blocks: List[dict] = []
        visited_heights: Set[int] = set()

        while cursor_height >= 0:
            batch = self._get_json(f"/blocks/{cursor_height}")
            if not batch:
                break

            reached_before_window = False
            for blk in batch:
                h = int(blk["height"])
                if h in visited_heights:
                    continue
                visited_heights.add(h)

                blk_ts = int(blk["timestamp"])
                if start_ts <= blk_ts <= end_ts:
                    matched_blocks.append(blk)
                elif blk_ts < start_ts:
                    reached_before_window = True

            if reached_before_window:
                break

            min_height = min(int(b["height"]) for b in batch)
            if min_height == 0:
                break
            cursor_height = min_height - 1

        matched_blocks.sort(key=lambda b: int(b["height"]))
        return matched_blocks

    def scan_time_window(
        self,
        start_dt_utc: datetime,
        end_dt_utc: datetime,
        tz_offset_hours: int = 3,
        max_tx_per_block: int = 100,
    ) -> dict:
        """Scan Bitcoin blocks mined inside a specific time window and emit AML alerts."""
        start_ts = int(start_dt_utc.timestamp())
        end_ts = int(end_dt_utc.timestamp())
        local_tz = timezone(timedelta(hours=tz_offset_hours))

        print(
            f"[*] Scanning Bitcoin Window: "
            f"{start_dt_utc.astimezone(local_tz).strftime('%Y-%m-%d %H:%M')} -> "
            f"{end_dt_utc.astimezone(local_tz).strftime('%H:%M')} (UTC+{tz_offset_hours}) | "
            f"[{start_dt_utc.strftime('%H:%M')} -> {end_dt_utc.strftime('%H:%M UTC')}]"
        )

        blocks = self.find_blocks_in_window(start_ts, end_ts)
        print(f"[*] Found {len(blocks)} block(s) mined inside window.")

        total_txs_scanned = 0
        total_alerts = 0
        total_flagged_btc = 0.0

        for blk in blocks:
            blk_hash = blk["id"]
            blk_height = int(blk["height"])
            blk_ts = int(blk["timestamp"])
            blk_tx_count = int(blk.get("tx_count", 0))
            blk_local_str = datetime.fromtimestamp(blk_ts, tz=timezone.utc).astimezone(local_tz).strftime("%H:%M:%S")
            limit = blk_tx_count if max_tx_per_block <= 0 else min(blk_tx_count, max_tx_per_block)

            print(f"[*] Block {blk_height} ({blk_local_str} UTC+{tz_offset_hours}) — scanning {limit}/{blk_tx_count} TXs...")

            scanned_in_blk = 0
            start_idx = 0
            while scanned_in_blk < limit:
                page = self._get_json(f"/block/{blk_hash}/txs/{start_idx}")
                if not page:
                    break
                for tx in page:
                    if scanned_in_blk >= limit:
                        break
                    scanned_in_blk += 1
                    total_txs_scanned += 1

                    # /block/:hash/txs/:idx omits status, so attach block confirmation metadata
                    if "status" not in tx:
                        tx["status"] = {
                            "confirmed": True,
                            "block_height": blk_height,
                            "block_time": blk_ts,
                        }

                    txid = tx.get("txid")
                    if not txid or txid in self.seen_txids:
                        continue
                    self.seen_txids.add(txid)

                    alert = self.evaluate_transaction(tx, tz_offset_hours=tz_offset_hours)
                    if alert:
                        self._emit_alert(alert)
                        total_alerts += 1
                        total_flagged_btc += alert["total_btc"]

                if len(page) < 25:
                    break
                start_idx += 25

        summary = {
            "blocks_in_window": len(blocks),
            "block_heights": [int(b["height"]) for b in blocks],
            "txs_scanned": total_txs_scanned,
            "alerts_triggered": total_alerts,
            "flagged_btc_volume": round(total_flagged_btc, 6),
        }
        print(f"\n[+] Window Scan Summary: {json.dumps(summary)}")
        return summary

    def poll_mempool_once(self, max_enrich: int = 5) -> int:
        recent = self._get_json("/mempool/recent")
        triggered = 0
        enriched = 0
        recent_sorted = sorted(recent, key=lambda x: x.get("value", 0), reverse=True)
        for item in recent_sorted:
            txid = item.get("txid")
            if not txid or txid in self.seen_txids:
                continue
            self.seen_txids.add(txid)
            if enriched >= max_enrich:
                continue
            enriched += 1
            full_tx = self._get_json(f"/tx/{txid}")
            alert = self.evaluate_transaction(full_tx)
            if alert:
                self._emit_alert(alert)
                triggered += 1
        return triggered

    def poll_blocks_once(self) -> int:
        tip_hash = self._get_text("/blocks/tip/hash")
        if tip_hash == self.last_tip_hash:
            return 0
        self.last_tip_hash = tip_hash

        txs = self._get_json(f"/block/{tip_hash}/txs")
        print(f"[*] Screening Bitcoin block {tip_hash[:16]}... ({len(txs)} TXs in first page)")
        triggered = 0
        for tx in txs:
            txid = tx.get("txid")
            if not txid or txid in self.seen_txids:
                continue
            self.seen_txids.add(txid)
            alert = self.evaluate_transaction(tx)
            if alert:
                self._emit_alert(alert)
                triggered += 1
        return triggered

    def poll_addresses_once(self, addresses: List[str]) -> int:
        triggered = 0
        for addr in addresses:
            txs = self._get_json(f"/address/{addr}/txs")
            for tx in txs[:10]:
                txid = tx.get("txid")
                if not txid or txid in self.seen_txids:
                    continue
                self.seen_txids.add(txid)
                alert = self.evaluate_transaction(tx)
                if alert:
                    self._emit_alert(alert)
                    triggered += 1
        return triggered

    def run(
        self,
        source: str = "mempool",
        addresses: List[str] | None = None,
        poll_interval_sec: int = 15,
        max_cycles: int | None = None,
    ) -> None:
        print(f"[*] Live Bitcoin Monitor Started (Source: {source.upper()} via mempool.space)")
        print(f"[*] Threshold: >={self.alert_btc_threshold} BTC | Output: {self.alert_log_path}")

        cycle = 0
        try:
            while max_cycles is None or cycle < max_cycles:
                cycle += 1
                if source == "mempool":
                    count = self.poll_mempool_once()
                elif source == "blocks":
                    count = self.poll_blocks_once()
                elif source == "addresses":
                    targets = addresses or list(self.watchlist.keys())
                    count = self.poll_addresses_once(targets)
                else:
                    raise ValueError(f"Unsupported live source: {source}")

                now_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                print(f"[{now_str}] Cycle {cycle} complete — {count} alert(s) triggered.")
                if max_cycles is None or cycle < max_cycles:
                    time.sleep(poll_interval_sec)
        except KeyboardInterrupt:
            print("\n[*] Live Bitcoin Monitor stopped cleanly.")


class EllipticMLStreamScorer:
    """Real-time micro-batch ML scoring stream using the trained calibrated Elliptic HGB model."""

    def __init__(
        self,
        model_path: str | Path = "models/elliptic_calibrated_hgb.joblib",
        alert_log_path: str | Path = "outputs/alerts/ml_stream_alerts.jsonl",
    ):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found at {path}. Run: python scripts/train_and_score.py --demo"
            )
        self.model = joblib.load(path)
        self.alert_log_path = Path(alert_log_path)
        self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)

    def stream_dataframe(
        self,
        df: pd.DataFrame,
        batch_size: int = 100,
        interval_sec: float = 1.0,
        max_batches: int | None = 5,
    ) -> None:
        feature_cols = [c for c in df.columns if c.startswith(("local_", "agg_"))]
        means = df[feature_cols].mean()
        stds = df[feature_cols].std().replace(0, 1.0).fillna(1.0)

        print(f"[*] Elliptic ML Stream Scorer Started (Batch Size: {batch_size} | Output: {self.alert_log_path})")
        batch_idx = 0
        try:
            for start in range(0, len(df), batch_size):
                batch_idx += 1
                if max_batches is not None and batch_idx > max_batches:
                    break

                batch = df.iloc[start : start + batch_size]
                X_batch = batch[feature_cols]
                meta_batch = batch[["txId", "time_step"]]
                probs = self.model.predict_proba(X_batch)[:, 1]

                queue = generate_str_edd_queue(
                    meta_df=meta_batch,
                    X_test=X_batch,
                    y_prob=probs,
                    licit_means=means,
                    licit_stds=stds,
                    edd_alert_rate=0.05,
                    str_alert_rate=0.02,
                )

                now_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                print(f"\n[{now_str}] Stream Batch {batch_idx}: Scored {len(batch)} TXs -> {len(queue)} alert(s)")
                for _, row in queue.head(5).iterrows():
                    rec = {
                        "timestamp_utc": now_str,
                        "batch": int(batch_idx),
                        "txId": int(row["txId"]),
                        "time_step": int(row["time_step"]),
                        "illicit_prob": float(row["illicit_prob"]),
                        "routing_tier": str(row["routing_tier"]),
                        "reason_codes": str(row["reason_codes"]),
                    }
                    print(
                        f"  [{rec['routing_tier']}] txId={rec['txId']} | step={rec['time_step']} | "
                        f"prob={rec['illicit_prob']} | {rec['reason_codes']}"
                    )
                    with self.alert_log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")

                if max_batches is None or batch_idx < max_batches:
                    time.sleep(interval_sec)
        except KeyboardInterrupt:
            print("\n[*] ML Stream Scorer stopped cleanly.")
