import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import load_elliptic_dataset, make_demo_elliptic_dataset
from src.realtime_btc_monitor import (
    EllipticMLStreamScorer,
    LiveBitcoinMempoolMonitor,
    load_btc_watchlist,
)


def export_jsonl_to_csv(jsonl_path: Path) -> Path | None:
    """Convert JSONL alert log into a flat CSV inside the same outputs folder."""
    if not jsonl_path.exists():
        return None
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return None
    df = pd.json_normalize(rows)
    for col in df.columns:
        df[col] = df[col].apply(lambda v: " | ".join(map(str, v)) if isinstance(v, list) else v)
    csv_path = jsonl_path.with_suffix(".csv")
    df.to_csv(csv_path, index=False)
    return csv_path


def main():
    parser = argparse.ArgumentParser(description="Real-Time & Time-Window Bitcoin AML Monitor")
    parser.add_argument(
        "--mode",
        choices=["live-mempool", "live-blocks", "live-addresses", "window", "ml-stream"],
        default="live-mempool",
    )
    parser.add_argument("--addresses", help="Comma-separated Bitcoin addresses for live-addresses mode")
    parser.add_argument("--alert-btc", type=float, default=1.0, help="High-value BTC threshold")
    parser.add_argument("--interval", type=int, default=15, help="Poll interval seconds")
    parser.add_argument("--cycles", type=int, default=None, help="Max poll cycles / stream batches")
    parser.add_argument("--demo-ml", action="store_true", help="Use synthetic Elliptic stream for ml-stream")
    parser.add_argument("--out-log", help="Optional custom JSONL output path inside outputs/")
    # Time-window arguments
    parser.add_argument("--date", help="Target date YYYY-MM-DD (defaults to today in local tz)")
    parser.add_argument("--start-time", default="17:00", help="Window start HH:MM (default: 17:00)")
    parser.add_argument("--end-time", default="18:00", help="Window end HH:MM (default: 18:00)")
    parser.add_argument("--tz-offset", type=int, default=3, help="Timezone offset from UTC (default: 3 for EAT)")
    parser.add_argument("--max-tx-per-block", type=int, default=100, help="Max TXs scanned per block (0 = all)")
    args = parser.parse_args()

    if args.mode == "window":
        local_tz = timezone(timedelta(hours=args.tz_offset))
        date_str = args.date or datetime.now(local_tz).strftime("%Y-%m-%d")
        start_local = datetime.strptime(f"{date_str} {args.start_time}", "%Y-%m-%d %H:%M").replace(tzinfo=local_tz)
        end_local = datetime.strptime(f"{date_str} {args.end_time}", "%Y-%m-%d %H:%M").replace(tzinfo=local_tz)

        tag = f"window_{date_str}_{args.start_time.replace(':', '')}_{args.end_time.replace(':', '')}"
        log_path = Path(args.out_log) if args.out_log else ROOT_DIR / "outputs" / "alerts" / f"{tag}_alerts.jsonl"
        # Reset log file for clean window replay
        if log_path.exists():
            log_path.unlink()

        watchlist = load_btc_watchlist(ROOT_DIR / "watchlists" / "btc_high_risk_addresses.json")
        monitor = LiveBitcoinMempoolMonitor(
            watchlist=watchlist,
            alert_btc_threshold=args.alert_btc,
            alert_log_path=log_path,
        )
        monitor.scan_time_window(
            start_dt_utc=start_local.astimezone(timezone.utc),
            end_dt_utc=end_local.astimezone(timezone.utc),
            tz_offset_hours=args.tz_offset,
            max_tx_per_block=args.max_tx_per_block,
        )
        csv_out = export_jsonl_to_csv(log_path)
        if csv_out:
            print(f"[+] Exported CSV: {csv_out}")
        print(f"[+] Saved JSONL : {log_path}")

    elif args.mode.startswith("live-"):
        default_log = ROOT_DIR / "outputs" / "alerts" / f"{args.mode.replace('-', '_')}_alerts.jsonl"
        log_path = Path(args.out_log) if args.out_log else default_log

        watchlist = load_btc_watchlist(ROOT_DIR / "watchlists" / "btc_high_risk_addresses.json")
        monitor = LiveBitcoinMempoolMonitor(
            watchlist=watchlist,
            alert_btc_threshold=args.alert_btc,
            alert_log_path=log_path,
        )
        source = args.mode.replace("live-", "")
        addr_list = [a.strip() for a in args.addresses.split(",")] if args.addresses else None
        monitor.run(
            source=source,
            addresses=addr_list,
            poll_interval_sec=args.interval,
            max_cycles=args.cycles,
        )
        csv_out = export_jsonl_to_csv(log_path)
        if csv_out:
            print(f"[+] Exported CSV: {csv_out}")

    else:
        default_log = ROOT_DIR / "outputs" / "alerts" / "ml_stream_alerts.jsonl"
        log_path = Path(args.out_log) if args.out_log else default_log

        scorer = EllipticMLStreamScorer(
            model_path=ROOT_DIR / "models" / "elliptic_calibrated_hgb.joblib",
            alert_log_path=log_path,
        )
        feat_path = ROOT_DIR / "data" / "raw" / "elliptic_txs_features.csv"
        cls_path = ROOT_DIR / "data" / "raw" / "elliptic_txs_classes.csv"
        if not args.demo_ml and feat_path.exists() and cls_path.exists():
            _, unknown_df = load_elliptic_dataset(feat_path, cls_path)
            stream_df = unknown_df
        else:
            stream_df = make_demo_elliptic_dataset(n_rows=1000, seed=77)

        scorer.stream_dataframe(
            df=stream_df,
            batch_size=100,
            interval_sec=1.0,
            max_batches=args.cycles or 5,
        )
        csv_out = export_jsonl_to_csv(log_path)
        if csv_out:
            print(f"[+] Exported CSV: {csv_out}")


if __name__ == "__main__":
    main()
