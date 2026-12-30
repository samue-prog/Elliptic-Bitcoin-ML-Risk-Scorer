#!/usr/bin/env bash
set -euo pipefail

mkdir -p outputs/alerts
LOG_FILE="outputs/alerts/combined_monitor_run.log"

{
  echo "============================================================"
  echo " Elliptic & Live Bitcoin Real-Time Monitoring Suite"
  echo " Started: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  echo "============================================================"

  if [ ! -f "models/elliptic_calibrated_hgb.joblib" ]; then
    echo ""
    echo "[0/3] Trained model missing -> running demo training pipeline first..."
    python scripts/train_and_score.py --demo --alert-rate 0.03
  fi

  echo ""
  echo "[1/3] Running Live Bitcoin Blocks Monitor (--alert-btc 2.0, 1 cycle)..."
  python scripts/run_btc_monitor.py --mode live-blocks --alert-btc 2.0 --cycles 1

  echo ""
  echo "[2/3] Running Live Bitcoin Watchlist Address Monitor (--alert-btc 0.01, 1 cycle)..."
  python scripts/run_btc_monitor.py --mode live-addresses --alert-btc 0.01 --cycles 1

  echo ""
  echo "[3/3] Running Elliptic Calibrated ML Stream Scorer (3 batches)..."
  python scripts/run_btc_monitor.py --mode ml-stream --demo-ml --cycles 3

  echo ""
  echo "============================================================"
  echo " Completed! Generated files inside outputs/:"
  ls -lh outputs/ outputs/alerts/
  echo "============================================================"
} | tee "$LOG_FILE"
