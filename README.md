cat << 'EOF' > README.md
# Elliptic Bitcoin ML Risk Scorer & Real-Time BTC Monitor

A two-layer **Bitcoin On-Chain AML & Forensics** toolkit combining calibrated graph machine learning with live Bitcoin Mainnet transaction surveillance:

1. **Calibrated Elliptic ML Risk Scorer:** Zero-leakage temporal validation (steps `1–34` train, `35–49` out-of-time test) using an isotonically calibrated `HistGradientBoostingClassifier`, fixed compliance alert budgets (`1%–5%`), and explainable `STR_ESCALATION` / `EDD_REVIEW` reason codes across `LOCAL_TX` and `1HOP_GRAPH` features.
2. **Live & Time-Window Bitcoin Mainnet Monitor:** Real-time Mempool, Block, Watchlist (OFAC SDN), and historical time-window scanner via the Mempool.space API—detecting Peel Chains, Fan-Out Smurfing, UTXO Consolidation Sweeps, High-Value BTC transfers, and High-Fee Urgency.

---

## Sample Visuals & Forensic Findings

### 1. Calibrated ML Risk Model Diagnostics *(Out-of-Time Steps 35–49)*
Evaluates Precision-Recall performance (`0.9735 PR-AUC` in demo mode, `0.9964 ROC-AUC`, `0.0191 Brier Score`), isotonic probability calibration reliability, and precision/recall trade-offs across `1%–5%` compliance alert budgets.

![Elliptic ML Model Diagnostics](docs/model_diagnostics.png)

### 2. Time-Window Bitcoin Surveillance *(17:00–18:00 EAT / 14:00–15:00 UTC)*
Scanning Blocks **`982315`, `982316`, and `982317`** (`300` transactions sampled) surfaced **`76` AML alerts** totaling **`22,427.39 BTC`**, isolating peel-chain change patterns (`>=85%` change output), large-value movements (up to `44.60+ BTC`), and urgent high-fee sweeps (`sat/vB`).

![Bitcoin Time-Window Analysis](docs/btc_window_analysis.png)

### 3. UTXO Transaction Flow Link Diagram *(Flagged Window Cases)*
Layered UTXO link reconstruction (`Input Addresses` -> `Flagged Transaction` -> `Output Addresses`) generated from live Mempool.space transaction data for investigator case files.

![UTXO Flow Graph](docs/utxo_flow_graph.png)

---

## Repository Structure
- `src/` — Data loader, calibrated ML model, z-score explainer, diagnostics visualizer, and live/window Mempool.space & ML stream monitors
- `scripts/` — CLI runners (`train_and_score.py`, `run_btc_monitor.py`, `run_all_monitors.sh`, `generate_readme_visuals.py`)
- `watchlists/` — Public OFAC-sanctioned Bitcoin address watchlist (`btc_high_risk_addresses.json`)
- `docs/` — Curated sample diagnostic and UTXO graph visuals
- `tests/` — Unit tests for zero-leakage temporal splits, calibration, and UTXO AML heuristics

---

## Quick Start
```bash
pip install -r requirements.txt
python -m pytest -v
python scripts/train_and_score.py --demo --alert-rate 0.03
bash scripts/run_all_monitors.sh
python scripts/run_btc_monitor.py --mode window --date 2026-12-30 --start-time 17:00 --end-time 18:00 --tz-offset 3 --alert-btc 2.0
python scripts/generate_readme_visuals.py