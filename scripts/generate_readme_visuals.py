import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import make_demo_elliptic_dataset, temporal_train_test_split
from src.model import build_calibrated_model, evaluate_alert_budgets
from src.visualizer import save_model_diagnostics_plot


def generate_ml_visual(docs_dir: Path) -> None:
    df = make_demo_elliptic_dataset(n_rows=5000, seed=42)
    X_train, y_train, X_test, y_test, _ = temporal_train_test_split(df, split_step=34)
    model = build_calibrated_model()
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    budget_df = evaluate_alert_budgets(y_test, y_prob)
    save_model_diagnostics_plot(y_test, y_prob, budget_df, docs_dir / "model_diagnostics.png")
    print(f"[+] Saved {docs_dir / 'model_diagnostics.png'}")


def _load_window_alerts() -> list[dict]:
    alerts_dir = ROOT_DIR / "outputs" / "alerts"
    candidates = sorted(alerts_dir.glob("window_*.jsonl"))
    if not candidates:
        candidates = sorted(alerts_dir.glob("*.jsonl"))
    if not candidates:
        return []
    rows = []
    with candidates[-1].open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def generate_window_analysis_visual(alerts: list[dict], docs_dir: Path) -> None:
    if not alerts:
        print("[!] No alert JSONL found; skipping btc_window_analysis.png")
        return

    rule_counts = Counter()
    for a in alerts:
        for r in a.get("reasons", []):
            rule_name = r.split("(")[0]
            rule_counts[rule_name] += 1

    df = pd.DataFrame(alerts)
    df["total_btc_safe"] = df["total_btc"].clip(lower=1e-4)
    df["block_label"] = df["block_height"].fillna("Mempool").astype(str)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Panel 1: Rule Trigger Distribution
    rules = [k for k, _ in rule_counts.most_common()][::-1]
    counts = [rule_counts[k] for k in rules]
    axes[0].barh(rules, counts, color="#2563eb", alpha=0.9)
    axes[0].set_title("AML Rule Triggers (17:00–18:00 EAT Window)")
    axes[0].set_xlabel("Alert Count")
    axes[0].grid(axis="x", alpha=0.3)
    for i, v in enumerate(counts):
        axes[0].text(v + 0.5, i, str(v), va="center", fontsize=9)

    # Panel 2: Value (BTC) vs Fee Rate (sat/vB) by Block Height
    palette = ["#10b981", "#f59e0b", "#ef4444", "#6366f1"]
    for idx, (blk, grp) in enumerate(df.groupby("block_label")):
        axes[1].scatter(
            grp["fee_rate_sat_vb"],
            grp["total_btc_safe"],
            label=f"Block {blk} ({len(grp)} alerts)",
            color=palette[idx % len(palette)],
            alpha=0.8,
            edgecolors="black",
            linewidths=0.4,
            s=55,
        )
    axes[1].set_yscale("log")
    axes[1].set_title("Flagged BTC Volume vs. Fee Urgency (Log Scale)")
    axes[1].set_xlabel("Fee Rate (sat/vB)")
    axes[1].set_ylabel("Total Output Value (BTC, log scale)")
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    out_path = docs_dir / "btc_window_analysis.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[+] Saved {out_path}")


def generate_utxo_flow_graph(alerts: list[dict], docs_dir: Path) -> None:
    # Pick top High-Value and top Peel-Chain alerts with non-empty inputs/outputs
    candidates = [a for a in alerts if a.get("sample_inputs") and a.get("sample_outputs")]
    if not candidates:
        print("[!] No alerts with input/output addresses found; skipping utxo_flow_graph.png")
        return

    peel_txs = [a for a in candidates if any("PEEL_CHAIN" in r for r in a.get("reasons", []))]
    high_txs = [a for a in candidates if any("HIGH_VALUE" in r for r in a.get("reasons", []))]
    selected = []
    if high_txs:
        selected.append(sorted(high_txs, key=lambda x: x["total_btc"], reverse=True)[0])
    if peel_txs:
        for p in peel_txs:
            if p["txid"] not in {s["txid"] for s in selected}:
                selected.append(p)
                break
    if not selected:
        selected = candidates[:2]

    fig, ax = plt.subplots(figsize=(14, 6.2))
    g = nx.DiGraph()
    pos = {}
    node_colors = []
    labels = {}

    y_cursor = 0.0
    for alert in selected:
        tx_node = f"TX:{alert['txid'][:8]}..."
        rules_short = ", ".join(r.split("(")[0] for r in alert["reasons"][:2])
        g.add_node(tx_node)
        labels[tx_node] = f"{tx_node}\n{alert['total_btc']:.2f} BTC\n[{rules_short}]"

        ins = alert["sample_inputs"][:3]
        outs = alert["sample_outputs"][:3]
        span = max(len(ins), len(outs), 1)
        center_y = y_cursor - (span - 1) * 0.55

        pos[tx_node] = (1.0, center_y)

        for i, addr in enumerate(ins):
            in_id = f"IN_{alert['txid'][:4]}_{addr[:8]}"
            g.add_node(in_id)
            g.add_edge(in_id, tx_node)
            pos[in_id] = (0.0, y_cursor - i * 1.1)
            labels[in_id] = f"IN: {addr[:10]}..."

        for j, addr in enumerate(outs):
            out_id = f"OUT_{alert['txid'][:4]}_{addr[:8]}"
            g.add_node(out_id)
            g.add_edge(tx_node, out_id)
            pos[out_id] = (2.0, y_cursor - j * 1.1)
            labels[out_id] = f"OUT: {addr[:10]}..."

        y_cursor -= span * 1.35 + 0.8

    for n in g.nodes():
        if n.startswith("TX:"):
            node_colors.append("#ef4444")
        elif n.startswith("IN_"):
            node_colors.append("#3b82f6")
        else:
            node_colors.append("#10b981")

    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#64748b", arrows=True, arrowsize=18, width=1.8)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=node_colors, node_size=1900, edgecolors="#0f172a", linewidths=1.2)
    nx.draw_networkx_labels(
        g,
        pos,
        labels=labels,
        ax=ax,
        font_size=8.5,
        font_weight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.92),
    )

    ax.set_title("UTXO Flow Graph — Sample Flagged Transactions (17:00–18:00 EAT Window)", fontsize=12, fontweight="bold")
    ax.set_xlim(-0.45, 2.45)
    ax.axis("off")

    plt.tight_layout()
    out_path = docs_dir / "utxo_flow_graph.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[+] Saved {out_path}")


def main():
    docs_dir = ROOT_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    generate_ml_visual(docs_dir)
    alerts = _load_window_alerts()
    generate_window_analysis_visual(alerts, docs_dir)
    generate_utxo_flow_graph(alerts, docs_dir)


if __name__ == "__main__":
    main()
