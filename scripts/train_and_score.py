import argparse
import json
import sys
from pathlib import Path
import joblib

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import (
    load_elliptic_dataset,
    make_demo_elliptic_dataset,
    temporal_train_test_split,
)
from src.explainer import compute_licit_baseline, generate_str_edd_queue
from src.model import build_calibrated_model, evaluate_alert_budgets, evaluate_model


def main():
    parser = argparse.ArgumentParser(description="Train & Score Elliptic Bitcoin AML Risk Model")
    parser.add_argument("--features", default="data/raw/elliptic_txs_features.csv")
    parser.add_argument("--classes", default="data/raw/elliptic_txs_classes.csv")
    parser.add_argument("--split-step", type=int, default=34, help="Temporal split cutoff (default: 34)")
    parser.add_argument("--alert-rate", type=float, default=0.03, help="EDD alert budget (default: 0.03)")
    parser.add_argument("--demo", action="store_true", help="Run using synthetic Elliptic-shaped data")
    args = parser.parse_args()

    if args.demo:
        print("[*] Running in DEMO mode (synthetic Elliptic-shaped graph)...")
        labeled_df = make_demo_elliptic_dataset(n_rows=5000)
    else:
        feat_path = ROOT_DIR / args.features
        cls_path = ROOT_DIR / args.classes
        if not feat_path.exists() or not cls_path.exists():
            raise FileNotFoundError(
                "Elliptic CSVs not found in data/raw/. Download from Kaggle (ellipticco/elliptic-data-set) "
                "or pass --demo to test the pipeline."
            )
        print("[*] Loading Elliptic Bitcoin dataset...")
        labeled_df, _ = load_elliptic_dataset(feat_path, cls_path)

    X_train, y_train, X_test, y_test, meta_test = temporal_train_test_split(
        labeled_df, split_step=args.split_step
    )

    print(f"[*] Training calibrated model (Train={len(X_train)}, Out-of-time Test={len(X_test)})...")
    model = build_calibrated_model()
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_model(y_test, y_prob)
    budget_df = evaluate_alert_budgets(y_test, y_prob)

    print("\n=== Out-of-Time Evaluation (Steps 35–49) ===")
    print(json.dumps(metrics, indent=2))
    print("\n=== Compliance Alert-Budget Operating Points ===")
    print(budget_df.to_string(index=False))

    licit_means, licit_stds = compute_licit_baseline(X_train, y_train)
    queue_df = generate_str_edd_queue(
        meta_df=meta_test,
        X_test=X_test,
        y_prob=y_prob,
        licit_means=licit_means,
        licit_stds=licit_stds,
        edd_alert_rate=args.alert_rate,
        str_alert_rate=min(0.01, args.alert_rate),
    )

    out_dir = ROOT_DIR / "outputs"
    model_dir = ROOT_DIR / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    budget_df.to_csv(out_dir / "alert_budget_table.csv", index=False)
    queue_df.to_csv(out_dir / "str_edd_routing_queue.csv", index=False)
    joblib.dump(model, model_dir / "elliptic_calibrated_hgb.joblib")

    print("\n[+] Top 5 Prioritized STR/EDD Alerts:")
    print(queue_df.head(5).to_string(index=False))
    print(f"\n[+] Exported {len(queue_df)} prioritized alerts to outputs/str_edd_routing_queue.csv")


if __name__ == "__main__":
    main()