import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import make_demo_elliptic_dataset, temporal_train_test_split
from src.explainer import compute_licit_baseline, generate_str_edd_queue
from src.model import build_calibrated_model, evaluate_alert_budgets, evaluate_model


def test_temporal_split_and_calibrated_scoring():
    df = make_demo_elliptic_dataset(n_rows=400, seed=42)
    X_train, y_train, X_test, y_test, meta_test = temporal_train_test_split(df, split_step=34)

    # Verify zero temporal leakage
    assert (df.loc[X_train.index, "time_step"] <= 34).all()
    assert (df.loc[X_test.index, "time_step"] > 34).all()

    model = build_calibrated_model()
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]

    metrics = evaluate_model(y_test, probs)
    assert 0.5 < metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["brier_score"] <= 1.0

    budgets = evaluate_alert_budgets(y_test, probs, alert_rates=(0.05, 0.10))
    assert len(budgets) == 2

    means, stds = compute_licit_baseline(X_train, y_train)
    queue = generate_str_edd_queue(
        meta_test, X_test, probs, means, stds, edd_alert_rate=0.10, str_alert_rate=0.05
    )
    assert not queue.empty
    assert set(queue["routing_tier"]).issubset({"STR_ESCALATION", "EDD_REVIEW"})
    assert "reason_codes" in queue.columns

