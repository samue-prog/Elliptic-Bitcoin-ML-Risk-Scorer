import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def build_calibrated_model(random_state: int = 42) -> CalibratedClassifierCV:
    """Build isotonically calibrated HistGradientBoostingClassifier for AML risk scoring."""
    base_clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=random_state,
    )
    return CalibratedClassifierCV(estimator=base_clf, method="isotonic", cv=3)


def evaluate_model(y_true: pd.Series, y_prob: np.ndarray) -> dict:
    """Compute core discrimination and probability calibration metrics."""
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "test_samples": int(len(y_true)),
        "illicit_rate": round(float(np.mean(y_true)), 4),
    }


def evaluate_alert_budgets(
    y_true: pd.Series,
    y_prob: np.ndarray,
    alert_rates: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05),
) -> pd.DataFrame:
    """Evaluate precision, recall (illicit capture), and alert volume across fixed alert budgets."""
    rows = []
    for rate in alert_rates:
        threshold = float(np.quantile(y_prob, 1.0 - rate))
        preds = (y_prob >= threshold).astype(int)
        rows.append(
            {
                "target_alert_rate": f"{rate * 100:.1f}%",
                "prob_threshold": round(threshold, 4),
                "alerts_flagged": int(preds.sum()),
                "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
                "illicit_recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
            }
        )
    return pd.DataFrame(rows)