from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve


def save_model_diagnostics_plot(
    y_true: pd.Series,
    y_prob: np.ndarray,
    budget_df: pd.DataFrame,
    output_path: str | Path = "outputs/model_diagnostics.png",
) -> Path:
    """Save 3-panel AML model diagnostics: PR Curve, Calibration Curve, and Alert-Budget Trade-off."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    axes[0].plot(recall, precision, color="#2563eb", lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[0].set_title("Precision-Recall Curve")
    axes[0].set_xlabel("Recall (Illicit Capture)")
    axes[0].set_ylabel("Precision")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower left")

    # 2. Calibration Curve
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly Calibrated")
    axes[1].plot(prob_pred, prob_true, "o-", color="#10b981", lw=2, label="Isotonic HGB")
    axes[1].set_title("Probability Calibration Curve")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed Illicit Fraction")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper left")

    # 3. Alert-Budget Operating Points
    x_labels = budget_df["target_alert_rate"]
    x_pos = np.arange(len(x_labels))
    width = 0.35
    axes[2].bar(x_pos - width / 2, budget_df["precision"], width, label="Precision", color="#3b82f6")
    axes[2].bar(x_pos + width / 2, budget_df["illicit_recall"], width, label="Illicit Recall", color="#f59e0b")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(x_labels)
    axes[2].set_ylim(0, 1.08)
    axes[2].set_title("Alert-Budget Trade-Off")
    axes[2].set_xlabel("Compliance Alert Rate")
    axes[2].set_ylabel("Score")
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
