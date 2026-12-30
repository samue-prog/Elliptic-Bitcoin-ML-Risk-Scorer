import numpy as np
import pandas as pd


def compute_licit_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Compute mean and std of licit training transactions for fast z-score anomaly reason codes."""
    licit = X_train[y_train == 0]
    means = licit.mean()
    stds = licit.std().replace(0, 1.0).fillna(1.0)
    return means, stds


def generate_str_edd_queue(
    meta_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_prob: np.ndarray,
    licit_means: pd.Series,
    licit_stds: pd.Series,
    edd_alert_rate: float = 0.03,
    str_alert_rate: float = 0.01,
    top_k_reasons: int = 3,
) -> pd.DataFrame:
    """
    Route high-risk transactions into STR_ESCALATION vs EDD_REVIEW queues
    and attach explainable z-score deviation reason codes.
    """
    edd_thresh = float(np.quantile(y_prob, 1.0 - edd_alert_rate))
    str_thresh = float(np.quantile(y_prob, 1.0 - str_alert_rate))

    prob_series = pd.Series(y_prob, index=X_test.index)
    z_scores = (X_test - licit_means) / licit_stds

    flagged_indices = prob_series.index[prob_series >= edd_thresh]

    records = []
    for idx in flagged_indices:
        prob = float(prob_series.loc[idx])
        tier = "STR_ESCALATION" if prob >= str_thresh else "EDD_REVIEW"

        row_z = z_scores.loc[idx].abs().sort_values(ascending=False).head(top_k_reasons)
        reasons = []
        for feat_name in row_z.index:
            signed_z = float(z_scores.loc[idx, feat_name])
            scope = "1HOP_GRAPH" if feat_name.startswith("agg_") else "LOCAL_TX"
            reasons.append(f"{scope}:{feat_name}({signed_z:+.1f}σ)")

        records.append(
            {
                "txId": int(meta_df.loc[idx, "txId"]),
                "time_step": int(meta_df.loc[idx, "time_step"]),
                "illicit_prob": round(prob, 4),
                "routing_tier": tier,
                "reason_codes": " | ".join(reasons),
            }
        )

    queue_df = pd.DataFrame(records)
    if not queue_df.empty:
        queue_df = queue_df.sort_values(by="illicit_prob", ascending=False).reset_index(drop=True)
    return queue_df