from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd


def assign_feature_names(num_features: int) -> list[str]:
    """Name the first 93 features as local TX attributes and remaining as 1-hop graph aggregates."""
    names = []
    for i in range(num_features):
        if i < 93:
            names.append(f"local_{i + 1}")
        else:
            names.append(f"agg_{i - 92}")
    return names


def load_elliptic_dataset(
    features_path: str | Path,
    classes_path: str | Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load Elliptic Bitcoin features and class labels.
    Returns:
      - labeled_df: rows with class '1' (illicit -> 1) or '2' (licit -> 0)
      - unknown_df: unlabeled rows ('unknown') reserved for inference scoring
    """
    feats = pd.read_csv(features_path, header=None)
    num_feature_cols = feats.shape[1] - 2
    feature_cols = assign_feature_names(num_feature_cols)
    feats.columns = ["txId", "time_step"] + feature_cols

    classes = pd.read_csv(classes_path, dtype={"txId": int, "class": str})
    classes["class"] = classes["class"].str.strip()

    merged = feats.merge(classes, on="txId", how="left")

    labeled = merged[merged["class"].isin(["1", "2"])].copy()
    labeled["target"] = (labeled["class"] == "1").astype(int)

    unknown = merged[merged["class"] == "unknown"].copy()
    return labeled, unknown


def make_demo_elliptic_dataset(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic Elliptic-shaped dataset (93 local + 72 agg features) for pipeline testing."""
    rng = np.random.default_rng(seed)
    time_steps = np.repeat(np.arange(1, 50), repeats=(n_rows // 49) + 1)[:n_rows]
    targets = (rng.random(n_rows) < 0.098).astype(int)

    data = {
        "txId": np.arange(100000, 100000 + n_rows),
        "time_step": time_steps,
        "target": targets,
    }
    for i in range(1, 94):
        signal = targets * (2.2 if i <= 5 else 0.0)
        data[f"local_{i}"] = rng.normal(0, 1, n_rows) + signal
    for j in range(1, 73):
        signal = targets * (1.8 if j <= 3 else 0.0)
        data[f"agg_{j}"] = rng.normal(0, 1, n_rows) + signal

    return pd.DataFrame(data)


def temporal_train_test_split(
    labeled_df: pd.DataFrame,
    split_step: int = 34,
):
    """Strict chronological split to prevent future data leakage."""
    feature_cols = [c for c in labeled_df.columns if c.startswith(("local_", "agg_"))]
    train_df = labeled_df[labeled_df["time_step"] <= split_step].copy()
    test_df = labeled_df[labeled_df["time_step"] > split_step].copy()

    return (
        train_df[feature_cols],
        train_df["target"],
        test_df[feature_cols],
        test_df["target"],
        test_df[["txId", "time_step"]].copy(),
    )