
"""Train-only imputation, log1p and standardisation for temporal snapshots."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    NODE_FEATURES,
    PAIR_FEATURES,
    CONTINUOUS_NODE_FEATURES,
    CONTINUOUS_PAIR_FEATURES,
    BINARY_NODE_FEATURES,
    BINARY_PAIR_FEATURES,
    LOG1P_FEATURES,
)


def _transform_log(df: pd.DataFrame, columns):
    """Apply log1p to the specified non-negative features."""
    out = df.copy()
    for col in columns:
        if col in out.columns:
            values = out[col].astype(float)
            if (values.dropna() < 0).any():
                raise ValueError(
                    f"log1p requires non-negative values: {col}"
                )
            out[col] = np.log1p(values)
    return out


def _validate_feature_config():
    """Ensure feature groups match the configured node/pair features."""
    if set(CONTINUOUS_NODE_FEATURES) | set(BINARY_NODE_FEATURES) != set(NODE_FEATURES):
        raise ValueError(
            "Continuous and binary node features must cover NODE_FEATURES exactly"
        )

    if set(CONTINUOUS_PAIR_FEATURES) | set(BINARY_PAIR_FEATURES) != set(PAIR_FEATURES):
        raise ValueError(
            "Continuous and binary pair features must cover PAIR_FEATURES exactly"
        )

    if set(CONTINUOUS_NODE_FEATURES) & set(BINARY_NODE_FEATURES):
        raise ValueError("Node feature groups must not overlap")

    if set(CONTINUOUS_PAIR_FEATURES) & set(BINARY_PAIR_FEATURES):
        raise ValueError("Pair feature groups must not overlap")

    if not set(LOG1P_FEATURES).issubset(
        set(CONTINUOUS_NODE_FEATURES) | set(CONTINUOUS_PAIR_FEATURES)
    ):
        raise ValueError("LOG1P_FEATURES must contain continuous features only")


def _fit_scaler(df: pd.DataFrame, columns):
    """Calculate mean and standard deviation for continuous features."""
    selected = df[columns].astype(float)

    if selected.isna().any().any():
        raise ValueError("Missing values remain before fitting scaler")

    mean = selected.mean()
    std = selected.std(ddof=0)

    # Avoid division by zero for constant features.
    std = std.replace(0, 1.0).fillna(1.0)

    return mean.to_dict(), std.to_dict()


def fit_preprocessor(records):
    """Fit imputation/scaling parameters using TRAIN cutoff records only.

    Continuous features are standardised.
    Binary indicator features remain in their original 0/1 values.
    """

    _validate_feature_config()

    # Use the ENTIRE train snapshot, including cutoffs with zero positive labels.
    # Labels are not used to compute preprocessing; only the feature distribution
    # in the train data is used.
    train = [r for r in records if r["split"] == "train"]

    if not train:
        raise ValueError("No eligible train cutoff records supplied")

    # Combine eligible train snapshots.
    nodes = pd.concat(
        [r["nodes"][NODE_FEATURES] for r in train],
        ignore_index=True,
    )

    pairs = pd.concat(
        [r["pairs"][PAIR_FEATURES] for r in train],
        ignore_index=True,
    )

    # 1. Fit age imputation using train data only.
    median_age = float(nodes["age_at_cutoff"].median())
    if not np.isfinite(median_age):
        raise ValueError(
            "Cannot fit age median: all train ages are missing"
        )
    nodes["age_at_cutoff"] = nodes["age_at_cutoff"].fillna(median_age)

    # 2. Apply log1p before standardisation.
    nodes = _transform_log(nodes, LOG1P_FEATURES)
    pairs = _transform_log(pairs, LOG1P_FEATURES)

    # 3. Fit scaler for continuous features only.
    node_mean, node_std = _fit_scaler(
        nodes,
        CONTINUOUS_NODE_FEATURES,
    )

    pair_mean, pair_std = _fit_scaler(
        pairs,
        CONTINUOUS_PAIR_FEATURES,
    )

    return {
        "median_age": median_age,
        "log1p_features": list(LOG1P_FEATURES),
        "continuous_node_features": list(CONTINUOUS_NODE_FEATURES),
        "continuous_pair_features": list(CONTINUOUS_PAIR_FEATURES),
        "binary_node_features": list(BINARY_NODE_FEATURES),
        "binary_pair_features": list(BINARY_PAIR_FEATURES),
        "node_mean": node_mean,
        "node_std": node_std,
        "pair_mean": pair_mean,
        "pair_std": pair_std,
        "node_features": list(NODE_FEATURES),
        "pair_features": list(PAIR_FEATURES),
        "fit_split": "train",
        "std_ddof": 0,
    }


def transform_snapshot(record, stats):
    """Return a copied snapshot with preprocessed node and pair features."""
    out = dict(record)
    nodes = record["nodes"].copy()
    pairs = record["pairs"].copy()

    # 1. Impute missing age using train median.
    nodes["age_at_cutoff"] = nodes["age_at_cutoff"].fillna(
        stats["median_age"]
    )

    # 2. Apply log1p to the specified features.
    nodes = _transform_log(nodes, stats["log1p_features"])
    pairs = _transform_log(pairs, stats["log1p_features"])

    # 3. Standardise continuous node features only.
    for col in stats["continuous_node_features"]:
        nodes[col] = (
            nodes[col].astype(float) - stats["node_mean"][col]
        ) / stats["node_std"][col]

    # 4. Standardise continuous pair features only.
    for col in stats["continuous_pair_features"]:
        pairs[col] = (
            pairs[col].astype(float) - stats["pair_mean"][col]
        ) / stats["pair_std"][col]

    # Binary features are intentionally left unchanged (0/1).

    # 5. Check that no missing values remain.
    if nodes[stats["node_features"]].isna().any().any():
        raise ValueError(
            f"NaN remains in node features at {record['cutoff']}"
        )

    if pairs[stats["pair_features"]].isna().any().any():
        raise ValueError(
            f"NaN remains in pair features at {record['cutoff']}"
        )

    out["nodes"] = nodes
    out["pairs"] = pairs

    return out


def save_stats(stats, path):
    """Save fitted preprocessing statistics as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )
