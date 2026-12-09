
import numpy as np
import pandas as pd
import pytest

from src.features import pair_features
from src.preprocessing import fit_preprocessor, transform_snapshot
from src.config import (
    NODE_FEATURES,
    PAIR_FEATURES,
    BINARY_NODE_FEATURES,
    BINARY_PAIR_FEATURES,
)


def toy_data():
    m = pd.DataFrame({
        "date": pd.to_datetime([
            "2024-01-01",
            "2024-01-11",
            "2024-01-15",
            "2024-02-10",
        ]),
        "u": ["A", "A", "B", "A"],
        "v": ["B", "B", "C", "C"],
        "node_a": ["A", "A", "B", "A"],
        "node_b": ["B", "B", "C", "C"],
        "winner": [1, 2, 1, 1],
    })

    n = pd.DataFrame({
        "node_id": ["A", "B", "C", "D"],
        "home_country_kaggle": ["INA", "INA", None, "JPN"],
        "birth_year": [2000, 2001, 1999, None],
    })

    return m, n


def test_pair_features_values_symmetry_and_unknown_country():
    m, n = toy_data()

    pairs = pd.DataFrame({
        "u": ["A", "B", "A", "A"],
        "v": ["B", "A", "C", "D"],
    })

    got = pair_features(m, n, "2024-01-31", pairs)

    ab, ba, ac, ad = [got.iloc[i] for i in range(4)]

    assert ab.match_count == 2
    assert ab.days_since_last_meeting == 20
    assert ab.abs_win_rate_diff == pytest.approx(1 / 6)

    assert ab.same_home_country == 1
    assert ab.home_country_unknown == 0

    assert list(ab[PAIR_FEATURES]) == list(ba[PAIR_FEATURES])

    assert ac.match_count == 0
    assert ac.days_since_last_meeting == 30
    assert ac.home_country_unknown == 1
    assert ac.same_home_country == 0

    assert ad.home_country_unknown == 0
    assert ad.same_home_country == 0


def test_pair_features_ignore_matches_after_cutoff():
    m, n = toy_data()

    pairs = pd.DataFrame({
        "u": ["A"],
        "v": ["C"],
    })

    a = pair_features(m, n, "2024-01-31", pairs)

    b = pair_features(
        m[m.date <= "2024-01-31"],
        n,
        "2024-01-31",
        pairs,
    )

    pd.testing.assert_frame_equal(a, b)


def make_record(split, cutoff, age, mc):
    nodes = pd.DataFrame({
        "node_id": ["A", "B"],
        "is_active": [1, 1],
        "degree": [1, 2],
        "total_matches": [2, 4],
        "win_rate": [0.5, 0.75],
        "avg_opponent_degree": [1.0, 1.5],
        "age_at_cutoff": age,
        "age_missing": [
            0,
            int(pd.isna(age[1])),
        ],
    })

    pairs = pd.DataFrame({
        "u": ["A"],
        "v": ["B"],
        "label": [1],
        "match_count": [mc],
        "days_since_last_meeting": [10],
        "abs_win_rate_diff": [0.25],
        "same_home_country": [1],
        "home_country_unknown": [0],
    })

    return {
        "split": split,
        "cutoff": pd.Timestamp(cutoff),
        "n_positive": 1,
        "nodes": nodes,
        "pairs": pairs,
    }


def test_preprocessing_fits_train_only_and_transforms_other_splits():
    train = make_record(
        "train",
        "2024-01-31",
        [20.0, np.nan],
        2,
    )

    val = make_record(
        "val",
        "2025-01-31",
        [100.0, 110.0],
        1000,
    )

    stats = fit_preprocessor([train, val])

    # Median age is calculated from train only.
    assert stats["median_age"] == 20.0

    # Pair match_count is log1p transformed before fitting scaler.
    assert stats["pair_mean"]["match_count"] == pytest.approx(
        np.log1p(2)
    )

    # Binary features are excluded from scaler statistics.
    for col in BINARY_NODE_FEATURES:
        assert col not in stats["node_mean"]
        assert col not in stats["node_std"]

    for col in BINARY_PAIR_FEATURES:
        assert col not in stats["pair_mean"]
        assert col not in stats["pair_std"]

    transformed = transform_snapshot(val, stats)

    # No missing values remain in model features.
    assert transformed["nodes"][NODE_FEATURES].notna().all().all()
    assert transformed["pairs"][PAIR_FEATURES].notna().all().all()

    # Binary features retain their original 0/1 values.
    for col in BINARY_NODE_FEATURES:
        assert set(
            transformed["nodes"][col].unique()
        ).issubset({0, 1})

    for col in BINARY_PAIR_FEATURES:
        assert set(
            transformed["pairs"][col].unique()
        ).issubset({0, 1})

    # Validation values do not alter fitted parameters.
    stats2 = fit_preprocessor([train])

    assert stats["node_mean"] == stats2["node_mean"]
    assert stats["node_std"] == stats2["node_std"]

    assert stats["pair_mean"] == stats2["pair_mean"]
    assert stats["pair_std"] == stats2["pair_std"]


def test_binary_features_remain_unchanged_after_transform():
    train = make_record(
        "train",
        "2024-01-31",
        [20.0, np.nan],
        2,
    )

    stats = fit_preprocessor([train])
    transformed = transform_snapshot(train, stats)

    # age_missing must remain [0, 1].
    assert transformed["nodes"]["age_missing"].tolist() == [0, 1]

    # Pair binary indicators must remain [1] and [0].
    assert transformed["pairs"]["same_home_country"].tolist() == [1]
    assert transformed["pairs"]["home_country_unknown"].tolist() == [0]
