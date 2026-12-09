"""Integration tests for the Orang 2 temporal build-and-save pipeline."""
import json

import numpy as np
import pandas as pd
import pytest

import src.build_temporal as builder


def _record(split, cutoff, positive, base_value):
    """Small valid snapshot with feature values that vary across train cutoffs."""
    nodes = pd.DataFrame({
        "node_id": ["A", "B"],
        "is_active": [1, 1],
        "degree": [base_value, base_value + 1],
        "total_matches": [base_value + 2, base_value + 3],
        "win_rate": [0.25, 0.75],
        "avg_opponent_degree": [base_value, base_value + 2],
        "age_at_cutoff": [20.0, np.nan],
        "age_missing": [0, 1],
    })
    pairs = pd.DataFrame({
        "u": ["A"],
        "v": ["B"],
        "label": [int(positive)],
        "match_count": [base_value],
        "days_since_last_meeting": [10.0],
        "abs_win_rate_diff": [0.5],
        "same_home_country": [1],
        "home_country_unknown": [0],
    })
    edges = pd.DataFrame({"u": ["A"], "v": ["B"], "match_count": [base_value]})
    return {
        "cutoff": pd.Timestamp(cutoff),
        "split": split,
        "n_active": 2,
        "n_candidates": 1,
        "n_positive": int(positive),
        "nodes": nodes,
        "edges": edges,
        "pairs": pairs,
    }

@pytest.mark.parametrize(
    ("save_parquet", "extension"),
    [
        (False, "csv"),
        (True, "parquet"),
    ],
)

def test_build_all_saves_zero_positive_cutoffs_and_uses_train_stats(tmp_path, monkeypatch, save_parquet, extension):
    cutoffs = [
        pd.Timestamp("2023-01-31"),  # train, zero positive
        pd.Timestamp("2023-02-28"),  # train, one positive
        pd.Timestamp("2025-01-31"),  # val
        pd.Timestamp("2025-07-31"),  # test
    ]
    records = {
        cutoffs[0]: _record("train", cutoffs[0], positive=0, base_value=9),
        cutoffs[1]: _record("train", cutoffs[1], positive=1, base_value=1),
        cutoffs[2]: _record("val", cutoffs[2], positive=1, base_value=3),
        cutoffs[3]: _record("test", cutoffs[3], positive=1, base_value=5),
    }

    monkeypatch.setattr(builder, "CUTOFF", cutoffs)
    monkeypatch.setattr(builder, "load_data", lambda merge=True: (None, None, None))
    monkeypatch.setattr(
        builder,
        "build_cutoff",
        lambda m, n, t, with_pair_features=True: records[pd.Timestamp(t)],
    )
    monkeypatch.setattr(
        builder,
        "EXPECTED_POSITIVE_COUNTS",
        {"train": 1, "val": 1, "test": 1},
    )

    summary, stats = builder.build_all(output_dir=tmp_path, save_parquet=save_parquet)

    # All four cutoffs are written, including the train cutoff with zero positives.
    assert len(summary) == 4
    assert summary["saved"].sum() == 4
    assert summary["used"].sum() == 3

    zero_positive_dir = tmp_path / "train" / "2023-01-31"
    assert zero_positive_dir.is_dir()
    for filename in ("nodes", "edges", "pairs"):
        assert (zero_positive_dir / f"{filename}.{extension}").is_file()

    # All train cutoffs contribute to train-only preprocessing statistics.
    # The node degree values are [9, 10, 1, 2] before log1p.
    expected_mean = np.log1p([9, 10, 1, 2]).mean()
    assert stats["node_mean"]["degree"] == pytest.approx(expected_mean)

    # Validation and test are transformed/saved using the same fitted stats.
    for split, cutoff in (("val", "2025-01-31"), ("test", "2025-07-31")):
        folder = tmp_path / split / cutoff

    for filename in ("nodes", "edges", "pairs"):
        assert (folder / f"{filename}.{extension}").is_file()

    # Pastikan file Parquet dapat dibaca kembali.
    if save_parquet:
        saved_pairs = pd.read_parquet(
            tmp_path / "train" / "2023-02-28" / "pairs.parquet"
        )

        assert len(saved_pairs) == 1
        assert saved_pairs["label"].sum() == 1
    
    assert (tmp_path / "preprocessing_stats.json").is_file()
    saved_stats = json.loads((tmp_path / "preprocessing_stats.json").read_text())
    assert saved_stats["fit_split"] == "train"
    assert (tmp_path / "summary_cutoffs.csv").is_file()

    saved_summary = pd.read_csv(tmp_path / "summary_cutoffs.csv")
    assert saved_summary["saved"].sum() == 4
    assert saved_summary.loc[saved_summary["n_positive"] == 0, "used"].eq(False).all()
