"""Build, preprocess, and save every monthly temporal snapshot for the MS experiment."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CUTOFF, DATASET_DIR
from .data import load_data
from .dataset import build_cutoff
from .preprocessing import fit_preprocessor, transform_snapshot, save_stats


EXPECTED_POSITIVE_COUNTS = {"train": 2810, "val": 541, "test": 1489}

def build_all(output_dir=DATASET_DIR, save_parquet=False):
    """Build and save all cutoffs that belong to train/val/test.

    `used` means a cutoff has at least one positive label and is eligible for
    model training/evaluation. `saved` means its processed snapshot is written
    to disk. Therefore a cutoff with zero positives is still saved, but has
    `used=False`.

    Preprocessing parameters are fitted on all TRAIN snapshots only. Validation
    and test snapshots are transformed with those fixed train parameters.
    """
    m, n, _ = load_data(merge=True)
    records = []
    summary = []

    # 1. Build every monthly cutoff, including those with zero positives.
    for t in CUTOFF:
        record = build_cutoff(m, n, t, with_pair_features=True)
        split = record["split"]
        has_split = split in {"train", "val", "test"}
        has_positive = int(record["n_positive"]) > 0

        summary.append({
            "cutoff": pd.Timestamp(t).date().isoformat(),
            "split": split,
            "n_nodes": len(record["nodes"]),
            "n_active": record["n_active"],
            "n_edges": len(record["edges"]),
            "n_candidates": record["n_candidates"],
            "n_positive": record["n_positive"],
            "used": bool(has_split and has_positive),
            "saved": bool(has_split),
        })
        records.append(record)

    # 2. Fit imputation/scaling statistics from TRAIN snapshots only.
    #    fit_preprocessor itself filters by split == 'train'.
    stats = fit_preprocessor(records)

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    save_stats(stats, outdir / "preprocessing_stats.json")

    # 3. Transform and save ALL snapshots with a valid split.
    #    Zero-positive snapshots are saved too; they are simply marked used=False.
    for record in records:
        if record["split"] not in {"train", "val", "test"}:
            continue

        processed = transform_snapshot(record, stats)
        cutoff_name = pd.Timestamp(record["cutoff"]).date().isoformat()
        split_dir = outdir / record["split"] / cutoff_name
        split_dir.mkdir(parents=True, exist_ok=True)

        for name in ("nodes", "edges", "pairs"):
            frame = processed[name]
            if save_parquet:
                frame.to_parquet(split_dir / f"{name}.parquet", index=False)
            else:
                frame.to_csv(split_dir / f"{name}.csv", index=False)

    # 4. Save summary with separate flags for model eligibility and disk saving.
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(outdir / "summary_cutoffs.csv", index=False)

    counts = (
        summary_df.loc[summary_df["used"]]
        .groupby("split")["n_positive"]
        .sum()
        .to_dict()
    )
    if counts != EXPECTED_POSITIVE_COUNTS:
        raise AssertionError(
            f"Positive counts mismatch: {counts} != {EXPECTED_POSITIVE_COUNTS}"
        )

    return summary_df, stats


if __name__ == "__main__":
    summary, _ = build_all()
    print(summary.to_string(index=False))
    print("\nDataset temporal berhasil dibangun.")
    print(f"Cutoff dibangun : {len(summary)}")
    print(f"Cutoff disimpan : {int(summary['saved'].sum())}")
    print(f"Cutoff digunakan: {int(summary['used'].sum())}")
