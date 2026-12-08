"""Shared constants. Every notebook and module imports from here so the whole
team uses exactly the same experimental setup (proposal, 25/11/2026 version).

Do NOT redefine these values inside notebooks. If something must change,
change it here (in a pull request) and tell the team.
"""
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "hasil_pemrosesan_wikidata"
FIG_DIR = ROOT / "figures_eda"
DATASET_DIR = ROOT / "dataset_temporal"      # git-ignored, regenerate with 03_dataset
CHECKPOINT_DIR = ROOT / "checkpoints"        # git-ignored

# ---------------------------------------------------------------- scope
DISIPLIN = ["MS"]            # only men's singles

# ---------------------------------------------------------------- temporal setup
HORIZON = 30                 # label window: pair meets within 30 days after the cutoff
AKTIF_HARI = 365             # active player: >= 1 match in the 365 days up to the cutoff
H_RECENT = 90                # window for the "recent activity" feature (laga_90hari)
CUTOFF = pd.date_range("2023-01-31", "2026-05-31", freq=pd.offsets.MonthEnd())

SPLIT = {                    # chronological split, by cutoff date
    "train": ("2023-01-01", "2024-12-31"),
    "val":   ("2025-01-01", "2025-06-30"),
    "test":  ("2025-07-01", "2026-05-31"),
}

SEED = 42
N_NEG_EDA = 4000             # negatives sampled per cutoff, EDA only (the models use their own sampling)

# ---------------------------------------------------------------- feature names (follow the proposal)
NODE_FEATURES = [            # GraphSAGE input, 6 features
    "degree", "total_matches", "win_rate", "avg_opponent_degree",
    "age_at_cutoff", "age_missing",
]
PAIR_FEATURES = [            # decoder input + Logistic Regression, 5 features
    "match_count", "days_since_last_meeting", "abs_win_rate_diff",
    "same_home_country", "home_country_unknown",
]
# TEAM DECISION PENDING: the EDA shows recent activity separates positives from
# negatives strongly (median 12 vs 3 matches in 90 days). If the team adds it,
# append it here, use it for BOTH models, and update the proposal text.
EXTRA_PAIR_FEATURES = ["laga_90hari"]
USE_EXTRA_PAIR_FEATURES = False

# ---------------------------------------------------------------- preprocessing
# Continuous node & pair -> standardise
CONTINUOUS_NODE_FEATURES = [
    "degree", "total_matches", "win_rate", 
    "avg_opponent_degree", "age_at_cutoff",
]
CONTINUOUS_PAIR_FEATURES = ["match_count", "days_since_last_meeting", "abs_win_rate_diff"]
BINARY_NODE_FEATURES = ["age_missing"]
BINARY_PAIR_FEATURES = ["same_home_country", "home_country_unknown"]

LOG1P_FEATURES = ["degree", "total_matches", "match_count"]   # log1p, then standardise with TRAIN statistics

# ---------------------------------------------------------------- node merges
# The cleaning step kept these as two nodes although they are the same player
# (review_suspects.csv: status "id_variant_same_qid"; the QID node's only match
# is from 2019, the name node covers 2022-2026). Mapping: {node to remove: node to keep}.
# `load_data(merge=True)` applies it; the EDA keeps merge=False so the numbers in
# the proposal (2,991 nodes) stay unchanged. The modelling graph has 2,990 nodes.
MERGE_NODES = {
    "N:wang zheng xing": "Q121297886",
}
