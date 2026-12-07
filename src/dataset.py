"""CONTRACT for the temporal dataset (owner: Coder A).

Everything the models need at ONE cutoff t is produced by `build_cutoff`.
Coders B and C only depend on this signature and schema, so they can start
now with `src.data.contoh_pasangan` (sampled pairs with the same pair-feature
names) and switch to `build_cutoff` as soon as it is ready.

Rules
-----
* Use only `src.data.history(m, t)` / `history_edges(m, t)` for anything at t.
* Active players: >= 1 match in the 365 days up to t.
* Candidate pairs: all unordered pairs of active players, u < v (string order).
* label = 1 if the pair meets in (t, t + 30 days], else 0.
* Node features (config.NODE_FEATURES): degree, total_matches, win_rate,
  avg_opponent_degree, age_at_cutoff, age_missing. All from history only.
* Pair features (config.PAIR_FEATURES): match_count, days_since_last_meeting
  (never met -> max value = days from first match in data to t, with
  match_count = 0 as the marker), abs_win_rate_diff, same_home_country,
  home_country_unknown.
* log1p on config.LOG1P_FEATURES, then standardise with TRAIN-split statistics
  only (fit on train cutoffs, apply to val/test). Median age imputation from train.
* Run on `load_data(merge=True)`.
* Cutoffs without positives are kept in the table but excluded from training
  and evaluation (AP undefined).

Returned object (dict) for one cutoff:
    {
      "cutoff":  pd.Timestamp,
      "split":   "train" | "val" | "test",
      "nodes":   DataFrame[node_id, <NODE_FEATURES>]          # active players only
      "edges":   DataFrame[u, v, match_count]                  # history graph (all players seen up to t)
      "pairs":   DataFrame[u, v, label, <PAIR_FEATURES>]      # ALL candidate pairs (eval) - sample negatives 1:1 for training
    }
"""
from __future__ import annotations


def build_cutoff(m, n, t):
    raise NotImplementedError("Coder A: implement according to the contract in this module's docstring.")
