"""Temporal dataset: everything the models need at ONE cutoff `t`  (owner: Orang 1).

Usage
-----
    from src.data import load_data
    from src.dataset import build_cutoff

    m, n, e = load_data(merge=True)
    d = build_cutoff(m, n, pd.Timestamp("2025-01-31"))
    d["nodes"], d["edges"], d["pairs"]

What `build_cutoff` returns (dict)
----------------------------------
    cutoff, split                      pd.Timestamp, "train" | "val" | "test"
    n_active, n_candidates, n_positive ints (quick summary)
    nodes   DataFrame[node_id, is_active, <NODE_FEATURES>]
            ALL players with at least one match up to t (the history graph is
            transductive: message passing also runs through inactive players).
            `is_active` = 1 for players with >= 1 match in the 365 days up to t.
    edges   DataFrame[u, v, match_count]
            History graph: one row per unique pair that met up to t (u < v,
            undirected), `match_count` = number of meetings up to t.
    pairs   DataFrame[u, v, label, <PAIR_FEATURES>]
            ALL candidate pairs = every unordered pair of ACTIVE players (u < v).
            label = 1 if the pair meets in (t, t + 30 days], else 0.

Rules (proposal, steps 4 and 6)
-------------------------------
* Features and graph at t use only `src.data.history(m, t)` (date <= t).
* Labels use only matches in (t, t + HORIZON].
* Node features are RAW. Not done here (owner: Orang 2): log1p, standardisation
  with TRAIN statistics, and median-age imputation. `age_at_cutoff` is NaN when
  the birth year is unknown (`age_missing` = 1).
* Pair features come from `src.features.pair_features(m, n, t, pairs)` (Orang 2).
  Until that module exists the PAIR_FEATURES columns are filled with NaN and a
  warning is raised, so Orang 3 and 4 can already develop against the schema.
* Cutoffs without positives are still returned (n_positive = 0); excluding them
  from training/evaluation is the job of the caller.
* Run on `load_data(merge=True)`.

Changes vs the first draft of this contract: `nodes` now holds all players seen
up to t (not only active ones) and has an `is_active` flag. Reason: GraphSAGE
aggregates over the whole history graph, so every neighbour needs a feature row.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import NODE_FEATURES, PAIR_FEATURES
from .data import active_players, history, history_edges, positive_pairs, split_dari

# ------------------------------------------------------------------ node features
def node_features(m, n, t):
    """Raw node features at cutoff t for every player seen up to t (columns: node_id + NODE_FEATURES)."""
    h = history(m, t)
    e = history_edges(m, t)

    # both directions of every unique pair: p = player, q = opponent
    ends = pd.concat([e[["u", "v"]].rename(columns={"u": "p", "v": "q"}),
                      e[["v", "u"]].rename(columns={"v": "p", "u": "q"})], ignore_index=True)
    degree = ends.groupby("p").size()                                   # distinct opponents
    ends["deg_q"] = ends.q.map(degree)
    avg_opp = ends.groupby("p").deg_q.mean()                            # mean degree of distinct opponents

    long = pd.concat([pd.DataFrame({"p": h.node_a, "win": (h.winner == 1).astype(int)}),
                      pd.DataFrame({"p": h.node_b, "win": (h.winner == 2).astype(int)})])
    g = long.groupby("p").win.agg(total_matches="size", wins="sum")

    out = pd.DataFrame({"node_id": degree.index})
    out["degree"] = degree.to_numpy()
    out["total_matches"] = g.total_matches.reindex(degree.index).to_numpy()
    out["win_rate"] = (g.wins / g.total_matches).reindex(degree.index).to_numpy()
    out["avg_opponent_degree"] = avg_opp.reindex(degree.index).to_numpy()

    birth = n.set_index("node_id").birth_year.reindex(degree.index)
    age = t.year - birth
    out["age_at_cutoff"] = age.to_numpy()
    out["age_missing"] = age.isna().astype(int).to_numpy()
    return out.sort_values("node_id").reset_index(drop=True)[["node_id"] + NODE_FEATURES]

# ------------------------------------------------------------------ candidate pairs + labels
def candidate_pairs(m, t, aktif):
    """All unordered pairs of active players (u < v) with label = meets in (t, t + HORIZON]."""
    ak = np.array(sorted(aktif), dtype=object)
    iu, iv = np.triu_indices(len(ak), k=1)
    pairs = pd.DataFrame({"u": ak[iu], "v": ak[iv]})
    pos, _ = positive_pairs(m, t, aktif)
    pairs["label"] = [int((a, b) in pos) for a, b in zip(pairs.u, pairs.v)]
    return pairs

# ------------------------------------------------------------------ pair features hook (Orang 2)
def _attach_pair_features(pairs, m, n, t):
    try:
        from .features import pair_features
    except ModuleNotFoundError as err:
        if err.name != "src.features":
            raise
        warnings.warn("src/features.py not found yet: PAIR_FEATURES are filled with NaN.", stacklevel=3)
        for c in PAIR_FEATURES:
            pairs[c] = np.nan
        return pairs
    pf = pair_features(m, n, t, pairs[["u", "v"]])
    return pairs.merge(pf[["u", "v"] + PAIR_FEATURES], on=["u", "v"], how="left", validate="one_to_one")


# ------------------------------------------------------------------ main entry point
def build_cutoff(m, n, t, with_pair_features=True):
    """Build graph, node features, candidate pairs and labels at cutoff t. See module docstring."""
    t = pd.Timestamp(t)
    aktif = active_players(m, t)

    edges = history_edges(m, t)[["u", "v", "match_count"]]
    nodes = node_features(m, n, t)
    nodes.insert(1, "is_active", nodes.node_id.isin(aktif).astype(int))

    pairs = candidate_pairs(m, t, aktif)
    if with_pair_features:
        pairs = _attach_pair_features(pairs, m, n, t)

    return {"cutoff": t, "split": split_dari(t),
            "n_active": len(aktif), "n_candidates": len(pairs), "n_positive": int(pairs.label.sum()),
            "nodes": nodes, "edges": edges, "pairs": pairs}