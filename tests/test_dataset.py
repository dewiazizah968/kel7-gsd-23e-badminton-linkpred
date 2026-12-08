"""Tests for src/dataset.py (build_cutoff). Owner: Orang 1."""
import warnings

import numpy as np
import pandas as pd
import pytest

from src.config import CUTOFF, HORIZON, NODE_FEATURES, PAIR_FEATURES
from src.data import active_players, load_data
from src.dataset import build_cutoff

T = pd.Timestamp("2025-01-31")

@pytest.fixture(scope="module")
def data():
    return load_data(merge=True)

@pytest.fixture(scope="module")
def d(data):
    m, n, _ = data
    return build_cutoff(m, n, T, with_pair_features=False)

# ---------------------------------------------------------------- structure
def test_structure_and_summary(d):
    assert d["cutoff"] == T and d["split"] == "val"
    assert list(d["nodes"].columns) == ["node_id", "is_active"] + NODE_FEATURES
    assert list(d["edges"].columns) == ["u", "v", "match_count"]
    assert list(d["pairs"].columns) == ["u", "v", "label"]          # no pair features when switched off
    assert d["n_candidates"] == len(d["pairs"]) and d["n_positive"] == d["pairs"].label.sum()

def test_candidate_pairs(data, d):
    m, _, _ = data
    k = len(active_players(m, T))
    p = d["pairs"]
    assert len(p) == k * (k - 1) // 2 == d["n_candidates"]
    assert (p.u < p.v).all()
    assert not p.duplicated(["u", "v"]).any()
    assert set(p.u) | set(p.v) <= active_players(m, T)

def test_labels_are_meetings_in_the_next_30_days(data, d):
    m, _, _ = data
    w = m[(m.date > T) & (m.date <= T + pd.Timedelta(days=HORIZON))]
    met = set(zip(w.u, w.v))
    p = d["pairs"]
    assert set(zip(p.u[p.label == 1], p.v[p.label == 1])) == met & set(zip(p.u, p.v))
    assert d["n_positive"] > 0

def test_nodes_and_edges_are_consistent(data, d):
    m, _, _ = data
    nodes, edges = d["nodes"], d["edges"]
    assert nodes.node_id.is_unique
    assert set(edges.u) | set(edges.v) == set(nodes.node_id)
    assert set(nodes.node_id[nodes.is_active == 1]) == active_players(m, T)
    assert nodes.degree.sum() == 2 * len(edges)
    assert edges.match_count.sum() == (m.date <= T).sum()

# ---------------------------------------------------------------- node features
def _brute(m, t, p):
    """Slow, obvious reimplementation of the proposal's definitions."""
    h = m[m.date <= t]

    def rows_of(q):
        return h[(h.node_a == q) | (h.node_b == q)]

    def opponents(q):
        r = rows_of(q)
        return (set(r.node_a) | set(r.node_b)) - {q}

    r = rows_of(p)
    wins = ((r.node_a == p) & (r.winner == 1)).sum() + ((r.node_b == p) & (r.winner == 2)).sum()
    opp = opponents(p)
    return len(opp), len(r), wins / len(r), float(np.mean([len(opponents(q)) for q in opp]))

def test_node_features_match_brute_force(data, d):
    m, _, _ = data
    nodes = d["nodes"].set_index("node_id")
    act = sorted(nodes.index[nodes.is_active == 1])[:3]
    inact = sorted(nodes.index[nodes.is_active == 0])[:2]
    star = [nodes.degree.idxmax()]
    for p in act + inact + star:
        deg, tot, wr, avg = _brute(m, T, p)
        r = nodes.loc[p]
        assert (r.degree, r.total_matches) == (deg, tot)
        assert r.win_rate == pytest.approx(wr) and r.avg_opponent_degree == pytest.approx(avg)

def test_value_ranges(d):
    nd = d["nodes"]
    assert nd.win_rate.between(0, 1).all()
    assert (nd.total_matches >= nd.degree).all() and (nd.degree >= 1).all()

def test_age_and_missing_flag(data, d):
    _, n, _ = data
    nd = d["nodes"].set_index("node_id")
    by = n.set_index("node_id").birth_year.reindex(nd.index)
    assert (nd.age_missing == by.isna().astype(int)).all()
    ok = by.notna()
    assert (nd.age_at_cutoff[ok] == T.year - by[ok]).all()
    assert nd.age_at_cutoff[~ok].isna().all()

# ---------------------------------------------------------------- no leakage
def test_features_and_graph_ignore_the_future(data, d):
    """Removing every match after t must not change nodes, edges or candidates; labels become all 0."""
    m, n, _ = data
    d2 = build_cutoff(m[m.date <= T], n, T, with_pair_features=False)
    pd.testing.assert_frame_equal(d["nodes"], d2["nodes"])
    pd.testing.assert_frame_equal(d["edges"], d2["edges"])
    pd.testing.assert_frame_equal(d["pairs"][["u", "v"]], d2["pairs"][["u", "v"]])
    assert d2["pairs"].label.sum() == 0

def test_labels_ignore_matches_beyond_the_horizon(data, d):
    """Matches after t + 30 days must not change anything, labels included."""
    m, n, _ = data
    d3 = build_cutoff(m[m.date <= T + pd.Timedelta(days=HORIZON)], n, T, with_pair_features=False)
    pd.testing.assert_frame_equal(d["nodes"], d3["nodes"])
    pd.testing.assert_frame_equal(d["pairs"], d3["pairs"])

# ---------------------------------------------------------------- whole dataset
def test_positive_counts_per_split_match_proposal(data):
    m, n, _ = data
    tot = {"train": 0, "val": 0, "test": 0}
    for t in CUTOFF:
        r = build_cutoff(m, n, t, with_pair_features=False)
        tot[r["split"]] += r["n_positive"]
    assert tot == {"train": 2810, "val": 541, "test": 1489}

# ---------------------------------------------------------------- hook for Orang 2 (pair features)
def test_pair_features_are_complete_and_valid(data):
    """All candidate pairs must have complete pair-feature values."""
    m, n, _ = data
    r = build_cutoff(m, n, T, with_pair_features=True)
    p = r["pairs"]

    # Semua fitur pasangan harus tersedia.
    assert all(c in p.columns for c in PAIR_FEATURES)

    # Jumlah kandidat pasangan harus sesuai dengan jumlah active players.
    k = r["n_active"]
    assert len(p) == k * (k - 1) // 2

    # Tidak boleh ada nilai kosong pada fitur pasangan.
    assert not p[PAIR_FEATURES].isna().any().any()

    # Nilai fitur indikator harus berupa 0 atau 1.
    for col in ["same_home_country", "home_country_unknown"]:
        assert set(p[col].unique()).issubset({0, 1})