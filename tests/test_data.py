import numpy as np
import pandas as pd
import pytest

from src.config import CUTOFF, HORIZON
from src.data import (apply_merge, history, history_edges, load_data, tabel_cutoff)
from src.evaluate import ap_per_cutoff, best_f1_threshold, evaluate


@pytest.fixture(scope="module")
def data():
    return load_data(merge=False)


def test_shapes_match_proposal(data):
    m, n, e = data
    assert (len(m), len(n), len(e)) == (28216, 2991, 19629)


def test_edges_recomputed_from_matches_equal_edges_file(data):
    m, n, e = data
    _, _, e2 = apply_merge(m, n, {})        # empty mapping = just recompute
    a = e.sort_values(["u", "v"]).reset_index(drop=True)[["u", "v", "match_count"]]
    b = e2.sort_values(["u", "v"]).reset_index(drop=True)[["u", "v", "match_count"]]
    pd.testing.assert_frame_equal(a, b)


def test_merge_wang_zheng_xing():
    m, n, e = load_data(merge=True)
    assert len(n) == 2990
    assert "N:wang zheng xing" not in set(n.node_id) | set(m.node_a) | set(m.node_b)
    r = n[n.node_id == "Q121297886"].iloc[0]
    assert r.n_matches == 82 and r.last_match == pd.Timestamp("2026-03-19")
    assert e.match_count.sum() == len(m)
    assert set(m.node_a) | set(m.node_b) <= set(n.node_id)


def test_positive_counts_match_proposal(data):
    m, _, _ = data
    tc = tabel_cutoff(m)
    pos = tc[tc.positif > 0].groupby("split", observed=True).positif.sum()
    assert pos.to_dict() == {"train": 2810, "val": 541, "test": 1489}


def test_history_has_no_future(data):
    m, _, _ = data
    for t in CUTOFF[::6]:
        assert history(m, t).date.max() <= t
        assert history_edges(m, t).last_date.max() <= t


def test_positives_come_only_from_label_window(data):
    m, _, _ = data
    from src.data import active_players, positive_pairs
    t = CUTOFF[20]
    pos, _ = positive_pairs(m, t, active_players(m, t))
    w = m[(m.date > t) & (m.date <= t + pd.Timedelta(days=HORIZON))]
    assert pos <= set(zip(w.u, w.v))


def test_evaluate_perfect_and_skips_cutoffs_without_positives():
    rng = np.random.default_rng(0)
    rows = []
    for t in pd.date_range("2025-01-31", periods=4, freq="ME"):
        y = np.r_[np.ones(5), np.zeros(95)] if t.month != 3 else np.zeros(100)   # March: no positives
        rows.append(pd.DataFrame({"cutoff": t, "label": y, "score": y + rng.normal(0, 0.01, 100)}))
    df = pd.concat(rows)
    assert len(ap_per_cutoff(df)) == 3
    res = evaluate(df, threshold=best_f1_threshold(df))
    assert res["AP_mean"] == pytest.approx(1.0) and res["f1"] > 0.95


def test_negative_sampling_is_reproducible_across_processes():
    """Same seed must give the same sample in different Python processes (hash randomisation)."""
    import os, subprocess, sys
    code = ("from src.data import load_data, contoh_pasangan;"
            "m,n,_=load_data();"
            "import hashlib;"
            "fp=contoh_pasangan(m,n,n_neg=100);"
            "print(hashlib.md5(fp[['u','v','label','cutoff']].to_csv().encode()).hexdigest())")
    outs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        outs.append(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                   env=env, check=True).stdout.strip())
    assert outs[0] == outs[1]
