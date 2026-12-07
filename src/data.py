"""Data loading and temporal helpers shared by all notebooks.

Anti-leakage rule (read this before building anything per cutoff):
    * `edges_unique.csv` summarises ALL matches up to July 2026. Use it only for
      static network analysis (EDA). It must never feed a graph at cutoff t.
    * A graph, feature or label at cutoff t is built from `matches_clean.csv`
      through `history(m, t)` / `history_edges(m, t)` (date <= t). Labels come
      only from matches in (t, t + HORIZON].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (AKTIF_HARI, CUTOFF, DATA_DIR, DISIPLIN, H_RECENT, HORIZON,
                     MERGE_NODES, N_NEG_EDA, SEED, SPLIT)


# ------------------------------------------------------------------ loading
def load_data(data_dir=DATA_DIR, merge: bool = False, disiplin=DISIPLIN):
    """Return (matches, nodes, edges) read from the committed CSV files.

    merge=False reproduces the numbers in the proposal/EDA (2,991 nodes).
    merge=True  applies config.MERGE_NODES (2,990 nodes) and recomputes the
                node counts and the unique-pair table; use it for modelling.
    """
    m = pd.read_csv(f"{data_dir}/matches_clean.csv", parse_dates=["date"])
    n = pd.read_csv(f"{data_dir}/nodes_players.csv", parse_dates=["first_match", "last_match"])
    e = pd.read_csv(f"{data_dir}/edges_unique.csv", parse_dates=["first_date", "last_date"])

    m = m[m.discipline.isin(disiplin)].reset_index(drop=True)
    n = n[n.discipline.isin(disiplin)].reset_index(drop=True)
    e = e[e.discipline.isin(disiplin)].reset_index(drop=True)
    n = n.drop(columns=[c for c in n.columns if n[c].isna().all()])   # e.g. manual_country_iso3

    if merge and MERGE_NODES:
        m, n, e = apply_merge(m, n, MERGE_NODES, disiplin[0])
    return m, n, e


def apply_merge(m, n, mapping, disc="MS"):
    """Merge duplicate nodes. mapping = {node to remove: node to keep}."""
    m = m.copy()
    for col in ("node_a", "node_b"):
        m[col] = m[col].replace(mapping)
    a, b = m.node_a.to_numpy(), m.node_b.to_numpy()
    m["u"] = np.where(a < b, a, b)
    m["v"] = np.where(a < b, b, a)

    n = n.copy()
    for old, new in mapping.items():
        if old not in set(n.node_id) or new not in set(n.node_id):
            raise KeyError(f"merge {old} -> {new}: node not found")
        both = n[n.node_id.isin([old, new])]
        keep = n.node_id == new
        n.loc[keep, "n_matches"] = both.n_matches.sum()
        n.loc[keep, "first_match"] = both.first_match.min()
        n.loc[keep, "last_match"] = both.last_match.max()
        n = n[n.node_id != old]
    n = n.reset_index(drop=True)

    e = (m.groupby(["u", "v"])
          .agg(match_count=("date", "size"), first_date=("date", "min"), last_date=("date", "max"))
          .reset_index())
    e.insert(0, "discipline", disc)
    return m, n, e


# ------------------------------------------------------------------ temporal helpers
def split_dari(t):
    for nama, (a, b) in SPLIT.items():
        if pd.Timestamp(a) <= t <= pd.Timestamp(b):
            return nama


def history(m, t):
    """All matches up to and including cutoff t. The ONLY legal source for features at t."""
    return m[m.date <= t]


def history_edges(m, t):
    """Unique pairs met up to t, with match_count and last_date (undirected, u < v)."""
    h = history(m, t)
    return (h.groupby(["u", "v"])
             .agg(match_count=("date", "size"), last_date=("date", "max"))
             .reset_index())


def active_players(m, t, aktif_hari=AKTIF_HARI):
    """Players with >= 1 match in (t - aktif_hari, t]."""
    w = m[(m.date <= t) & (m.date > t - pd.Timedelta(days=aktif_hari))]
    return set(w.node_a) | set(w.node_b)


def positive_pairs(m, t, aktif, horizon=HORIZON):
    """Pairs of ACTIVE players that meet in (t, t + horizon]. Returns (positives, all_future_pairs)."""
    f = m[(m.date > t) & (m.date <= t + pd.Timedelta(days=horizon))]
    semua = set(zip(f.u, f.v))
    return {p for p in semua if p[0] in aktif and p[1] in aktif}, semua


# ------------------------------------------------------------------ cutoff table (used by EDA)
def tabel_cutoff(m, d="MS"):
    """One row per monthly cutoff: active players, candidate pairs, positives, ..."""
    x = m[m.discipline == d]
    baris = []
    for t in CUTOFF:
        aktif = active_players(x, t)
        pos, semua = positive_pairs(x, t, aktif)
        h = x[x.date <= t]
        riwayat = set(zip(h.u, h.v))
        k = len(aktif)
        baris.append({"disiplin": d, "cutoff": t, "split": split_dari(t), "aktif": k,
                      "kandidat": k * (k - 1) // 2, "positif": len(pos), "positif_semua": len(semua),
                      "positif_pernah_bertemu": len(pos & riwayat)})
    out = pd.DataFrame(baris)
    out["rasio_neg_pos"] = np.where(out.positif > 0,
                                    (out.kandidat - out.positif) / out.positif.replace(0, np.nan), np.nan)
    return out


# ------------------------------------------------------------------ sampled pairs (used by EDA)
def contoh_pasangan(m, n, d="MS", n_neg=N_NEG_EDA, seed=SEED):
    """Positives + `n_neg` random negatives per cutoff, with pair features (EDA only).

    Columns follow the proposal names: match_count, days_since_last_meeting,
    abs_win_rate_diff, same_home_country, home_country_unknown (+ laga_90hari).
    """
    rng = np.random.default_rng(seed)
    negara = n.set_index("node_id").home_country_kaggle.to_dict()
    h90 = pd.Timedelta(days=H_RECENT)
    x = m[m.discipline == d]
    lang = pd.concat([
        pd.DataFrame({"p": x.node_a, "date": x.date, "menang": (x.winner == 1).astype(int)}),
        pd.DataFrame({"p": x.node_b, "date": x.date, "menang": (x.winner == 2).astype(int)}),
    ])
    out = []
    for t in CUTOFF:
        aktif_set = active_players(x, t)
        aktif = np.array(sorted(aktif_set))
        pos, _ = positive_pairs(x, t, aktif_set)
        if not pos:
            continue
        i = rng.integers(0, len(aktif), size=(n_neg * 2, 2))
        i = i[i[:, 0] != i[:, 1]]
        neg = {tuple(sorted((aktif[a], aktif[b]))) for a, b in i}
        # sort first: iteration order of a set of strings changes between Python processes
        # (hash randomisation), which would make the sample differ on every run.
        neg = sorted(neg - pos)
        if len(neg) > n_neg:
            neg = [neg[j] for j in rng.choice(len(neg), n_neg, replace=False)]
        df = pd.DataFrame(sorted(pos) + neg, columns=["u", "v"])
        df["label"] = [1] * len(pos) + [0] * len(neg)

        h = x[x.date <= t]
        pc = h.groupby(["u", "v"]).agg(mc=("date", "size"), terakhir=("date", "max"))
        pc = pc.reindex(pd.MultiIndex.from_frame(df[["u", "v"]]))
        df["match_count"] = pc.mc.fillna(0).values
        df["days_since_last_meeting"] = (t - pc.terakhir).dt.days.values   # NaN if never met (EDA); builder must fill

        l = lang[lang.date <= t]
        wr = l.groupby("p").menang.mean()
        df["abs_win_rate_diff"] = (df.u.map(wr) - df.v.map(wr)).abs()
        a90 = lang[(lang.date <= t) & (lang.date > t - h90)].groupby("p").size()
        df["laga_90hari"] = df.u.map(a90).fillna(0) + df.v.map(a90).fillna(0)

        cu, cv = df.u.map(negara), df.v.map(negara)
        df["home_country_unknown"] = (cu.isna() | cv.isna()).astype(int)
        df["same_home_country"] = ((cu == cv) & cu.notna()).astype(int)
        df["disiplin"], df["cutoff"] = d, t
        out.append(df)
    return pd.concat(out, ignore_index=True)
