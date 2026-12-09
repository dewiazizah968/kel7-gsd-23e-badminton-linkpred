"""Symmetric pair features computed strictly from matches available at cutoff t."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PAIR_FEATURES


def pair_features(m: pd.DataFrame, n: pd.DataFrame, t, pairs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per input pair with the five configured pair features.

    Historical features use only rows with date <= t. `pairs` must contain
    columns u and v; pair order is canonicalised so A-B and B-A are identical.
    """
    t = pd.Timestamp(t)
    required_m = {"date", "u", "v", "node_a", "node_b", "winner"}
    missing = required_m - set(m.columns)
    if missing:
        raise ValueError(f"matches missing required columns: {sorted(missing)}")
    if not {"u", "v"}.issubset(pairs.columns):
        raise ValueError("pairs must contain columns 'u' and 'v'")
    if "home_country_kaggle" not in n.columns:
        raise ValueError("nodes must contain 'home_country_kaggle'")

    out = pairs[["u", "v"]].copy()
    a = out.u.to_numpy()
    b = out.v.to_numpy()
    swap = a > b
    out.loc[swap, ["u", "v"]] = out.loc[swap, ["v", "u"]].to_numpy()

    h = m.loc[m.date <= t].copy()
    
    # Number and most recent date of historical meetings for each unordered pair.
    pc = (h.groupby(["u", "v"], sort=False)
            .agg(match_count=("date", "size"), last_meeting=("date", "max")))
    key = pd.MultiIndex.from_frame(out[["u", "v"]])
    hist = pc.reindex(key)
    out["match_count"] = hist.match_count.fillna(0).to_numpy(dtype=float)
    days = (t - pd.to_datetime(hist.last_meeting)).dt.days
    max_days = float((t - h.date.min()).days)
    out["days_since_last_meeting"] = days.fillna(max_days).to_numpy(dtype=float)

    # Win rate is calculated per player from their own historical match rows.
    long = pd.concat([
        pd.DataFrame({"player": h.node_a, "win": (h.winner == 1).astype(float)}),
        pd.DataFrame({"player": h.node_b, "win": (h.winner == 2).astype(float)}),
    ], ignore_index=True)
    win_rate = long.groupby("player").win.mean()
    out["abs_win_rate_diff"] = (
        out.u.map(win_rate) - out.v.map(win_rate)
    ).abs().fillna(0).to_numpy(dtype=float)

    country = n.drop_duplicates("node_id").set_index("node_id").home_country_kaggle
    cu, cv = out.u.map(country), out.v.map(country)
    unknown = cu.isna() | cv.isna()
    out["same_home_country"] = ((cu == cv) & ~unknown).astype("int8")
    out["home_country_unknown"] = unknown.astype("int8")

    # Keep a strict, stable output contract.
    return out[["u", "v"] + PAIR_FEATURES].reset_index(drop=True)
