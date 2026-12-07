"""One evaluation function for BOTH models (GraphSAGE and Logistic Regression).

Input: DataFrame with columns  cutoff, label, score  (score = probability or logit;
only the ranking matters for AP / ROC-AUC) for ALL candidate pairs of the split.

Definitions (proposal, step 9)
    * Average Precision (main metric): computed per cutoff, then averaged.
      Cutoffs without positives are skipped (AP undefined).
    * ROC-AUC: per cutoff, then averaged.
    * Precision / Recall / F1: pooled over the whole split at one threshold,
      chosen on the VALIDATION split (`best_f1_threshold`) and reused on test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def _per_cutoff(df, fn):
    vals = {}
    for t, g in df.groupby("cutoff"):
        if g.label.sum() == 0 or g.label.sum() == len(g):
            continue
        vals[t] = fn(g.label.to_numpy(), g.score.to_numpy())
    return pd.Series(vals, dtype=float)


def ap_per_cutoff(df):
    return _per_cutoff(df, average_precision_score)


def auc_per_cutoff(df):
    return _per_cutoff(df, roc_auc_score)


def best_f1_threshold(df_val, n_grid=200):
    """Threshold maximising pooled F1 on the validation split (quantile grid of scores)."""
    s, y = df_val.score.to_numpy(), df_val.label.to_numpy()
    grid = np.unique(np.quantile(s, np.linspace(0.5, 1 - 1e-6, n_grid)))
    best, best_t = -1.0, float(grid[0])
    for th in grid:
        _, _, f, _ = precision_recall_fscore_support(y, s >= th, average="binary", zero_division=0)
        if f > best:
            best, best_t = f, float(th)
    return best_t


def evaluate(df, threshold=None):
    """Return a dict of metrics. Pass the validation threshold when evaluating test."""
    ap, auc = ap_per_cutoff(df), auc_per_cutoff(df)
    out = {"n_cutoff_dipakai": int(len(ap)), "AP_mean": ap.mean(), "AP_std": ap.std(ddof=0),
           "ROC_AUC_mean": auc.mean()}
    if threshold is not None:
        p, r, f, _ = precision_recall_fscore_support(df.label, df.score >= threshold,
                                                     average="binary", zero_division=0)
        out.update({"threshold": threshold, "precision": p, "recall": r, "f1": f})
    return out
