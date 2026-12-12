"""Perbandingan dua model (Logistic Regression vs GraphSAGE) dari berkas skor.

Semua fungsi menerima DataFrame skor berkolom [cutoff, u, v, label, score] untuk SEMUA
pasangan kandidat dari cutoff yang dipakai (yang punya positif). Metrik dasar (AP,
ROC-AUC, P/R/F1) tetap dihitung oleh `src.evaluate`; modul ini menambahkan:

* `selaraskan`            : memastikan kedua model dinilai pada kandidat dan label yang sama
* `tabel_ap`, `uji_berpasangan` : AP per cutoff dan uji selisih antar-cutoff (bootstrap + Wilcoxon)
* `tandai_pernah_bertemu`, `tabel_jenis_pasangan` : AP pada pasangan yang baru pertama bertemu
                                                   vs yang sudah pernah bertemu
* `pr_at_k`               : Precision@K dan Recall@K (opsional untuk kelompok positif tertentu)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .data import split_dari
from .evaluate import ap_per_cutoff

KOLOM_SKOR = ["cutoff", "u", "v", "label", "score"]

# ------------------------------------------------------------------ memuat dan menyamakan
def muat_skor(path) -> pd.DataFrame:
    """Baca berkas skor Parquet dan pastikan kolomnya lengkap."""
    d = pd.read_parquet(path)
    kurang = set(KOLOM_SKOR) - set(d.columns)
    if kurang:
        raise ValueError(f"{Path(path).name}: kolom {sorted(kurang)} tidak ada (ditemukan {list(d.columns)})")
    return d[KOLOM_SKOR].assign(cutoff=lambda x: pd.to_datetime(x.cutoff)).reset_index(drop=True)

def selaraskan(skor: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Samakan semua model pada kandidat model pertama (acuan).

    Cutoff yang tidak ada pada acuan (mis. cutoff tanpa positif yang ikut tersimpan) dibuang.
    Error jika pasangan atau label berbeda. Urutan baris semua model dibuat sama dengan acuan.
    """
    nama = list(skor)
    acuan = skor[nama[0]].reset_index(drop=True)
    cutoff_acuan = acuan.cutoff.unique()
    hasil = {nama[0]: acuan}
    for k in nama[1:]:
        d = skor[k]
        d = d[d.cutoff.isin(cutoff_acuan)]
        if len(d) != len(acuan):
            raise ValueError(f"{k}: {len(d):,} pasangan, acuan {nama[0]} {len(acuan):,}. Kandidat harus sama.")
        g = acuan[["cutoff", "u", "v", "label"]].merge(
            d, on=["cutoff", "u", "v"], how="left", suffixes=("", "_lain"), validate="one_to_one")
        if g.score.isna().any():
            raise ValueError(f"{k}: {int(g.score.isna().sum()):,} pasangan acuan tidak punya skor")
        if (g.label != g.label_lain).any():
            raise ValueError(f"{k}: label berbeda dari acuan")
        hasil[k] = g[KOLOM_SKOR]
    return hasil

# ------------------------------------------------------------------ AP per cutoff dan uji berpasangan
def tabel_ap(skor: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """AP per cutoff: indeks = cutoff, kolom = model. Cutoff tanpa positif dilewati."""
    return pd.DataFrame({nama: ap_per_cutoff(d) for nama, d in skor.items()})

def uji_berpasangan(ap_a: pd.Series, ap_b: pd.Series, n_boot: int = 10_000, seed: int = 42) -> dict:
    """Bandingkan dua deret AP per cutoff (indeks sama). Selisih = b - a, positif berarti b lebih baik.

    * CI 95% : bootstrap persentil dengan menarik ulang CUTOFF (bukan pasangan)
    * Wilcoxon signed-rank dua sisi (eksak untuk n kecil). Dengan n cutoff kecil dayanya terbatas:
      p terkecil yang mungkin = 2 / 2^n (n = 5 -> 0,0625; n = 10 -> 0,0020).
    """
    diff = (ap_b - ap_a).dropna()
    n = len(diff)
    rng = np.random.default_rng(seed)
    boot = rng.choice(diff.to_numpy(), size=(n_boot, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    nol = bool((diff == 0).all())
    p = 1.0 if nol else float(wilcoxon(diff, alternative="two-sided").pvalue)
    return {"n_cutoff": n, "AP_a": float(ap_a.loc[diff.index].mean()), "AP_b": float(ap_b.loc[diff.index].mean()),
            "selisih_rata2": float(diff.mean()), "ci95_bawah": float(lo), "ci95_atas": float(hi),
            "b_lebih_tinggi_di": int((diff > 0).sum()), "p_wilcoxon": p,
            "rasio_AP_b_per_a": float(ap_b.loc[diff.index].mean() / ap_a.loc[diff.index].mean())}

# ------------------------------------------------------------------ jenis pasangan
def tandai_pernah_bertemu(df: pd.DataFrame, dataset_dir) -> pd.DataFrame:
    """Tambah kolom bool `pernah_bertemu`: pasangan sudah punya sisi di graf riwayat pada cutoff-nya.

    Sumber: dataset_temporal/<split>/<cutoff>/edges.parquet (hanya pertandingan sampai cutoff).
    """
    flag = pd.Series(False, index=df.index)
    for t, g in df.groupby("cutoff"):
        t = pd.Timestamp(t)
        f = Path(dataset_dir) / split_dari(t) / t.strftime("%Y-%m-%d") / "edges.parquet"
        e = pd.read_parquet(f, columns=["u", "v"])
        flag.loc[g.index] = pd.MultiIndex.from_frame(g[["u", "v"]]).isin(pd.MultiIndex.from_frame(e[["u", "v"]]))
    return df.assign(pernah_bertemu=flag)

def tabel_jenis_pasangan(skor: dict[str, pd.DataFrame], kolom: str = "pernah_bertemu") -> pd.DataFrame:
    """AP rata-rata per cutoff pada tiap kelompok (ranking hanya di dalam kelompok itu).

    `prevalensi` = rata-rata proporsi positif per cutoff pada kelompok = AP pengurut acak.
    """
    baris = []
    for nama, d in skor.items():
        for nilai, label in ((False, "belum pernah bertemu"), (True, "pernah bertemu")):
            sub = d[d[kolom] == nilai]
            ap = ap_per_cutoff(sub)
            prev = sub.groupby("cutoff").label.mean()
            prev = prev[prev > 0]
            baris.append({"model": nama, "kelompok": label, "n_cutoff": len(ap),
                          "positif": int(sub.label.sum()), "kandidat": len(sub),
                          "prevalensi": float(prev.mean()), "AP_rata2": float(ap.mean()),
                          "AP_per_prevalensi": float(ap.mean() / prev.mean())})
    return pd.DataFrame(baris)

# ------------------------------------------------------------------ Precision@K dan Recall@K
def pr_at_k(df: pd.DataFrame, ks=(10, 25, 50, 100, 200), positif_khusus: pd.Series | None = None) -> pd.DataFrame:
    """Precision@K dan Recall@K, dirata-ratakan per cutoff (cutoff tanpa positif dilewati).

    Ranking selalu atas SEMUA kandidat cutoff itu. Bila `positif_khusus` (bool, indeks sama dengan df)
    diberikan, hanya positif dalam kelompok itu yang dihitung (mis. pertemuan pertama):
    recall = bagian positif kelompok itu yang masuk K teratas; precision = bagian K teratas yang
    merupakan positif kelompok itu.
    """
    hasil = {k: {"precision": [], "recall": []} for k in ks}
    for _, g in df.groupby("cutoff"):
        y = g.label.to_numpy().astype(int)
        if positif_khusus is not None:
            y = y * positif_khusus.loc[g.index].to_numpy().astype(int)
        total = y.sum()
        if total == 0:
            continue
        urut = np.argsort(-g.score.to_numpy(), kind="stable")
        kum = np.cumsum(y[urut])
        for k in ks:
            tp = kum[min(k, len(g)) - 1]
            hasil[k]["precision"].append(tp / k)
            hasil[k]["recall"].append(tp / total)
    return pd.DataFrame({"K": list(ks),
                         "precision_at_K": [np.mean(hasil[k]["precision"]) for k in ks],
                         "recall_at_K": [np.mean(hasil[k]["recall"]) for k in ks],
                         "n_cutoff": [len(hasil[k]["recall"]) for k in ks]})