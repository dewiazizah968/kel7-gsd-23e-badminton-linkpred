"""Tes untuk src/compare.py (data sintetis kecil, cepat)."""
import numpy as np
import pandas as pd
import pytest

from src.compare import (pr_at_k, selaraskan, tabel_ap, tabel_jenis_pasangan, tandai_pernah_bertemu,
                         uji_berpasangan)

T = pd.Timestamp("2025-01-31")

def _skor(skor, label=None, cutoff=T):
    n = len(skor)
    return pd.DataFrame({"cutoff": cutoff, "u": [f"a{i}" for i in range(n)], "v": [f"b{i}" for i in range(n)],
                         "label": label if label is not None else [1, 0, 1, 0, 0, 0][:n], "score": skor})

def test_selaraskan_menyamakan_urutan_dan_membuang_cutoff_ekstra():
    a = _skor([0.9, 0.1, 0.8, 0.2, 0.3, 0.4])
    b = _skor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).iloc[::-1]                       # urutan dibalik
    ekstra = _skor([0.5] * 6, cutoff=pd.Timestamp("2025-02-28"))
    hasil = selaraskan({"A": a, "B": pd.concat([b, ekstra])})
    assert (hasil["B"].u.to_numpy() == hasil["A"].u.to_numpy()).all()
    assert hasil["B"].score.tolist() == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

def test_selaraskan_menolak_kandidat_atau_label_berbeda():
    a = _skor([0.9, 0.1, 0.8, 0.2, 0.3, 0.4])
    with pytest.raises(ValueError, match="Kandidat harus sama"):
        selaraskan({"A": a, "B": a.iloc[:5]})
    salah = a.assign(label=[0, 0, 0, 0, 0, 1])
    with pytest.raises(ValueError, match="label berbeda"):
        selaraskan({"A": a, "B": salah})

def test_uji_berpasangan_selisih_konstan_dan_identik():
    idx = pd.date_range("2025-07-31", periods=10, freq="ME")
    a = pd.Series(np.linspace(0.01, 0.05, 10), index=idx)
    r = uji_berpasangan(a, a + 0.01)
    assert r["b_lebih_tinggi_di"] == 10 and r["selisih_rata2"] == pytest.approx(0.01)
    assert r["ci95_bawah"] == pytest.approx(0.01) and r["p_wilcoxon"] < 0.01
    nol = uji_berpasangan(a, a)
    assert nol["selisih_rata2"] == 0 and nol["p_wilcoxon"] == 1.0

def test_uji_berpasangan_ci_memuat_rata_rata_dan_reproduksibel():
    idx = pd.date_range("2025-07-31", periods=10, freq="ME")
    rng = np.random.default_rng(1)
    a = pd.Series(rng.uniform(0.01, 0.05, 10), index=idx)
    b = a + rng.normal(0.005, 0.004, 10)
    r1, r2 = uji_berpasangan(a, b), uji_berpasangan(a, b)
    assert r1 == r2
    assert r1["ci95_bawah"] <= r1["selisih_rata2"] <= r1["ci95_atas"]

def test_pr_at_k_nilai_manual():
    # peringkat skor menurun: p0(1) p2(1) p5 p4 p3 p1  -> label urut = 1,1,0,0,0,0
    d = _skor([0.9, 0.1, 0.8, 0.2, 0.3, 0.4])
    r = pr_at_k(d, ks=(1, 2, 3)).set_index("K")
    assert r.loc[1, "precision_at_K"] == 1.0 and r.loc[1, "recall_at_K"] == 0.5
    assert r.loc[2, "precision_at_K"] == 1.0 and r.loc[2, "recall_at_K"] == 1.0
    assert r.loc[3, "precision_at_K"] == pytest.approx(2 / 3)

def test_pr_at_k_positif_khusus_dan_cutoff_tanpa_positif_dilewati():
    d = pd.concat([_skor([0.9, 0.1, 0.8, 0.2, 0.3, 0.4]),
                   _skor([0.5] * 6, label=[0] * 6, cutoff=pd.Timestamp("2025-02-28"))], ignore_index=True)
    khusus = pd.Series(False, index=d.index)
    khusus.iloc[2] = True                                                      # hanya positif p2 yang "khusus"
    r = pr_at_k(d, ks=(1, 2), positif_khusus=khusus).set_index("K")
    assert r.loc[1, "recall_at_K"] == 0.0 and r.loc[2, "recall_at_K"] == 1.0
    assert (r.n_cutoff == 1).all()

def test_tandai_pernah_bertemu_dan_tabel_jenis(tmp_path):
    folder = tmp_path / "val" / "2025-01-31"
    folder.mkdir(parents=True)
    pd.DataFrame({"u": ["a0", "a1", "a2"], "v": ["b0", "b1", "b2"], "match_count": [3, 1, 2]}).to_parquet(
        folder / "edges.parquet")
    d = tandai_pernah_bertemu(_skor([0.9, 0.1, 0.8, 0.2, 0.3, 0.4]), tmp_path)
    assert d.pernah_bertemu.tolist() == [True, True, True, False, False, False]
    t = tabel_jenis_pasangan({"M": d}).set_index(["model", "kelompok"])
    assert t.loc[("M", "pernah bertemu"), "positif"] == 2
    assert t.loc[("M", "belum pernah bertemu"), "positif"] == 0
    assert t.loc[("M", "pernah bertemu"), "AP_rata2"] == pytest.approx(1.0)

def test_tabel_ap_melewati_cutoff_tanpa_positif():
    d = pd.concat([_skor([0.9, 0.1, 0.8, 0.2, 0.3, 0.4]),
                   _skor([0.5] * 6, label=[0] * 6, cutoff=pd.Timestamp("2025-02-28"))], ignore_index=True)
    assert len(tabel_ap({"M": d})) == 1