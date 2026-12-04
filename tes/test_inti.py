r"""Tes kecil untuk fungsi inti: metrik, bootstrap, aturan keputusan, pembagian fold, praproses, derau.

    .venv\Scripts\python.exe -m pytest tes
"""
import numpy as np
import pytest
from sklearn.metrics import f1_score

from eksperimen import konfig as K
from eksperimen.derau import campur, snr_terukur
from eksperimen.praproses import jendela_terkeras, potong_nol, praproses, samakan_rms, ulang_sampai
from eksperimen.statistik import (_f1_batch, bootstrap_f1, bootstrap_selisih, laju_alarm_lolos, macro_f1,
                                  matriks_kebingungan, putusan)

NK = len(K.KELAS)
LATAR = K.KELAS.index("latar")


def _acak(n=200, benar=0.8, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, NK, n)
    p = np.where(rng.rand(n) < benar, y, rng.randint(0, NK, n))
    return y, p


# ---- metrik -----------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_macro_f1_sama_dengan_sklearn(seed):
    y, p = _acak(seed=seed)
    ref = f1_score(y, p, labels=range(NK), average="macro", zero_division=0)
    assert macro_f1(y, p) == pytest.approx(ref)


def test_macro_f1_sempurna_dan_kelas_hilang():
    y = np.arange(NK).repeat(3)
    assert macro_f1(y, y) == 1.0
    # kelas yang tidak pernah diprediksi dan tidak ada di data tetap dihitung F1 = 0
    assert macro_f1([0, 0], [0, 0]) == pytest.approx(1 / NK)


def test_f1_batch_sama_dengan_macro_f1():
    y, p = _acak()
    P = np.stack([p, np.roll(p, 1)])
    idx = np.random.RandomState(3).randint(0, len(y), (4, len(y)))
    harap = [np.mean([macro_f1(y[i], P[s][i]) for s in range(2)]) for i in idx]
    assert _f1_batch(y, P, idx) == pytest.approx(harap)


def test_matriks_kebingungan_dan_alarm_lolos():
    y = np.array([LATAR, LATAR, LATAR, 0, 1, 2, 3])
    p = np.array([LATAR, 0, LATAR, LATAR, 1, 2, 3])
    m = matriks_kebingungan(y, p)
    assert m.sum() == len(y) and m[LATAR, LATAR] == 2 and m[LATAR, 0] == 1
    alarm, lolos = laju_alarm_lolos(y, p)
    assert alarm == pytest.approx(1 / 3)      # 1 dari 3 klip latar membunyikan alarm
    assert lolos == pytest.approx(1 / 4)      # 1 dari 4 klip berisiko dianggap latar


# ---- bootstrap dan aturan keputusan -----------------------------------------------------
def test_bootstrap_memuat_titik_dan_dapat_diulang():
    y, p = _acak(n=300)
    t, lo, hi = bootstrap_f1(y, p, n=1000)
    assert lo < t < hi and 0 <= lo and hi <= 1
    assert bootstrap_f1(y, p, n=1000) == (t, lo, hi)


def test_bootstrap_selisih_model_identik_nol():
    y, p = _acak()
    t, lo, hi = bootstrap_selisih(y, p, p, n=500)
    assert t == 0 and lo == 0 and hi == 0


def test_bootstrap_selisih_model_jauh_lebih_baik():
    y, p_baik = _acak(n=400, benar=0.95, seed=1)
    p_buruk = np.where(np.random.RandomState(2).rand(400) < 0.4, y, (y + 1) % NK)
    t, lo, hi = bootstrap_selisih(y, p_baik, p_buruk, n=1000)
    assert lo > 0 and putusan(t, lo, hi) == "B lebih baik"


@pytest.mark.parametrize("selisih,bawah,atas,harap", [
    (0.05, 0.01, 0.09, "B lebih baik"),
    (0.015, 0.001, 0.03, "tidak dapat dibedakan"),   # selang tidak memuat 0 tetapi < 2 poin
    (0.05, -0.01, 0.11, "tidak dapat dibedakan"),    # >= 2 poin tetapi selang memuat 0
    (-0.04, -0.06, -0.01, "B lebih rendah"),
])
def test_aturan_keputusan(selisih, bawah, atas, harap):
    assert putusan(selisih, bawah, atas) == harap


def test_tingkat_bonferroni():
    from eksperimen.statistik import TINGKAT_E2
    assert TINGKAT_E2 == pytest.approx(1 - 0.05 / 3)


# ---- pembagian fold ---------------------------------------------------------------------
def test_pembagian_fold_tidak_tumpang_tindih_dan_uji_sekali():
    uji_semua = []
    for r in K.FOLDS:
        latih, val, uji = K.pembagian_fold(r)
        assert len(latih) == 3 and val not in latih and uji not in latih and val != uji
        assert sorted(latih + [val, uji]) == K.FOLDS
        uji_semua.append(uji)
    assert sorted(uji_semua) == K.FOLDS


# ---- praproses --------------------------------------------------------------------------
def test_potong_nol_dan_ulang():
    x = np.array([0, 0, 1, 2, 0, 3, 0], dtype=np.float32)
    assert potong_nol(x).tolist() == [1, 2, 0, 3]
    assert ulang_sampai(np.array([1, 2], dtype=np.float32), 5).tolist() == [1, 2, 1, 2, 1]


def test_jendela_terkeras_menemukan_letupan():
    sr = 1000
    x = np.zeros(5 * sr, dtype=np.float32)
    x[3200:3400] = 1.0
    w = jendela_terkeras(x, sr, 1.0)
    assert len(w) == sr and w.sum() == pytest.approx(200)


def test_praproses_panjang_dan_rms():
    sr = 44100
    t = np.arange(int(2.5 * sr)) / sr
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y = praproses(x, sr, 1.0)
    assert len(y) == K.SR
    rms_db = 20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    assert rms_db == pytest.approx(K.RMS_TARGET_DB, abs=0.01)
    assert np.all(samakan_rms(np.zeros(10, dtype=np.float32)) == 0)


# ---- derau ------------------------------------------------------------------------------
@pytest.mark.parametrize("snr", K.SNR_UJI)
def test_campur_mencapai_snr_target(snr):
    rng = np.random.RandomState(0)
    sr = K.SR
    x = (np.sin(2 * np.pi * 300 * np.arange(sr) / sr) * 0.5).astype(np.float32)
    d = rng.randn(3 * sr).astype(np.float32)
    campuran, d_skala = campur(x, d, snr, sr, rng=np.random.RandomState(1))
    assert snr_terukur(x, d_skala, sr) == pytest.approx(snr, abs=1e-3)
    assert np.allclose(campuran, x + d_skala, atol=1e-6)
