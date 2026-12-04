"""Metrik dan analisis statistik (bagian 8).

- macro-F1 = rata-rata F1 kelima kelas.
- Selang kepercayaan memakai bootstrap per klip (10.000 pengulangan) atas prediksi seluruh fold uji.
  Bila ada beberapa seed, macro-F1 tiap sampel bootstrap = rata-rata macro-F1 antar seed pada
  klip yang sama (seed tidak di-bootstrap; ia hanya dirata-rata).
- B dinyatakan lebih baik hanya bila selang selisih tidak memuat 0 DAN selisih >= 2 poin.
"""
import numpy as np

from . import konfig as K

NK = len(K.KELAS)


def macro_f1(y, p, n_kelas=NK):
    y, p = np.asarray(y), np.asarray(p)
    f = []
    for k in range(n_kelas):
        tp = np.sum((p == k) & (y == k)); fp = np.sum((p == k) & (y != k)); fn = np.sum((p != k) & (y == k))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def recall_per_kelas(y, p, n_kelas=NK):
    y, p = np.asarray(y), np.asarray(p)
    return {K.KELAS[k]: (float(np.mean(p[y == k] == k)) if np.any(y == k) else float("nan"), int(np.sum(y == k)))
            for k in range(n_kelas)}


def matriks_kebingungan(y, p, n_kelas=NK):
    m = np.zeros((n_kelas, n_kelas), dtype=int)
    np.add.at(m, (np.asarray(y), np.asarray(p)), 1)
    return m


def laju_alarm_lolos(y, p):
    latar = K.KELAS.index("latar")
    y, p = np.asarray(y), np.asarray(p)
    alarm = float(np.mean(p[y == latar] != latar)) if np.any(y == latar) else float("nan")
    lolos = float(np.mean(p[y != latar] == latar)) if np.any(y != latar) else float("nan")
    return alarm, lolos


def _f1_batch(y, P, idx, n_kelas=NK):
    """Macro-F1 untuk banyak sampel bootstrap sekaligus. P: (seed, n), idx: (B, n) -> (B,) rata-rata antar seed."""
    yb = y[idx]                                            # (B, n)
    hasil = np.zeros(idx.shape[0])
    for s in range(P.shape[0]):
        pb = P[s][idx]
        f = np.zeros((idx.shape[0], n_kelas))
        for k in range(n_kelas):
            tp = np.sum((pb == k) & (yb == k), axis=1)
            fp = np.sum((pb == k) & (yb != k), axis=1)
            fn = np.sum((pb != k) & (yb == k), axis=1)
            d = 2 * tp + fp + fn
            f[:, k] = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
        hasil += f.mean(axis=1)
    return hasil / P.shape[0]


def bootstrap_f1(y, P, tingkat=0.95, n=K.N_BOOTSTRAP, seed=0, potongan=500):
    """Selang bootstrap per klip untuk macro-F1 satu model. P: (n_klip,) atau (seed, n_klip)."""
    y = np.asarray(y); P = np.atleast_2d(P)
    rng = np.random.RandomState(seed)
    v = np.concatenate([_f1_batch(y, P, rng.randint(0, len(y), (min(potongan, n - i), len(y))))
                        for i in range(0, n, potongan)])
    a = (1 - tingkat) / 2
    titik = float(np.mean([macro_f1(y, p) for p in P]))
    return titik, float(np.quantile(v, a)), float(np.quantile(v, 1 - a))


def bootstrap_selisih(y, PB, PX, tingkat=0.95, n=K.N_BOOTSTRAP, seed=0, potongan=500):
    """Selang bootstrap per klip untuk selisih macro-F1 (B - X), klip yang sama untuk kedua model."""
    y = np.asarray(y); PB = np.atleast_2d(PB); PX = np.atleast_2d(PX)
    rng = np.random.RandomState(seed)
    v = []
    for i in range(0, n, potongan):
        idx = rng.randint(0, len(y), (min(potongan, n - i), len(y)))
        v.append(_f1_batch(y, PB, idx) - _f1_batch(y, PX, idx))
    v = np.concatenate(v)
    a = (1 - tingkat) / 2
    titik = float(np.mean([macro_f1(y, p) for p in PB]) - np.mean([macro_f1(y, p) for p in PX]))
    return titik, float(np.quantile(v, a)), float(np.quantile(v, 1 - a))


def putusan(selisih, bawah, atas, ambang=K.AMBANG_SELISIH):
    if bawah > 0 and selisih >= ambang:
        return "B lebih baik"
    if atas < 0 and -selisih >= ambang:
        return "B lebih rendah"
    return "tidak dapat dibedakan"


TINGKAT_E1 = 0.95
TINGKAT_E2 = 1 - 0.05 / 3      # Bonferroni untuk tiga perbandingan = 98,3 %
