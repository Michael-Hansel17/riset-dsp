"""Pencampuran derau pada SNR tertentu (E3, augmentasi, gerbang L7).

SNR dihitung pada JENDELA AKTIF klip (bagian 6, aturan E3): daya sinyal adalah rata-rata daya
bingkai 20 ms yang aktif, yaitu bingkai yang energinya tidak lebih dari AMBANG_AKTIF_DB di bawah
bingkai terkeras. Daya derau dihitung pada potongan derau yang benar-benar ditambahkan.
"""
import numpy as np

AMBANG_AKTIF_DB = 30.0
BINGKAI_S = 0.02


def daya_aktif(x, sr, ambang_db=AMBANG_AKTIF_DB):
    n = max(1, int(BINGKAI_S * sr))
    m = len(x) // n
    if m == 0:
        return float(np.mean(x.astype(np.float64) ** 2))
    e = np.mean(x[:m * n].astype(np.float64).reshape(m, n) ** 2, axis=1)
    aktif = e >= e.max() * 10 ** (-ambang_db / 10)
    return float(e[aktif].mean())


def potong_derau(d, n, rng):
    if len(d) < n:
        d = np.tile(d, int(np.ceil(n / len(d))))
    s = rng.randint(0, len(d) - n + 1)
    return d[s:s + n]


def campur(x, d, snr_db, sr, rng=None):
    """x + derau berskala sehingga 10 log10(P_aktif(x) / P(derau)) = snr_db. Mengembalikan (campuran, derau)."""
    rng = rng or np.random.RandomState(0)
    d = potong_derau(d, len(x), rng).astype(np.float64)
    ps, pd_ = daya_aktif(x, sr), np.mean(d ** 2)
    if pd_ <= 0:
        return x.copy(), np.zeros_like(x)
    d = d * np.sqrt(ps / (pd_ * 10 ** (snr_db / 10)))
    return (x + d).astype(np.float32), d.astype(np.float32)


def snr_terukur(x, derau_terskala, sr):
    return 10 * np.log10(daya_aktif(x, sr) / np.mean(derau_terskala.astype(np.float64) ** 2))
