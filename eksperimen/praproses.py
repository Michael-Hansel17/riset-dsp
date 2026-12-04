"""Praproses yang sama untuk semua model (bagian 3):

1. potong nol di awal dan akhir klip,
2. ambil satu jendela W detik dengan energi terbesar (klip lebih pendek dari W diulang, bukan diberi nol),
3. ubah ke 16 kHz,
4. samakan RMS antar klip (RMS_TARGET_DB).

Catatan urutan: RMS disamakan SETELAH resampling, supaya RMS akhir benar-benar sama
(resampling membuang energi di atas 8 kHz sehingga RMS sedikit berubah).
"""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import konfig as K


def baca_mono(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def potong_nol(x):
    nz = np.flatnonzero(x)
    return x[nz[0]:nz[-1] + 1] if len(nz) else x[:0]


def ulang_sampai(x, n):
    """Mengulang klip pendek sampai panjang n (tanpa sisipan nol)."""
    if len(x) == 0:
        return np.zeros(n, dtype=np.float32)
    k = int(np.ceil(n / len(x)))
    return np.tile(x, k)[:n]


def jendela_terkeras(x, sr, W, hop_s=0.01):
    """Jendela W detik dengan energi terbesar. Klip yang lebih pendek dari W diulang."""
    n = int(round(W * sr))
    if len(x) <= n:
        return ulang_sampai(x, n)
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    hop = max(1, int(hop_s * sr))
    awal = np.arange(0, len(x) - n + 1, hop)
    s = int(awal[np.argmax(c[awal + n] - c[awal])])
    return x[s:s + n]


def ke_sr(x, sr, sr_baru=K.SR):
    if sr == sr_baru:
        return x.astype(np.float32)
    g = gcd(int(sr), int(sr_baru))
    return resample_poly(x, sr_baru // g, sr // g).astype(np.float32)


def samakan_rms(x, target_db=K.RMS_TARGET_DB):
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2))
    if rms < 1e-9:
        return x
    return (x * (10 ** (target_db / 20) / rms)).astype(np.float32)


def praproses(x, sr, W, sr_baru=K.SR):
    y = potong_nol(x)
    y = jendela_terkeras(y, sr, W)
    y = ke_sr(y, sr, sr_baru)
    n = int(round(W * sr_baru))
    y = y[:n] if len(y) >= n else ulang_sampai(y, n)
    return samakan_rms(y)


def proporsi_nol(x, eps=1e-6):
    return float(np.mean(np.abs(x) < eps))
