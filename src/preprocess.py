"""The same preprocessing for every model and every dataset:

1. trim leading and trailing zeros (padding is not sound),
2. keep the loudest W-second window (a clip shorter than W is repeated, never zero-padded),
3. resample to the target rate with a polyphase anti-aliasing filter,
4. scale to the same RMS level (last, because resampling removes energy above Nyquist).
"""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import config as C


def read_mono(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def trim_zeros(x):
    nz = np.flatnonzero(x)
    return x[nz[0]:nz[-1] + 1] if len(nz) else x[:0]


def repeat_to(x, n):
    """Repeat a short clip until it has n samples (no zero padding)."""
    if len(x) == 0:
        return np.zeros(n, dtype=np.float32)
    return np.tile(x, int(np.ceil(n / len(x))))[:n]


def loudest_window(x, sr, W, hop_s=0.01):
    """The W-second window with the most energy. Clips shorter than W are repeated."""
    n = int(round(W * sr))
    if len(x) <= n:
        return repeat_to(x, n)
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    hop = max(1, int(hop_s * sr))
    starts = np.arange(0, len(x) - n + 1, hop)
    s = int(starts[np.argmax(c[starts + n] - c[starts])])
    return x[s:s + n]


def resample(x, sr, target_sr):
    if sr == target_sr:
        return x.astype(np.float32)
    g = gcd(int(sr), int(target_sr))
    return resample_poly(x, target_sr // g, sr // g).astype(np.float32)


def normalise_rms(x, target_db=C.RMS_TARGET_DB):
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2))
    if rms < 1e-9:                     # silent clip: leave it, do not amplify numerical noise
        return x
    return (x * (10 ** (target_db / 20) / rms)).astype(np.float32)


def preprocess(x, sr, W, target_sr=C.SR):
    y = trim_zeros(x)
    y = loudest_window(y, sr, W)
    y = resample(y, sr, target_sr)
    n = int(round(W * target_sr))
    y = y[:n] if len(y) >= n else repeat_to(y, n)
    return normalise_rms(y)


def zero_share(x, eps=1e-6):
    return float(np.mean(np.abs(x) < eps))
