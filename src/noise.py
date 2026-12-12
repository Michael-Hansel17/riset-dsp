"""Mix noise into a clip at a given signal-to-noise ratio.

Signal power is measured on the ACTIVE part of the clip: the mean power of the 20 ms frames whose
energy is within 30 dB of the loudest frame. Otherwise a short footstep in a silent clip would get
far too little noise. Noise power is measured on the noise segment actually added.
"""
import numpy as np

from . import config as C


def active_power(x, sr, threshold_db=C.ACTIVE_THRESHOLD_DB):
    n = max(1, int(C.ACTIVE_FRAME_S * sr))
    m = len(x) // n
    if m == 0:
        return float(np.mean(x.astype(np.float64) ** 2))
    e = np.mean(x[:m * n].astype(np.float64).reshape(m, n) ** 2, axis=1)
    active = e >= e.max() * 10 ** (-threshold_db / 10)
    return float(e[active].mean())


def noise_segment(d, n, rng):
    if len(d) < n:
        d = np.tile(d, int(np.ceil(n / len(d))))
    s = rng.randint(0, len(d) - n + 1)
    return d[s:s + n]


def mix(x, d, snr_db, sr, rng=None):
    """Return (x + scaled noise, scaled noise) with 10 log10(P_active(x) / P(noise)) = snr_db."""
    rng = rng or np.random.RandomState(0)
    d = noise_segment(d, len(x), rng).astype(np.float64)
    ps, pn = active_power(x, sr), np.mean(d ** 2)
    if pn <= 0:
        return x.copy(), np.zeros_like(x)
    d = d * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return (x + d).astype(np.float32), d.astype(np.float32)


def measured_snr(x, scaled_noise, sr):
    return 10 * np.log10(active_power(x, sr) / np.mean(scaled_noise.astype(np.float64) ** 2))
