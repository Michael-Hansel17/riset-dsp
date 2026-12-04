"""Augmentasi yang dikunci untuk semua model (bagian 4): derau rain/wind 5-20 dB, geser waktu,
mixup, SpecAugment. Derau augmentasi hanya diambil dari klip derau fold LATIH (tidak bocor ke uji)."""
import numpy as np
import torch

from . import konfig as K
from .derau import campur

P_DERAU = 0.5


def derau_latih(derau, folds_latih):
    m = np.isin(derau["category"], K.DERAU_TERLIHAT) & np.isin(derau["fold"], folds_latih)
    return derau["X"][m]


def augmentasi_gelombang(xb, yb, bank_derau, rng, n_kelas=5, sr=K.SR):
    """xb: (B,n) float32 numpy, yb: (B,) int. Mengembalikan (x, target lunak (B,K))."""
    xb = xb.copy()
    for i in range(len(xb)):
        if len(bank_derau) and rng.rand() < P_DERAU:
            d = bank_derau[rng.randint(len(bank_derau))]
            xb[i] = campur(xb[i], d, rng.uniform(*K.SNR_AUGMENTASI), sr, rng)[0]
        geser = rng.randint(-int(K.GESER_MAKS * xb.shape[1]), int(K.GESER_MAKS * xb.shape[1]) + 1)
        xb[i] = np.roll(xb[i], geser)
    t = np.eye(n_kelas, dtype=np.float32)[yb]
    lam = rng.beta(K.MIXUP_ALPHA, K.MIXUP_ALPHA)
    perm = rng.permutation(len(xb))
    xb = lam * xb + (1 - lam) * xb[perm]
    t = lam * t + (1 - lam) * t[perm]
    return xb.astype(np.float32), t


def specaugment(spec, gen):
    """Masking frekuensi dan waktu. spec: (B,T,F) atau (B,1,T,F). Nilai yang ditutup = rata-rata spec."""
    s = spec.clone()
    v = s.view(s.shape[0], -1, s.shape[-2], s.shape[-1]) if s.dim() == 4 else s.unsqueeze(1)
    B, _, T, F = v.shape
    isi = v.mean()
    for b in range(B):
        for _ in range(K.SPECAUG["frek_mask"]):
            w = int(torch.randint(0, K.SPECAUG["frek_lebar"] + 1, (1,), generator=gen))
            f0 = int(torch.randint(0, max(1, F - w), (1,), generator=gen))
            v[b, :, :, f0:f0 + w] = isi
        for _ in range(K.SPECAUG["waktu_mask"]):
            w = int(torch.randint(0, min(K.SPECAUG["waktu_lebar"], T // 4) + 1, (1,), generator=gen))
            t0 = int(torch.randint(0, max(1, T - w), (1,), generator=gen))
            v[b, :, t0:t0 + w, :] = isi
    return v.view_as(s) if s.dim() == 4 else v.squeeze(1)
