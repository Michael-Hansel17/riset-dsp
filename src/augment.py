"""Training augmentation, identical for every neural model: rain/wind noise at 5-20 dB, circular time
shift, mixup and SpecAugment. Augmentation noise comes only from noise clips of the TRAINING folds."""
import numpy as np
import torch

from . import config as C
from .noise import mix


def training_noise_bank(noise, train_folds):
    m = np.isin(noise["category"], C.NOISE_SEEN) & np.isin(noise["fold"], train_folds)
    return noise["X"][m]


def augment_waveforms(xb, yb, noise_bank, rng, n_classes, sr):
    """xb: (B, n) float32, yb: (B,) int. Returns (augmented waveforms, soft targets (B, n_classes))."""
    xb = xb.copy()
    for i in range(len(xb)):
        if len(noise_bank) and rng.rand() < C.NOISE_P:
            d = noise_bank[rng.randint(len(noise_bank))]
            xb[i] = mix(xb[i], d, rng.uniform(*C.AUGMENT_SNR_DB), sr, rng)[0]
        shift = rng.randint(-int(C.MAX_SHIFT * xb.shape[1]), int(C.MAX_SHIFT * xb.shape[1]) + 1)
        xb[i] = np.roll(xb[i], shift)
    t = np.eye(n_classes, dtype=np.float32)[yb]
    lam = rng.beta(C.MIXUP_ALPHA, C.MIXUP_ALPHA)
    perm = rng.permutation(len(xb))
    xb = lam * xb + (1 - lam) * xb[perm]
    t = lam * t + (1 - lam) * t[perm]
    return xb.astype(np.float32), t


def specaugment(spec, gen):
    """Frequency and time masking. spec: (B, T, F) or (B, 1, T, F); masked values = spectrogram mean."""
    s = spec.clone()
    v = s.view(s.shape[0], -1, s.shape[-2], s.shape[-1]) if s.dim() == 4 else s.unsqueeze(1)
    B, _, T, F = v.shape
    fill = v.mean()
    sa = C.SPECAUGMENT
    for b in range(B):
        for _ in range(sa["freq_masks"]):
            w = int(torch.randint(0, sa["freq_width"] + 1, (1,), generator=gen))
            f0 = int(torch.randint(0, max(1, F - w), (1,), generator=gen))
            v[b, :, :, f0:f0 + w] = fill
        for _ in range(sa["time_masks"]):
            w = int(torch.randint(0, min(sa["time_width"], T // 4) + 1, (1,), generator=gen))
            t0 = int(torch.randint(0, max(1, T - w), (1,), generator=gen))
            v[b, :, t0:t0 + w, :] = fill
    return v.view_as(s) if s.dim() == 4 else v.squeeze(1)
