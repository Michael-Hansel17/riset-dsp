"""Model E, the lower bound: log-mel statistics + logistic regression, trained from scratch.

Features: mean and standard deviation over time of 64 log-mel bands (kaldi fbank, 25 ms / 10 ms) -> 128
values, standardised. Multinomial logistic regression with balanced class weights; the regularisation C
is chosen on the validation fold of each round (config.E_C_GRID).
"""
import numpy as np
import torch
import torchaudio.compliance.kaldi as ta_kaldi
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config as C
from ..metrics import macro_f1


def logmel_features(X):
    out = []
    for x in X:
        fb = ta_kaldi.fbank(torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0) * 2 ** 15,
                            num_mel_bins=64, sample_frequency=C.SR, frame_length=25, frame_shift=10)
        out.append(torch.cat([fb.mean(0), fb.std(0)]).numpy())
    return np.stack(out)


def fit_E(F_train, y_train, F_val, y_val, seed=0):
    best = None
    for c in C.E_C_GRID:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000,
                                                               random_state=seed))
        m.fit(F_train, y_train)
        f = macro_f1(y_val, m.predict(F_val))
        if best is None or f > best[0]:
            best = (f, c, m)
    return best[2], dict(C=best[1], val_f1=best[0])


def n_parameters(n_classes, n_features=128):
    """Logistic regression weights + biases + scaler mean and scale."""
    return n_features * n_classes + n_classes + 2 * n_features
