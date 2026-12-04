"""Model E: log-mel + regresi logistik (batas bawah, dilatih dari nol).

Fitur: rata-rata dan simpangan baku tiap pita log-mel 64 pita (fbank kaldi, 25 ms / 10 ms)
sepanjang waktu -> 128 dimensi, distandarkan. Regresi logistik multinomial dengan bobot kelas
seimbang. C dipilih pada fold validasi dari C_KANDIDAT (pengganti "laju belajar" untuk model ini).
"""
import numpy as np
import torch
import torchaudio.compliance.kaldi as ta_kaldi
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import konfig as K
from ..statistik import macro_f1

C_KANDIDAT = [0.01, 0.1, 1.0, 10.0]


def fitur_logmel(X):
    out = []
    for x in X:
        fb = ta_kaldi.fbank(torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0) * 2 ** 15,
                            num_mel_bins=64, sample_frequency=K.SR, frame_length=25, frame_shift=10)
        out.append(torch.cat([fb.mean(0), fb.std(0)]).numpy())
    return np.stack(out)


def latih_E(Ftr, ytr, Fva, yva, seed=0):
    terbaik = None
    for C in C_KANDIDAT:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                                                               random_state=seed))
        m.fit(Ftr, ytr)
        f = macro_f1(yva, m.predict(Fva))
        if terbaik is None or f > terbaik[0]:
            terbaik = (f, C, m)
    return terbaik[2], dict(C=terbaik[1], f1_val=terbaik[0])
