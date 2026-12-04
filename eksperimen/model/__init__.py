"""Registri model A-E (bagian 5).

A: OpenBEATs-Base-i3 beku + head linear      B: OpenBEATs-Base-i3 fine-tune penuh
C: EAT Base fine-tune penuh                   D: PANNs Cnn14_16k fine-tune penuh
E: log-mel + regresi logistik (lihat eksperimen/model/logmel_lr.py)
"""
import torch.nn as nn

MODEL_SARAF = {"A", "B", "C", "D"}


def buat_backbone(kode, sr=16000):
    if kode in ("A", "B"):
        from .openbeats_model import OpenBEATs
        return OpenBEATs()
    if kode == "C":
        from .eat_model_wrap import EATBase
        return EATBase()
    if kode == "D":
        from .cnn14 import Cnn14, KONFIG
        from .. import konfig as K
        m = Cnn14(sr=sr)
        m.muat(K.BOBOT / KONFIG[sr]["berkas"])
        return m
    raise ValueError(kode)


class Klasifikasi(nn.Module):
    """backbone.fitur(wave) -> spektrogram; backbone.embed(spec) -> vektor; head -> logit 5 kelas."""

    def __init__(self, kode, n_kelas=5, sr=16000):
        super().__init__()
        self.kode = kode
        self.backbone = buat_backbone(kode, sr)
        self.beku = kode == "A"
        if self.beku:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.head = nn.Linear(self.backbone.dim, n_kelas)

    def fitur(self, wave):
        return self.backbone.fitur(wave)

    def forward(self, spec):
        return self.head(self.backbone.embed(spec))

    def train(self, mode=True):
        super().train(mode)
        if self.beku:
            self.backbone.eval()       # encoder beku: dropout/BN tetap mode evaluasi
        return self
