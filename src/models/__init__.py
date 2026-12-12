"""Model registry. Every neural model = pretrained backbone + one linear output layer (head).

backbone.features(wave) -> spectrogram;  backbone.embed(spectrogram) -> vector;  head -> class logits.
The settings of each model code (A, B, C, D, D32, E) are in src/config.py (MODELS).
"""
import torch.nn as nn

from .. import config as C


def build_backbone(code, weights_dir):
    spec = C.MODELS[code]
    if spec["backbone"] == "openbeats":
        from .openbeats import OpenBEATs
        return OpenBEATs(weights_dir)
    if spec["backbone"] == "eat":
        from .eat import EATBase
        return EATBase(weights_dir)
    if spec["backbone"] == "cnn14":
        from .cnn14 import Cnn14
        m = Cnn14(sr=spec["sr"])
        m.load(weights_dir)
        return m
    raise ValueError(f"{code} is not a neural model")


class Classifier(nn.Module):
    def __init__(self, code, weights_dir, n_classes):
        super().__init__()
        self.code = code
        self.sr = C.MODELS[code]["sr"]
        self.backbone = build_backbone(code, weights_dir)
        self.frozen = C.MODELS[code]["frozen"]
        if self.frozen:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.head = nn.Linear(self.backbone.dim, n_classes)

    def features(self, wave):
        return self.backbone.features(wave)

    def forward(self, spec):
        return self.head(self.backbone.embed(spec))

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()       # frozen encoder: dropout / batch norm stay in evaluation mode
        return self
