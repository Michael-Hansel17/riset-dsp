"""EAT Base (model C). Weights: Hugging Face worstchan/EAT-base_epoch30_pretrain (MIT).

Input as in the model README: kaldi fbank 128 mel (htk_compat, hanning, dither 0), normalised as
(fbank - (-4.268)) / (2 * 4.569). Clip embedding = the utterance (CLS) token of the encoder.
"""
import json
from types import SimpleNamespace

import torch
import torch.nn as nn
import torchaudio.compliance.kaldi as ta_kaldi

from .. import config as C
from .vendor.eat.eat_model import EAT

SUBDIR = "eat_base"
MEAN, STD = -4.268, 4.569


class EATBase(nn.Module):
    def __init__(self, weights_dir):
        super().__init__()
        from safetensors.torch import load_file
        d = weights_dir / SUBDIR
        with open(d / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
        self.enc = EAT(SimpleNamespace(**cfg))
        self.dim = cfg["embed_dim"]
        sd = load_file(str(d / "model.safetensors"))
        sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
        self.load_info = self.enc.load_state_dict(sd, strict=False)

    def features(self, wave):
        fb = [ta_kaldi.fbank((w - w.mean()).unsqueeze(0), htk_compat=True, sample_frequency=C.SR,
                             use_energy=False, window_type="hanning", num_mel_bins=128, dither=0.0,
                             frame_shift=10) for w in wave]
        fb = torch.stack(fb)                                   # (B, T, 128)
        t = fb.shape[1] - fb.shape[1] % 16                     # multiple of the patch size
        return ((fb[:, :t] - MEAN) / (2 * STD)).unsqueeze(1)   # (B, 1, T, 128)

    def embed(self, x):
        return self.enc.extract_features(x)[:, 0]
