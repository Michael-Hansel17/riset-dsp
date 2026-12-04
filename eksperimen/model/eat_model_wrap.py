"""EAT Base pralatih (model C). Bobot: Hugging Face worstchan/EAT-base_epoch30_pretrain (MIT).

Praproses mengikuti README model: fbank kaldi 128-mel (htk_compat, hanning, dither 0),
dinormalkan (fbank - (-4.268)) / (2 * 4.569). Embedding klip = token utterance (CLS) keluaran encoder.
"""
import json
from types import SimpleNamespace

import torch
import torch.nn as nn
import torchaudio.compliance.kaldi as ta_kaldi

from .. import konfig as K
from .eat.eat_model import EAT

DIR = K.BOBOT / "eat_base"
MEAN, STD = -4.268, 4.569


class EATBase(nn.Module):
    def __init__(self, muat_bobot=True):
        super().__init__()
        cfg = json.load(open(DIR / "config.json", encoding="utf-8"))
        self.enc = EAT(SimpleNamespace(**cfg))
        self.dim = cfg["embed_dim"]
        self.info_muat = None
        if muat_bobot:
            from safetensors.torch import load_file
            sd = load_file(str(DIR / "model.safetensors"))
            sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
            self.info_muat = self.enc.load_state_dict(sd, strict=False)

    def fitur(self, wave):
        fb = [ta_kaldi.fbank((w - w.mean()).unsqueeze(0), htk_compat=True, sample_frequency=K.SR,
                             use_energy=False, window_type="hanning", num_mel_bins=128, dither=0.0,
                             frame_shift=10) for w in wave]
        fb = torch.stack(fb)                                   # (B, T, 128)
        t = fb.shape[1] - fb.shape[1] % 16                     # kelipatan ukuran patch
        return ((fb[:, :t] - MEAN) / (2 * STD)).unsqueeze(1)   # (B, 1, T, 128)

    def embed(self, x):
        return self.enc.extract_features(x)[:, 0]
