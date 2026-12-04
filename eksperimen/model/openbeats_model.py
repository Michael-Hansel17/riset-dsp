"""OpenBEATs-Base-i3 (model A: encoder beku + head linear; model B: fine-tune penuh).

Bobot pralatih: Hugging Face shikhar7ssu/OpenBEATs-Base-i3 (CC-BY-4.0), checkpoint pralatih ESPnet
`epoch_latest.pt`. Bobot encoder diambil dari kunci berawalan "encoder." (sama seperti
espnet2/beats/generate_beats_checkpoint.py); bobot prediktor/decoder pralatih dibuang.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torchaudio.compliance.kaldi as ta_kaldi
import yaml

from .. import konfig as K
from .openbeats.encoder import BeatsEncoder

DIR = K.BOBOT / "openbeats_base_i3"


def baca_konfig():
    cfg = yaml.safe_load(open(DIR / "config.yaml", encoding="utf-8"))
    ec = cfg["encoder_conf"]
    return ec["beats_config"], cfg


def state_encoder(path=DIR / "epoch_latest.pt"):
    """Checkpoint berformat BEATs hasil konversi ESPnet: {'model': state dict BeatsEncoder, 'cfg': BeatsConfig}.
    Kunci 'encoder.*' di dalamnya adalah submodul TransformerEncoder, jadi dipakai apa adanya."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v.float() for k, v in ck["model"].items()}
    return sd, ck


class OpenBEATs(nn.Module):
    """fitur(wave) -> fbank kaldi 128-mel (B,T,128); embed(fbank) -> (B,768) rata-rata waktu."""

    def __init__(self, muat_bobot=True):
        super().__init__()
        sd, ck = state_encoder()
        bc = dict(ck["cfg"])                       # konfigurasi yang tersimpan bersama bobot
        self.fbank_mean, self.fbank_std = bc.pop("fbank_mean"), bc.pop("fbank_std")
        self.enc = BeatsEncoder(input_size=1, beats_config=bc, fbank_mean=self.fbank_mean,
                                fbank_std=self.fbank_std, is_pretraining=False)
        self.dim = self.enc.output_size()
        self.info_muat = None
        if muat_bobot:
            self.info_muat = self.enc.load_state_dict(sd, strict=False)

    def fitur(self, wave):
        fb = [ta_kaldi.fbank(w.unsqueeze(0) * 2 ** 15, num_mel_bins=128, sample_frequency=K.SR,
                             frame_length=25, frame_shift=10) for w in wave]
        return torch.stack(fb)                                         # (B, T, 128), belum dinormalkan

    def embed(self, fb):
        x, _, _, _, _ = self.enc.extract_features(fb, padding_mask=None, skip_fbank_extraction=True)
        return x.mean(dim=1)
