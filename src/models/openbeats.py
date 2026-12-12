"""OpenBEATs-Base-i3 (model A: frozen encoder + linear head; model B: full fine-tuning).

Weights: Hugging Face shikhar7ssu/OpenBEATs-Base-i3 (CC BY 4.0), ESPnet pretraining checkpoint
`epoch_latest.pt`. Only the encoder weights are used; the pretraining predictor is discarded.
"""
import torch
import torch.nn as nn
import torchaudio.compliance.kaldi as ta_kaldi
import yaml

from .. import config as C
from .vendor.openbeats.encoder import BeatsEncoder

SUBDIR = "openbeats_base_i3"


def read_config(weights_dir):
    with open(weights_dir / SUBDIR / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def encoder_state(weights_dir):
    """Checkpoint {'model': BeatsEncoder state dict, 'cfg': BeatsConfig}."""
    ck = torch.load(weights_dir / SUBDIR / "epoch_latest.pt", map_location="cpu", weights_only=False)
    return {k: v.float() for k, v in ck["model"].items()}, ck


class OpenBEATs(nn.Module):
    """features(wave) -> kaldi fbank 128 mel (B, T, 128); embed(fbank) -> (B, 768), mean over time."""

    def __init__(self, weights_dir):
        super().__init__()
        sd, ck = encoder_state(weights_dir)
        bc = dict(ck["cfg"])
        fbank_mean, fbank_std = bc.pop("fbank_mean"), bc.pop("fbank_std")
        self.enc = BeatsEncoder(input_size=1, beats_config=bc, fbank_mean=fbank_mean, fbank_std=fbank_std,
                                is_pretraining=False)
        self.dim = self.enc.output_size()
        self.load_info = self.enc.load_state_dict(sd, strict=False)

    def features(self, wave):
        fb = [ta_kaldi.fbank(w.unsqueeze(0) * 2 ** 15, num_mel_bins=128, sample_frequency=C.SR,
                             frame_length=25, frame_shift=10) for w in wave]
        return torch.stack(fb)                       # (B, T, 128), normalised inside the encoder

    def embed(self, fb):
        x, _, _, _, _ = self.enc.extract_features(fb, padding_mask=None, skip_fbank_extraction=True)
        return x.mean(dim=1)
