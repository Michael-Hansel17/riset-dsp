"""PANNs Cnn14 at 16 kHz (model D) and 32 kHz (model D32).

Architecture copied from qiuqiangkong/audioset_tagging_cnn pytorch/models.py (MIT License, Copyright (c)
2018-2020 Qiuqiang Kong). Change: the torchlibrosa front end is replaced by torch.stft plus the mel matrix
'logmel_extractor.melW' read from the checkpoint, so librosa/torchlibrosa are not needed. SpecAugment and
mixup are applied outside the model (src/augment.py).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SETTINGS = {   # from the original class definitions
    16000: dict(window_size=512, hop_size=160, mel_bins=64, fmin=50, fmax=8000,
                file="cnn14_16k/Cnn14_16k_mAP=0.438.pth"),
    32000: dict(window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000,
                file="cnn14_32k/Cnn14_mAP=0.431.pth"),
}


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x, pool_size=(2, 2)):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class Cnn14(nn.Module):
    """features(wave) -> log-mel (B, 1, T, 64); embed(spec) -> (B, 2048)."""

    def __init__(self, sr=16000, classes_num=527):
        super().__init__()
        c = SETTINGS[sr]
        self.sr, self.n_fft, self.hop = sr, c["window_size"], c["hop_size"]
        self.register_buffer("melW", torch.zeros(self.n_fft // 2 + 1, c["mel_bins"]))
        self.register_buffer("window", torch.hann_window(self.n_fft))
        self.bn0 = nn.BatchNorm2d(64)
        ch = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", ConvBlock(ch[i], ch[i + 1]))
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, classes_num)
        self.dim = 2048

    def load(self, weights_dir):
        sd = torch.load(weights_dir / SETTINGS[self.sr]["file"], map_location="cpu", weights_only=False)
        sd = sd.get("model", sd)
        new = {k: v for k, v in sd.items() if not k.startswith(("spectrogram_extractor", "logmel_extractor"))}
        new["melW"] = sd["logmel_extractor.melW"]
        new["window"] = self.window
        self.load_info = self.load_state_dict(new, strict=False)
        return sd

    def features(self, wave):
        S = torch.stft(wave, self.n_fft, self.hop, self.n_fft, self.window, center=True,
                       pad_mode="reflect", return_complex=True)          # (B, F, T)
        p = S.real ** 2 + S.imag ** 2
        mel = torch.matmul(p.transpose(1, 2), self.melW)               # (B, T, M)
        return (10 * torch.log10(torch.clamp(mel, min=1e-10))).unsqueeze(1)

    def embed(self, x):
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(1, 6):
            x = getattr(self, f"conv_block{i}")(x, (2, 2))
            x = F.dropout(x, 0.2, self.training)
        x = self.conv_block6(x, (1, 1))
        x = F.dropout(x, 0.2, self.training)
        x = torch.mean(x, dim=3)
        x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
        x = F.dropout(x, 0.5, self.training)
        x = F.relu_(self.fc1(x))
        return F.dropout(x, 0.5, self.training)


def slaney_mel(sr, n_fft, n_mels, fmin, fmax):
    """librosa.filters.mel(htk=False, norm='slaney'), to check the melW stored in the checkpoint."""
    def hz2mel(f):
        f = np.asarray(f, dtype=np.float64)
        return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / (np.log(6.4) / 27.0),
                        f / (200.0 / 3))

    def mel2hz(m):
        m = np.asarray(m, dtype=np.float64)
        return np.where(m >= 15.0, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), m * (200.0 / 3))

    fftf = np.linspace(0, sr / 2, n_fft // 2 + 1)
    melf = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fd = np.diff(melf)
    ramps = melf[:, None] - fftf[None, :]
    w = np.maximum(0, np.minimum(-ramps[:-2] / fd[:-1, None], ramps[2:] / fd[1:, None]))
    w *= (2.0 / (melf[2:n_mels + 2] - melf[:n_mels]))[:, None]
    return w.T.astype(np.float32)          # (F, M), same orientation as torchlibrosa melW
