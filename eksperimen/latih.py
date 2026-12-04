"""Protokol satu putaran (bagian 7) untuk model saraf A-D.

AdamW, maksimal 30 epoch, early stopping pada macro-F1 validasi (sabar 5 epoch), cross-entropy
berbobot kelas dengan target lunak (mixup), augmentasi dari eksperimen/augmentasi.py,
bobot dengan F1 validasi terbaik dimuat kembali sebelum uji.
"""
import copy
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import konfig as K
from .augmentasi import augmentasi_gelombang, derau_latih, specaugment
from .model import Klasifikasi
from .statistik import macro_f1

PERANGKAT = "cuda" if torch.cuda.is_available() else "cpu"


def tetapkan_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def bobot_kelas(y, n_kelas=5):
    c = np.bincount(y, minlength=n_kelas).astype(np.float32)
    return torch.tensor(len(y) / (n_kelas * np.maximum(c, 1)), device=PERANGKAT)


@torch.no_grad()
def prediksi(model, X, ukuran=32):
    """Probabilitas per klip (n, 5) untuk gelombang X (n, panjang)."""
    model.eval()
    out = []
    for i in range(0, len(X), ukuran):
        w = torch.from_numpy(np.ascontiguousarray(X[i:i + ukuran])).to(PERANGKAT)
        spec = model.fitur(w.float())
        with torch.autocast("cuda", dtype=torch.float16, enabled=PERANGKAT == "cuda"):
            out.append(torch.softmax(model(spec).float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def latih_satu(kode, Xtr, ytr, Xva, yva, derau, folds_latih, seed, lr, sr=16000,
               maks_epoch=K.MAKS_EPOCH, sabar=K.SABAR, augmentasi=True, catat=print):
    """Melatih satu model; mengembalikan (model dengan bobot F1 validasi terbaik, riwayat)."""
    tetapkan_seed(seed)
    rng = np.random.RandomState(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Klasifikasi(kode, sr=sr).to(PERANGKAT)
    head = list(model.head.parameters())
    badan = [p for p in model.backbone.parameters() if p.requires_grad]
    grup = [{"params": head, "lr": lr * K.KALI_LR_HEAD}]
    if badan:
        grup.append({"params": badan, "lr": lr})
    opt = torch.optim.AdamW(grup, weight_decay=K.WEIGHT_DECAY)
    skala = torch.amp.GradScaler("cuda", enabled=PERANGKAT == "cuda")
    w_kelas = bobot_kelas(ytr)
    bank = derau_latih(derau, folds_latih) if (augmentasi and derau is not None) else np.zeros((0, 1))
    terbaik, state_terbaik, riwayat, tanpa_naik = -1.0, None, [], 0
    for ep in range(maks_epoch):
        t0 = time.time()
        model.train()
        urut = rng.permutation(len(Xtr))
        rugi = []
        for i in range(0, len(urut), K.UKURAN_BATCH):
            b = urut[i:i + K.UKURAN_BATCH]
            if augmentasi:
                xb, tb = augmentasi_gelombang(Xtr[b], ytr[b], bank, rng, sr=sr)
            else:
                xb, tb = Xtr[b], np.eye(5, dtype=np.float32)[ytr[b]]
            w = torch.from_numpy(xb).to(PERANGKAT)
            t = torch.from_numpy(tb).to(PERANGKAT)
            with torch.no_grad():
                spec = model.fitur(w)                 # fp32: daya STFT bisa melebihi batas fp16
            if augmentasi:
                spec = specaugment(spec, gen)
            with torch.autocast("cuda", dtype=torch.float16, enabled=PERANGKAT == "cuda"):
                logit = model(spec).float()
            loss = -(t * F.log_softmax(logit, -1) * w_kelas).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            skala.scale(loss).backward()
            skala.step(opt); skala.update()
            rugi.append(loss.item())
        f1v = macro_f1(yva, prediksi(model, Xva).argmax(1))
        riwayat.append(dict(epoch=ep + 1, rugi=float(np.mean(rugi)), f1_val=f1v, detik=time.time() - t0))
        catat(f"  [{kode} seed={seed} lr={lr:g}] epoch {ep + 1:2d} rugi {np.mean(rugi):.3f} F1val {f1v:.3f} ({time.time() - t0:.0f} s)")
        if f1v > terbaik:
            terbaik, tanpa_naik = f1v, 0
            sumber = model.head if model.beku else model
            state_terbaik = {k: v.detach().cpu().clone() for k, v in sumber.state_dict().items()}
        else:
            tanpa_naik += 1
            if tanpa_naik >= sabar:
                break
    (model.head if model.beku else model).load_state_dict(state_terbaik)
    return model, riwayat
