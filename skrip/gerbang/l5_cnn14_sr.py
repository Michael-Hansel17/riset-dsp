"""L5 - Model D pada 16 kHz dan 32 kHz, fold 1, 1 seed.
Selisih dilaporkan; bila lebih dari 5 poin, hasil 32 kHz tidak masuk perbandingan utama.

Sekaligus:
- mengecek konfigurasi mel Cnn14_16k terhadap berkas yang diunduh (bagian 5): matriks melW di
  checkpoint dibandingkan dengan mel Slaney sr=16000, n_fft=512, 64 pita, 50-8000 Hz;
- memilih laju belajar D pada validasi fold 1 (16 kHz) dan menyimpannya ke hasil/L3_lr.

Jalankan: .venv\\Scripts\\python.exe -m skrip.gerbang.l5_cnn14_sr
"""
import json

import numpy as np
import torch

from eksperimen import konfig as K
from eksperimen.data import muat
from eksperimen.latih import latih_satu, prediksi
from eksperimen.model.cnn14 import KONFIG, mel_slaney
from eksperimen.statistik import macro_f1
from ._umum import Catatan, W_terpilih
from .l3_a_dan_e import bagi


def cek_mel(c):
    hasil = {}
    for sr, k in KONFIG.items():
        sd = torch.load(K.BOBOT / k["berkas"], map_location="cpu", weights_only=False)
        sd = sd.get("model", sd)
        melW = sd["logmel_extractor.melW"].numpy()
        ref = mel_slaney(sr, k["window_size"], k["mel_bins"], k["fmin"], k["fmax"])
        beda = float(np.abs(melW - ref).max() / np.abs(ref).max())
        stft = sd["spectrogram_extractor.stft.conv_real.weight"].shape
        hasil[sr] = dict(melW=list(melW.shape), stft_conv=list(stft), beda_relatif_maks=beda,
                         cocok=beda < 1e-3, konfig={kk: v for kk, v in k.items() if kk != "berkas"})
        c(f"Cnn14 {sr} Hz: melW {melW.shape}, stft {tuple(stft)}, beda relatif maks vs mel Slaney "
          f"({k['fmin']}-{k['fmax']} Hz) = {beda:.2e}")
    return hasil


def main():
    c = Catatan("L5")
    mel = cek_mel(c)
    W = W_terpilih()
    hasil, per_lr = {}, {}
    for sr in (16000, 32000):
        d, derau = muat("kelas", W, sr), muat("derau", W, sr)
        latih, (Xt, yt), (Xv, yv), (Xu, yu) = bagi(d)
        daftar_lr = K.LAJU_BELAJAR if sr == 16000 else [lr_D]
        for lr in daftar_lr:
            m, riw = latih_satu("D", Xt, yt, Xv, yv, derau, latih, seed=0, lr=lr, sr=sr, catat=c)
            f1v = max(r["f1_val"] for r in riw)
            f1u = macro_f1(yu, prediksi(m, Xu).argmax(1))
            if sr == 16000:
                per_lr[lr] = dict(f1_val=f1v, f1_uji=f1u, epoch=len(riw))
            c(f"D {sr} Hz lr={lr:g}: F1 val {f1v:.3f}, F1 uji {f1u:.3f}")
            del m; torch.cuda.empty_cache()
        if sr == 16000:
            lr_D = max(per_lr, key=lambda k: per_lr[k]["f1_val"])
            hasil[sr] = per_lr[lr_D]
        else:
            hasil[sr] = dict(f1_val=f1v, f1_uji=f1u, epoch=len(riw))
    selisih = hasil[32000]["f1_uji"] - hasil[16000]["f1_uji"]
    c(f"selisih F1 uji 32k - 16k = {selisih * 100:+.1f} poin (lr D = {lr_D:g})")
    p = K.HASIL / "L3_lr" / "ringkasan.json"
    lama = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    lama["D"] = dict(lr=lr_D, W=W, per_lr={str(k): v for k, v in per_lr.items()})
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(lama, indent=2), encoding="utf-8")
    c.ringkasan(dict(lolos=True, W=W, lr_D=lr_D, hasil={str(k): v for k, v in hasil.items()},
                     selisih_poin=selisih * 100, hasil_32k_masuk_utama=abs(selisih) <= 0.05,
                     cek_mel={str(k): v for k, v in mel.items()}))


if __name__ == "__main__":
    main()
