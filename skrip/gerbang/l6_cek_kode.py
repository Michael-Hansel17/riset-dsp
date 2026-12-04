"""L6 - Cek kode: label diacak, 16 klip, seed sama diulang (dengan model A, fold 1).
Lolos jika: label acak -> F1 uji 0,15 sampai 0,35; 16 klip -> akurasi latih 100%;
seed sama diulang -> selisih F1 uji di bawah 0,5 poin.

Jalankan: .venv\\Scripts\\python.exe -m skrip.gerbang.l6_cek_kode
"""
import numpy as np

from eksperimen.data import muat
from eksperimen.latih import latih_satu, prediksi
from eksperimen.statistik import macro_f1
from ._umum import Catatan, W_terpilih, lr_terpilih
from .l3_a_dan_e import bagi


def main():
    c = Catatan("L6")
    W, lr = W_terpilih(), lr_terpilih("A")
    d, derau = muat("kelas", W), muat("derau", W)
    latih, (Xt, yt), (Xv, yv), (Xu, yu) = bagi(d)

    # 1) label latih diacak: model tidak boleh belajar apa pun -> F1 mendekati tebakan (~0,2)
    rng = np.random.RandomState(123)
    m, _ = latih_satu("A", Xt, rng.permutation(yt), Xv, yv, derau, latih, seed=0, lr=lr, catat=c)
    f1_acak = macro_f1(yu, prediksi(m, Xu).argmax(1))
    c(f"label acak: F1 uji {f1_acak:.3f} (lolos 0,15-0,35)")

    # 2) 16 klip (tanpa augmentasi): model harus bisa menghafal -> akurasi latih 100%
    idx = np.concatenate([np.flatnonzero(yt == k)[:3] for k in range(5)])[:16]
    if len(idx) < 16:
        idx = np.concatenate([idx, np.setdiff1d(np.arange(len(yt)), idx)[:16 - len(idx)]])
    X16, y16 = Xt[idx], yt[idx]
    m, riw = latih_satu("A", X16, y16, X16, y16, None, latih, seed=0, lr=lr, maks_epoch=200, sabar=200,
                        augmentasi=False, catat=lambda *a: None)
    akurasi16 = float(np.mean(prediksi(m, X16).argmax(1) == y16))
    c(f"16 klip: akurasi latih {akurasi16:.0%} setelah {len(riw)} epoch")

    # 3) seed sama diulang: hasil harus (hampir) identik
    f = []
    for ulang in range(2):
        m, _ = latih_satu("A", Xt, yt, Xv, yv, derau, latih, seed=7, lr=lr, catat=lambda *a: None)
        f.append(macro_f1(yu, prediksi(m, Xu).argmax(1)))
    beda = abs(f[0] - f[1]) * 100
    c(f"seed sama: F1 uji {f[0]:.4f} vs {f[1]:.4f} (selisih {beda:.2f} poin)")

    lolos = 0.15 <= f1_acak <= 0.35 and akurasi16 == 1.0 and beda < 0.5
    c.ringkasan(dict(lolos=bool(lolos), W=W, lr=lr, f1_label_acak=f1_acak, akurasi_16_klip=akurasi16,
                     f1_seed_sama=f, selisih_poin=beda))


if __name__ == "__main__":
    main()
