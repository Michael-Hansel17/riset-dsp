"""L10 - Eksperimen penuh E1 sampai E5 (bagian 6-7). Hanya dimulai bila L2 sampai L9 lolos.

Setiap putaran (model x fold x seed) menyimpan prediksi PER KLIP untuk semua kondisi uji sekaligus
ke hasil/L10/prediksi/<model>_p<putaran>_s<seed>.npz. Putaran yang sudah ada dilewati, jadi skrip
boleh dihentikan dan dijalankan ulang. Analisis: python -m skrip.analisis

    .venv\\Scripts\\python.exe -m skrip.gerbang.l10_eksperimen               # semua model
    .venv\\Scripts\\python.exe -m skrip.gerbang.l10_eksperimen --model A E   # sebagian
    .venv\\Scripts\\python.exe -m skrip.gerbang.l10_eksperimen --paksa       # abaikan cek gerbang

Jumlah pelatihan: A 25, B 25, C 25, D 25 (5 fold x 5 seed), E 5 (5 fold x 1 seed; regresi
logistik deterministik). Total 105, sesuai jumlah berkas di hasil/L10/prediksi/. Tabel bagian 7
dokumen desain menulis 75 untuk B-D; angka itu salah hitung (5 x 5 = 25) dan dicatat di laporan.
"""
import argparse
import json
import time

import numpy as np
import torch

from eksperimen import konfig as K
from eksperimen.data import muat, muat_fsd50k
from eksperimen.derau import campur
from eksperimen.latih import latih_satu, prediksi
from eksperimen.model.logmel_lr import fitur_logmel, latih_E
from eksperimen.statistik import macro_f1
from ._umum import Catatan, W_terpilih, baca_ringkasan
from .l3_a_dan_e import bagi

DIR = K.HASIL / "L10" / "prediksi"


def kondisi_derau(d_uji_X, derau, fold_uji, seed=0):
    """Versi berderau dari klip uji: {(kategori, snr): X}. Derau dari klip derau fold UJI."""
    out = {}
    for kat in K.DERAU:
        bank = derau["X"][(derau["category"] == kat) & (derau["fold"] == fold_uji)]
        for snr in K.SNR_UJI:
            rng = np.random.RandomState(1000 * seed + snr + K.DERAU.index(kat) * 100)
            out[(kat, snr)] = np.stack([campur(x, bank[rng.randint(len(bank))], snr, K.SR, rng)[0] for x in d_uji_X])
    return out


def cek_gerbang():
    kurang = []
    for g in ["L2", "L3", "L4", "L5", "L6", "L7", "L9"]:
        r = baca_ringkasan(g)
        if not r or r.get("lolos") is not True:
            kurang.append(f"{g} ({'belum dijalankan' if not r else 'lolos=' + str(r.get('lolos'))})")
    return kurang


def pilih_lr(kode, d, derau, c):
    """Laju belajar B/C dipilih sekali pada validasi fold 1 (seed 0), lalu dikunci."""
    p = K.HASIL / "L3_lr" / "ringkasan.json"
    semua = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if kode in semua:
        return semua[kode]["lr"]
    latih, (Xt, yt), (Xv, yv), _ = bagi(d, 1)
    per = {}
    for lr in K.LAJU_BELAJAR:
        m, riw = latih_satu(kode, Xt, yt, Xv, yv, derau, latih, seed=0, lr=lr, catat=c)
        per[lr] = max(r["f1_val"] for r in riw)
        c(f"pencarian lr {kode}: lr={lr:g} F1 val {per[lr]:.3f}")
        del m; torch.cuda.empty_cache()
    lr = max(per, key=per.get)
    semua[kode] = dict(lr=lr, per_lr={str(k): v for k, v in per.items()})
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(semua, indent=2), encoding="utf-8")
    return lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["E", "A", "B", "C", "D"])
    ap.add_argument("--paksa", action="store_true")
    a = ap.parse_args()
    c = Catatan("L10")
    kurang = cek_gerbang()
    if kurang and not a.paksa:
        c("L10 belum boleh dimulai. Gerbang yang belum lolos: " + ", ".join(kurang))
        return
    W = W_terpilih()
    d, derau, alarm = muat("kelas", W), muat("derau", W), muat("alarm", W)
    fsd = muat_fsd50k(W)
    c(f"W={W:g}; FSD50K E4a: {fsd['n_per_kelas']} klip per kelas")
    DIR.mkdir(parents=True, exist_ok=True)
    for kode in a.model:
        lr = None if kode == "E" else pilih_lr(kode, d, derau, c) if kode in ("B", "C") else \
            json.loads((K.HASIL / "L3_lr" / "ringkasan.json").read_text(encoding="utf-8"))[kode]["lr"]
        for r in K.FOLDS:
            latih, (Xt, yt), (Xv, yv), (Xu, yu) = bagi(d, r)
            uji_derau = kondisi_derau(Xu, derau, r)
            for seed in ([0] if kode == "E" else K.SEEDS):
                f = DIR / f"{kode}_p{r}_s{seed}.npz"
                if f.exists():
                    continue
                t0 = time.time()
                simpan = dict(y_uji=yu, nama_uji=d["filename"][d["fold"] == r], y_fsd=fsd["y"],
                              nama_fsd=fsd["filename"], nama_alarm=alarm["filename"])
                if kode == "E":
                    mE, info = latih_E(fitur_logmel(Xt), yt, fitur_logmel(Xv), yv, seed)
                    pr = lambda X: mE.predict_proba(fitur_logmel(X))
                    simpan["info"] = json.dumps(info)
                else:
                    m, riw = latih_satu(kode, Xt, yt, Xv, yv, derau, latih, seed=seed, lr=lr, catat=c)
                    pr = lambda X: prediksi(m, X)
                    simpan["info"] = json.dumps(dict(lr=lr, epoch=len(riw), f1_val=max(x["f1_val"] for x in riw)))
                simpan["p_bersih"] = pr(Xu)
                for (kat, snr), X in uji_derau.items():
                    simpan[f"p_{kat}_{snr}"] = pr(X)
                simpan["p_fsd"] = pr(fsd["X"])
                simpan["p_alarm"] = pr(alarm["X"])
                np.savez_compressed(f, **simpan)
                c(f"{kode} putaran {r} seed {seed}: F1 uji bersih {macro_f1(yu, simpan['p_bersih'].argmax(1)):.3f} "
                  f"({time.time() - t0:.0f} s)")
                if kode != "E":
                    del m; torch.cuda.empty_cache()
    c("L10 selesai untuk model: " + " ".join(a.model) + ". Jalankan: python -m skrip.analisis")


if __name__ == "__main__":
    main()
