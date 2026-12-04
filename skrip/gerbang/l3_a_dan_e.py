"""L3 - Latih A dan E pada fold 1, 1 seed.
Lolos jika F1 validasi A lebih tinggi dari E, dan F1 uji A di bawah 0,98.

Sekaligus memilih laju belajar A pada validasi fold 1 dari {1e-5, 3e-5, 1e-4} (head 10x), dan C untuk E,
lalu menyimpannya ke hasil/L3_lr/ringkasan.json supaya dipakai gerbang berikutnya (bagian 7: laju
belajar dipilih sekali per model pada validasi fold 1 lalu dikunci).
L3 dijalankan sebelum L4, jadi memakai W sementara 1,5 s (atau W dari L4 bila sudah ada).

Jalankan: .venv\\Scripts\\python.exe -m skrip.gerbang.l3_a_dan_e
"""
import json

import numpy as np

from eksperimen import konfig as K
from eksperimen.data import muat
from eksperimen.latih import latih_satu, prediksi
from eksperimen.model.logmel_lr import fitur_logmel, latih_E
from eksperimen.statistik import macro_f1
from ._umum import Catatan, W_terpilih


def bagi(d, putaran=1):
    latih, val, uji = K.pembagian_fold(putaran)
    mt, mv, mu = np.isin(d["fold"], latih), d["fold"] == val, d["fold"] == uji
    return latih, (d["X"][mt], d["y"][mt]), (d["X"][mv], d["y"][mv]), (d["X"][mu], d["y"][mu])


def main():
    c = Catatan("L3")
    W = W_terpilih()
    d, derau = muat("kelas", W), muat("derau", W)
    latih, (Xt, yt), (Xv, yv), (Xu, yu) = bagi(d)
    c(f"W={W:g} s | fold latih {latih}, validasi {K.pembagian_fold(1)[1]}, uji {K.pembagian_fold(1)[2]} | "
      f"n latih/val/uji = {len(yt)}/{len(yv)}/{len(yu)}")

    hasil_lr = {}
    for lr in K.LAJU_BELAJAR:
        m, riw = latih_satu("A", Xt, yt, Xv, yv, derau, latih, seed=0, lr=lr, catat=c)
        f1v = max(r["f1_val"] for r in riw)
        f1u = macro_f1(yu, prediksi(m, Xu).argmax(1))
        hasil_lr[lr] = dict(f1_val=f1v, f1_uji=f1u, epoch=len(riw))
        c(f"A lr={lr:g}: F1 val {f1v:.3f}, F1 uji {f1u:.3f}, epoch {len(riw)}")
    lr_A = max(hasil_lr, key=lambda k: hasil_lr[k]["f1_val"])
    A = hasil_lr[lr_A]

    Ft, Fv, Fu = fitur_logmel(Xt), fitur_logmel(Xv), fitur_logmel(Xu)
    mE, infoE = latih_E(Ft, yt, Fv, yv)
    f1u_E = macro_f1(yu, mE.predict(Fu))
    c(f"E: C={infoE['C']}, F1 val {infoE['f1_val']:.3f}, F1 uji {f1u_E:.3f}")

    lolos = A["f1_val"] > infoE["f1_val"] and A["f1_uji"] < 0.98
    c(f"A (lr {lr_A:g}): F1 val {A['f1_val']:.3f} vs E {infoE['f1_val']:.3f}; F1 uji A {A['f1_uji']:.3f} (< 0.98?)")
    lr_dir = K.HASIL / "L3_lr"; lr_dir.mkdir(parents=True, exist_ok=True)
    lama = json.loads((lr_dir / "ringkasan.json").read_text(encoding="utf-8")) if (lr_dir / "ringkasan.json").exists() else {}
    lama.update({"A": dict(lr=lr_A, W=W, per_lr={str(k): v for k, v in hasil_lr.items()}),
                 "E": dict(C=infoE["C"], W=W)})
    (lr_dir / "ringkasan.json").write_text(json.dumps(lama, indent=2), encoding="utf-8")
    c.ringkasan(dict(lolos=bool(lolos), W=W, lr_A=lr_A, A=A, A_per_lr={str(k): v for k, v in hasil_lr.items()},
                     E=dict(C=infoE["C"], f1_val=infoE["f1_val"], f1_uji=f1u_E)))


if __name__ == "__main__":
    main()
