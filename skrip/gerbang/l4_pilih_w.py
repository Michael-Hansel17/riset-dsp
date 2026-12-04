"""L4 - Pilih W dengan A pada fold 1.
Lolos (dan W ditetapkan) = W terkecil yang F1 validasinya tidak lebih dari 2 poin di bawah W terbaik.
Hanya F1 VALIDASI yang dipakai; F1 uji dicatat tetapi tidak dipakai untuk memilih.

Jalankan: .venv\\Scripts\\python.exe -m skrip.gerbang.l4_pilih_w
"""
from eksperimen import konfig as K
from eksperimen.data import muat
from eksperimen.latih import latih_satu, prediksi
from eksperimen.statistik import macro_f1
from ._umum import Catatan, lr_terpilih
from .l3_a_dan_e import bagi


def main():
    c = Catatan("L4")
    lr = lr_terpilih("A")
    hasil = {}
    for W in K.W_KANDIDAT:
        d, derau = muat("kelas", W), muat("derau", W)
        latih, (Xt, yt), (Xv, yv), (Xu, yu) = bagi(d)
        m, riw = latih_satu("A", Xt, yt, Xv, yv, derau, latih, seed=0, lr=lr, catat=c)
        f1v = max(r["f1_val"] for r in riw)
        hasil[W] = dict(f1_val=f1v, f1_uji_hanya_dicatat=macro_f1(yu, prediksi(m, Xu).argmax(1)))
        c(f"W={W:g}: F1 val {f1v:.3f}")
    terbaik = max(v["f1_val"] for v in hasil.values())
    W_pilih = min(W for W, v in hasil.items() if v["f1_val"] >= terbaik - K.AMBANG_SELISIH)
    c(f"F1 val terbaik {terbaik:.3f}; W terpilih = {W_pilih:g} s")
    c.ringkasan(dict(lolos=True, W_terpilih=W_pilih, lr_A=lr, per_W={str(k): v for k, v in hasil.items()}))


if __name__ == "__main__":
    main()
