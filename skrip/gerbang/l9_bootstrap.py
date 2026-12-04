"""L9 - Lebar interval bootstrap A pada fold 1 sampai 5, 1 seed.
Lolos jika lebar selang 95% macro-F1 (bootstrap per klip, 10.000 kali, atas 400 prediksi uji gabungan)
di bawah 8 poin. Bila lebih, selisih 2 poin tidak bisa dibuktikan: tambah klip atau turunkan klaim.

Jalankan: .venv\\Scripts\\python.exe -m skrip.gerbang.l9_bootstrap
Bila gagal dan peneliti memilih menurunkan klaim (keputusan 16 November 2026):
          .venv\\Scripts\\python.exe -m skrip.gerbang.l9_bootstrap --turunkan-klaim
          Kriteria asli tetap tercatat gagal (lolos_kriteria = false); gerbang diterima dengan batas klaim.
"""
import numpy as np

from eksperimen import konfig as K
from eksperimen.data import muat
from eksperimen.latih import latih_satu, prediksi
from eksperimen.statistik import bootstrap_f1, macro_f1
from ._umum import Catatan, W_terpilih, lr_terpilih
from .l3_a_dan_e import bagi


BATAS_KLAIM = ("Aturan keputusan bagian 8 tidak diubah (selang tidak memuat 0 dan selisih >= 2 poin). "
               "Dengan 400 klip, setengah lebar selang satu model sekitar 4 poin dan selang selisih "
               "berpasangan A-E sekitar 6 poin (uji kering), jadi selisih sejati di bawah kira-kira 4-6 poin "
               "hampir pasti berakhir 'tidak dapat dibedakan'. Hasil itu ditulis sebagai 'tidak terbukti "
               "berbeda pada ukuran data ini', bukan 'setara'. H1 dan H2 hanya bisa terdukung bila selisihnya "
               "jauh di atas 2 poin.")


def turunkan_klaim():
    import json
    p = K.HASIL / "L9" / "ringkasan.json"
    r = json.loads(p.read_text(encoding="utf-8"))
    r["lolos_kriteria"] = r.get("lolos_kriteria", r["lolos"])
    r["keputusan"] = "klaim diturunkan"
    r["batas_klaim"] = BATAS_KLAIM
    r["setengah_lebar_poin"] = r["lebar_poin"] / 2
    r["lolos"] = True
    p.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"L9: kriteria asli lolos={r['lolos_kriteria']}; diterima dengan klaim diturunkan.\n{BATAS_KLAIM}")


def main():
    import sys
    if "--turunkan-klaim" in sys.argv:
        return turunkan_klaim()
    c = Catatan("L9")
    W, lr = W_terpilih(), lr_terpilih("A")
    d, derau = muat("kelas", W), muat("derau", W)
    Y, P, per_fold = [], [], {}
    for r in K.FOLDS:
        latih, (Xt, yt), (Xv, yv), (Xu, yu) = bagi(d, r)
        m, _ = latih_satu("A", Xt, yt, Xv, yv, derau, latih, seed=0, lr=lr, catat=c)
        p = prediksi(m, Xu).argmax(1)
        per_fold[r] = macro_f1(yu, p)
        c(f"putaran {r} (uji fold {r}): F1 {per_fold[r]:.3f}")
        Y.append(yu); P.append(p)
    Y, P = np.concatenate(Y), np.concatenate(P)
    titik, lo, hi = bootstrap_f1(Y, P, 0.95)
    lebar = (hi - lo) * 100
    c(f"macro-F1 gabungan {titik:.3f}, selang 95% [{lo:.3f}, {hi:.3f}], lebar {lebar:.1f} poin "
      f"(rata-rata per fold {np.mean(list(per_fold.values())):.3f})")
    c.ringkasan(dict(lolos=bool(lebar < 8), W=W, lr=lr, f1_gabungan=titik, selang=[lo, hi], lebar_poin=lebar,
                     f1_per_fold={str(k): v for k, v in per_fold.items()}))


if __name__ == "__main__":
    main()
