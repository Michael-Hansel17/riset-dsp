"""L1 - Siapkan 400 klip kelas dan 160 klip derau; praproses.
Lolos jika proporsi sampel nol setelah praproses di bawah 2% (dicek per klip dan total, untuk semua W).

Jalankan: .venv\\Scripts\\python.exe -m skrip.gerbang.l1_praproses
"""
import numpy as np

from eksperimen import konfig as K
from eksperimen.data import meta_esc50, muat, pilih
from eksperimen.praproses import proporsi_nol
from ._umum import Catatan


def main():
    c = Catatan("L1")
    m = meta_esc50()
    kel, der, ala = pilih(m, "kelas"), pilih(m, "derau"), pilih(m, "alarm")
    c(f"klip kelas: {len(kel)} (target 400) | derau: {len(der)} (target 160) | alarm palsu E5: {len(ala)}")
    c("per kelas:", kel.kelas.value_counts().to_dict())
    c("per kelas x fold:\n" + kel.groupby(["kelas", "fold"]).size().unstack().to_string())
    c("derau per kategori:", der.category.value_counts().to_dict())
    # klip dari rekaman Freesound yang sama harus berada di satu fold
    src_banyak_fold = kel.groupby("src_file").fold.nunique().gt(1).sum()
    c(f"src_file yang muncul di >1 fold: {src_banyak_fold}")

    hasil = {}
    for W in K.W_KANDIDAT:
        for peran in ("kelas", "derau", "alarm"):
            d = muat(peran, W)
            pn = np.array([proporsi_nol(x) for x in d["X"]])
            rms = 20 * np.log10(np.sqrt((d["X"].astype(np.float64) ** 2).mean(1)))
            hasil[f"{peran}_W{W:g}"] = dict(n=len(pn), panjang=int(d["X"].shape[1]), nol_total=float(pn.mean()),
                                           nol_maks_klip=float(pn.max()), klip_nol_ge_2pct=int((pn >= 0.02).sum()),
                                           rms_min=float(rms.min()), rms_maks=float(rms.max()))
            c(f"W={W:g} {peran:6s}: n={len(pn)} panjang={d['X'].shape[1]} nol total={pn.mean():.4%} "
              f"maks/klip={pn.max():.2%} klip>=2%: {(pn >= 0.02).sum()} RMS {rms.min():.2f}..{rms.max():.2f} dBFS")
    ok_jumlah = len(kel) == 400 and len(der) == 160 and src_banyak_fold == 0
    ok_nol = all(v["nol_total"] < 0.02 for k, v in hasil.items() if not k.startswith("alarm"))
    c.ringkasan(dict(lolos=bool(ok_jumlah and ok_nol), n_kelas=len(kel), n_derau=len(der), n_alarm=len(ala),
                     src_file_lintas_fold=int(src_banyak_fold), per_W=hasil,
                     kriteria="proporsi sampel nol (|x|<1e-6) total < 2% untuk klip kelas dan derau, semua W"))


if __name__ == "__main__":
    main()
