r"""Analisis kepekaan untuk E1/E2: apakah putusan bertahan bila ketidakpastian dihitung dengan cara lain.

    .venv\Scripts\python.exe -m skrip.analisis_kepekaan

Menulis hasil/L11/kepekaan.json. Tanpa pelatihan ulang; hanya memakai hasil/L10/prediksi/*.npz.

1. Bootstrap per rekaman sumber: klip ESC-50 yang dipotong dari rekaman Freesound yang sama
   (nama berkas {fold}-{sumber}-{take}-{kelas}.wav) diambil ulang bersama, bukan per klip.
2. Selang-t per fold (unit analisis dokumen desain bagian 8): selisih macro-F1 berpasangan per fold
   (rata-rata 5 seed), dengan koreksi varians Nadeau-Bengio untuk validasi silang:
   var = (1/k + n_uji/n_latih) * s^2, derajat bebas k-1. Koreksi ini menampung variasi pelatihan
   antar fold, bukan hanya variasi sampel uji.
Tingkat selang sama dengan analisis utama: 95% untuk B-A, 98,3% untuk B-C, B-D, B-E.
"""
import json

import numpy as np
from scipy import stats

from eksperimen import konfig as K
from eksperimen.statistik import TINGKAT_E1, TINGKAT_E2, macro_f1, putusan
from .gerbang.l10_eksperimen import DIR

NK = len(K.KELAS)


def muat(kode):
    """(seed, n_klip) prediksi bersih, label, fold, dan nama klip, urut fold 1-5."""
    seeds = sorted({int(f.stem.split("_")[2][1:]) for f in DIR.glob(f"{kode}_p*_s*.npz")})
    P, y, fold, nama = [], None, None, None
    for s in seeds:
        z = [np.load(DIR / f"{kode}_p{r}_s{s}.npz", allow_pickle=True) for r in K.FOLDS]
        P.append(np.concatenate([x["p_bersih"].argmax(1) for x in z]))
        if y is None:
            y = np.concatenate([x["y_uji"] for x in z])
            fold = np.concatenate([np.full(len(x["y_uji"]), r) for r, x in zip(K.FOLDS, z)])
            nama = np.concatenate([x["nama_uji"] for x in z]).astype(str)
    return np.array(P), y, fold, nama


def f1_berbobot(y, P, W):
    """macro-F1 rata-rata seed untuk setiap baris bobot klip W (R, n)."""
    hasil = np.zeros(W.shape[0])
    for p in P:
        f = np.zeros((W.shape[0], NK))
        for k in range(NK):
            tp = W @ ((p == k) & (y == k)).astype(float)
            fp = W @ ((p == k) & (y != k)).astype(float)
            fn = W @ ((p != k) & (y == k)).astype(float)
            d = 2 * tp + fp + fn
            f[:, k] = np.where(d > 0, 2 * tp / np.maximum(d, 1e-12), 0.0)
        hasil += f.mean(1)
    return hasil / len(P)


def main():
    data = {m: muat(m) for m in "ABCDE"}
    _, y, fold, nama = data["B"]
    for m in "ACDE":
        assert (data[m][3] == nama).all(), "urutan klip berbeda antarmodel"
    sumber = np.array([n.split("-")[1] for n in nama])
    grup, idx_grup = np.unique(sumber, return_inverse=True)
    G = len(grup)
    rng = np.random.RandomState(0)
    W = rng.multinomial(G, np.full(G, 1 / G), size=K.N_BOOTSTRAP)[:, idx_grup].astype(float)
    f1 = {m: f1_berbobot(y, data[m][0], W) for m in "ABCDE"}

    k = len(K.FOLDS)
    n_uji = np.mean([np.sum(fold == r) for r in K.FOLDS])
    rasio = n_uji / (len(y) - 2 * n_uji)          # 1 fold uji, 1 fold validasi, 3 fold latih
    out = {"n_klip": int(len(y)), "n_rekaman_sumber": int(G), "n_bootstrap": K.N_BOOTSTRAP,
           "rasio_uji_latih": float(rasio), "banding": {}}
    for X, tingkat in [("A", TINGKAT_E1), ("C", TINGKAT_E2), ("D", TINGKAT_E2), ("E", TINGKAT_E2)]:
        titik = float(np.mean([macro_f1(y, p) for p in data["B"][0]]) - np.mean([macro_f1(y, p) for p in data[X][0]]))
        v = f1["B"] - f1[X]
        a = (1 - tingkat) / 2
        lo, hi = float(np.quantile(v, a)), float(np.quantile(v, 1 - a))
        per_fold = []
        for r in K.FOLDS:
            s = fold == r
            per_fold.append(float(np.mean([macro_f1(y[s], p[s]) for p in data["B"][0]])
                                  - np.mean([macro_f1(y[s], p[s]) for p in data[X][0]])))
        d = np.array(per_fold)
        se = np.sqrt((1 / k + rasio) * d.var(ddof=1))
        t = stats.t.ppf(1 - a, k - 1)
        out["banding"][f"B-{X}"] = dict(
            tingkat=tingkat, selisih=titik,
            bootstrap_sumber=dict(selang=[lo, hi], putusan=putusan(titik, lo, hi)),
            per_fold=per_fold, n_fold_B_lebih_tinggi=int(np.sum(d > 0)),
            t_fold_terkoreksi=dict(rata=float(d.mean()), selang=[float(d.mean() - t * se), float(d.mean() + t * se)],
                                   putusan=putusan(float(d.mean()), float(d.mean() - t * se), float(d.mean() + t * se))))
    (K.HASIL / "L11" / "kepekaan.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for nm, b in out["banding"].items():
        bs, tf = b["bootstrap_sumber"], b["t_fold_terkoreksi"]
        print(f"{nm}: {b['selisih'] * 100:+.1f} | sumber [{bs['selang'][0] * 100:+.1f}, {bs['selang'][1] * 100:+.1f}] {bs['putusan']}"
              f" | fold {['%+.1f' % (x * 100) for x in b['per_fold']]} t [{tf['selang'][0] * 100:+.1f}, {tf['selang'][1] * 100:+.1f}] {tf['putusan']}")
    print("rekaman sumber:", G)


if __name__ == "__main__":
    main()
