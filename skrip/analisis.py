"""Analisis hasil L10 (bagian 8): E1-E5, aturan keputusan, dan biaya.

    .venv\\Scripts\\python.exe -m skrip.analisis

Menulis hasil/L10/laporan.json dan hasil/L10/laporan.md.
Unit analisis = fold: macro-F1 tiap model per fold = rata-rata 5 seed. Recall, matriks kebingungan, laju
alarm palsu dan lolos dihitung atas semua seed digabung. Selang kepercayaan selisih =
bootstrap per klip (10.000 kali) atas prediksi seluruh fold uji; seed dirata-rata di dalam tiap sampel.
"""
import json
import time
from collections import defaultdict

import numpy as np

from eksperimen import konfig as K
from .gerbang.l10_eksperimen import DIR
from eksperimen.statistik import (TINGKAT_E1, TINGKAT_E2, bootstrap_f1, bootstrap_selisih, laju_alarm_lolos,
                        macro_f1, matriks_kebingungan, putusan, recall_per_kelas)


def muat_semua():
    """{model: {seed: {kunci: array gabungan 5 fold}}} untuk seed yang lengkap di kelima fold."""
    berkas = defaultdict(dict)
    for f in DIR.glob("*.npz"):
        kode, p, s = f.stem.split("_")
        berkas[(kode, int(s[1:]))][int(p[1:])] = f
    out = defaultdict(dict)
    for (kode, seed), per in berkas.items():
        if sorted(per) != K.FOLDS:
            continue
        z = [np.load(per[r], allow_pickle=True) for r in K.FOLDS]
        g = {"fold": np.concatenate([np.full(len(x["y_uji"]), r) for r, x in zip(K.FOLDS, z)]),
             "y_uji": np.concatenate([x["y_uji"] for x in z])}
        for k in z[0].files:
            if k.startswith("p_") and k not in ("p_fsd", "p_alarm"):
                g[k] = np.concatenate([x[k] for x in z]).argmax(1)
        g["p_fsd"] = np.stack([x["p_fsd"].argmax(1) for x in z])      # (fold, n): satu prediksi per model fold
        g["y_fsd"] = z[0]["y_fsd"]
        g["p_alarm"] = np.stack([x["p_alarm"].argmax(1) for x in z])
        out[kode][seed] = g
    return out


def P(h, kode, kunci):
    return np.stack([h[kode][s][kunci] for s in sorted(h[kode])])


def main():
    h = muat_semua()
    model = [m for m in ["A", "B", "C", "D", "E"] if m in h]
    y = next(iter(h[model[0]].values()))["y_uji"]
    fold = next(iter(h[model[0]].values()))["fold"]
    lap = {"model_tersedia": {m: sorted(h[m]) for m in model}, "waktu": time.strftime("%Y-%m-%d %H:%M")}

    # ---- macro-F1 bersih per fold (rata-rata seed) dan per kelas
    bersih = {}
    for m in model:
        Pm = P(h, m, "p_bersih")
        per_fold = [float(np.mean([macro_f1(y[fold == r], p[fold == r]) for p in Pm])) for r in K.FOLDS]
        titik, lo, hi = bootstrap_f1(y, Pm, 0.95)
        ys, ps = np.tile(y, len(Pm)), Pm.reshape(-1)          # semua seed digabung
        alarm, lolos = laju_alarm_lolos(ys, ps)
        bersih[m] = dict(f1_per_fold=per_fold, f1_rata=float(np.mean(per_fold)), f1_gabungan=titik,
                         selang95=[lo, hi], recall=recall_per_kelas(ys, ps),
                         kebingungan=matriks_kebingungan(ys, ps).tolist(),
                         laju_alarm_palsu=alarm, laju_lolos=lolos,
                         seed_min_maks=[float(min(macro_f1(y, p) for p in Pm)), float(max(macro_f1(y, p) for p in Pm))])
    lap["bersih"] = bersih

    # ---- E1 dan E2
    banding = {}
    if "B" in model:
        for X, tingkat, e in [("A", TINGKAT_E1, "E1"), ("C", TINGKAT_E2, "E2"), ("D", TINGKAT_E2, "E2"), ("E", TINGKAT_E2, "E2")]:
            if X not in model:
                continue
            s, lo, hi = bootstrap_selisih(y, P(h, "B", "p_bersih"), P(h, X, "p_bersih"), tingkat)
            per_fold = [bersih["B"]["f1_per_fold"][i] - bersih[X]["f1_per_fold"][i] for i in range(5)]
            banding[f"B-{X}"] = dict(percobaan=e, tingkat=tingkat, selisih=s, selang=[lo, hi],
                                     selisih_per_fold=per_fold, putusan=putusan(s, lo, hi))
    lap["E1_E2"] = banding

    # ---- E3: macro-F1 per SNR dan penurunan dari bersih
    e3 = {}
    for m in model:
        for grup, kat in [("E3a", K.DERAU_TERLIHAT), ("E3b", K.DERAU_TAK_TERLIHAT)]:
            for snr in K.SNR_UJI:
                f = np.mean([macro_f1(y, p) for k in kat for p in P(h, m, f"p_{k}_{snr}")])
                e3.setdefault(m, {}).setdefault(grup, {})[snr] = dict(f1=float(f), turun=float(bersih[m]["f1_gabungan"] - f))
    lap["E3"] = e3

    # ---- E4a: FSD50K (5 model per fold x seed -> rata-rata)
    e4 = {}
    for m in model:
        ys = next(iter(h[m].values()))["y_fsd"]
        Pf = np.concatenate([h[m][s]["p_fsd"] for s in sorted(h[m])])
        e4[m] = dict(f1=float(np.mean([macro_f1(ys, p) for p in Pf])), recall=recall_per_kelas(np.tile(ys, len(Pf)), Pf.reshape(-1)),
                     n_klip=int(len(ys)), turun_dari_esc50=float(bersih[m]["f1_gabungan"] - np.mean([macro_f1(ys, p) for p in Pf])))
    lap["E4a"] = e4

    # ---- E5: persentase klip alarm palsu yang diprediksi sebagai kelas berisiko
    latar = K.KELAS.index("latar")
    lap["E5"] = {m: float(np.mean(np.concatenate([h[m][s]["p_alarm"] for s in h[m]]) != latar)) for m in model}

    (K.HASIL / "L10" / "laporan.json").write_text(json.dumps(lap, indent=2, default=float), encoding="utf-8")
    md = ["# Hasil L10", "", "| Model | macro-F1 (rata-rata fold) | selang 95% gabungan | alarm palsu | lolos |",
          "|---|---|---|---|---|"]
    for m in model:
        b = bersih[m]
        md.append(f"| {m} | {b['f1_rata']:.3f} | [{b['selang95'][0]:.3f}, {b['selang95'][1]:.3f}] | "
                  f"{b['laju_alarm_palsu']:.1%} | {b['laju_lolos']:.1%} |")
    md += ["", "| Perbandingan | selisih (poin) | selang | putusan |", "|---|---|---|---|"]
    for k, v in banding.items():
        md.append(f"| {k} ({v['percobaan']}, {v['tingkat']:.1%}) | {v['selisih'] * 100:+.1f} | "
                  f"[{v['selang'][0] * 100:+.1f}, {v['selang'][1] * 100:+.1f}] | {v['putusan']} |")
    from .gerbang._umum import baca_ringkasan
    l9 = baca_ringkasan("L9") or {}
    if l9.get("batas_klaim"):
        md +=["", f"**Batas klaim (L9, {l9.get('keputusan')}):** {l9['batas_klaim']}"]
    (K.HASIL / "L10" / "laporan.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
