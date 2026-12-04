"""L11 - Analisis lanjutan dari prediksi L10 yang tersimpan. Tidak ada pelatihan ulang.

    .venv\\Scripts\\python.exe -m skrip.analisis_lanjut

Menulis hasil/L11/ringkasan.json, hasil/L11/laporan.md, dan hasil/L11/kurva.json (data gambar).

Bagian ini terdiri dari dua jenis analisis yang dilaporkan terpisah:

DESKRIPTIF (pertanyaan sudah ada di dokumen desain, tetapi aturan keputusannya tidak ditetapkan):
  - H3: apakah macro-F1 pada derau tak terlihat (E3b) lebih rendah daripada derau terlihat (E3a).
  - H4: apakah macro-F1 di FSD50K lebih rendah daripada di ESC-50.
  - Metrik pendukung bagian 4 dengan kelima seed (analisis.py hanya memakai seed 0 untuk ini):
    laju alarm palsu, laju lolos, dan matriks kebingungan gabungan.
  - Metrik tanpa ambang: AUROC (berisiko vs latar, berisiko vs pengecoh E5) dan mAP per kelas.
  - Kalibrasi: ECE dan data diagram reliabilitas.

EKSPLORATIF (dirancang setelah melihat hasil E5; tidak mengubah kesimpulan utama):
  - Ambang penolakan pada keyakinan maksimum (maximum softmax probability). Alarm hanya berbunyi
    bila kelas tebakan berisiko DAN keyakinannya >= tau. Prediksi validasi tidak disimpan di L10,
    jadi tau dipilih dengan cross-fitting: untuk fold uji r, tau dipilih dari prediksi ESC-50
    bersih fold uji lain (bukan r) milik model dan seed yang sama. Klip pengecoh E5 tidak pernah
    dipakai untuk memilih tau. Kriteria (ditetapkan sebelum dihitung): tau terbesar yang
    deteksi klip berisikonya paling banyak 2 poin di bawah deteksi tanpa ambang.

Selang kepercayaan memakai bootstrap per klip 10.000 kali seperti analisis utama; seed dirata-rata
di dalam tiap sampel bootstrap, bukan di-bootstrap.
"""
import json
import time
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score

from eksperimen import konfig as K
from .gerbang.l10_eksperimen import DIR
from eksperimen.statistik import _f1_batch, macro_f1

LATAR = K.KELAS.index("latar")
NK = len(K.KELAS)
OUT = K.HASIL / "L11"
TAU = np.round(np.arange(0.0, 1.0001, 0.01), 2)
TURUN_DETEKSI_MAKS = 0.02
N_BIN_ECE = 15
TARGET_PENGECOH = {22: "clapping", 31: "mouse_click", 32: "keyboard_typing", 34: "can_opening"}  # id ESC-50


# ---------------------------------------------------------------------------------------------
# Memuat probabilitas (bukan argmax seperti analisis.py)
# ---------------------------------------------------------------------------------------------
def muat_prob():
    """{model: {seed: dict}}. Kunci: y, fold (400,), p_* (400, 5) untuk uji ESC-50 bersih/derau,
    p_fsd (5, 155, 5) dan p_alarm (5, 160, 5): satu prediksi per model fold, y_fsd (155,)."""
    berkas = defaultdict(dict)
    for f in DIR.glob("*.npz"):
        kode, p, s = f.stem.split("_")
        berkas[(kode, int(s[1:]))][int(p[1:])] = f
    out = defaultdict(dict)
    for (kode, seed), per in sorted(berkas.items()):
        if sorted(per) != K.FOLDS:
            continue
        z = [np.load(per[r], allow_pickle=True) for r in K.FOLDS]
        g = {"fold": np.concatenate([np.full(len(x["y_uji"]), r) for r, x in zip(K.FOLDS, z)]),
             "y": np.concatenate([x["y_uji"] for x in z]).astype(int),
             "y_fsd": z[0]["y_fsd"].astype(int)}
        for k in z[0].files:
            if k.startswith("p_") and k not in ("p_fsd", "p_alarm"):
                g[k] = np.concatenate([x[k] for x in z]).astype(np.float64)
        g["p_fsd"] = np.stack([x["p_fsd"] for x in z]).astype(np.float64)
        g["p_alarm"] = np.stack([x["p_alarm"] for x in z]).astype(np.float64)
        # kategori pengecoh dari nama berkas ESC-50 ("fold-src-take-target.wav"), tanpa membaca data/
        g["kat_alarm"] = np.array([TARGET_PENGECOH[int(str(n).rsplit("-", 1)[1].split(".")[0])]
                                   for n in z[0]["nama_alarm"]])
        out[kode][seed] = g
    return out


def selang(v, tingkat=0.95):
    a = (1 - tingkat) / 2
    return [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]


# ---------------------------------------------------------------------------------------------
# H3 dan H4 (deskriptif)
# ---------------------------------------------------------------------------------------------
def h3(hm, rng_seed=0):
    """F1(E3a) - F1(E3b), rata-rata atas 4 SNR x 2 jenis derau per kelompok; bootstrap berpasangan."""
    y = hm[0]["y"]
    seeds = sorted(hm)
    rng = np.random.RandomState(rng_seed)
    idx_all = rng.randint(0, len(y), (K.N_BOOTSTRAP, len(y)))

    def rata(kelompok, idx=None):
        nilai = []
        for kat in kelompok:
            for snr in K.SNR_UJI:
                P = np.stack([hm[s][f"p_{kat}_{snr}"].argmax(1) for s in seeds])
                if idx is None:
                    nilai.append(np.mean([macro_f1(y, p) for p in P]))
                else:
                    nilai.append(np.concatenate([_f1_batch(y, P, idx[i:i + 500]) for i in range(0, len(idx), 500)]))
        return np.mean(nilai, axis=0)

    titik_a, titik_b = rata(K.DERAU_TERLIHAT), rata(K.DERAU_TAK_TERLIHAT)
    v = rata(K.DERAU_TERLIHAT, idx_all) - rata(K.DERAU_TAK_TERLIHAT, idx_all)
    per_snr = {}
    for snr in K.SNR_UJI:
        fa = np.mean([macro_f1(y, hm[s][f"p_{k}_{snr}"].argmax(1)) for s in seeds for k in K.DERAU_TERLIHAT])
        fb = np.mean([macro_f1(y, hm[s][f"p_{k}_{snr}"].argmax(1)) for s in seeds for k in K.DERAU_TAK_TERLIHAT])
        per_snr[snr] = dict(E3a=float(fa), E3b=float(fb), selisih=float(fa - fb))
    return dict(f1_E3a=float(titik_a), f1_E3b=float(titik_b), selisih_a_min_b=float(titik_a - titik_b),
                selang95=selang(v), per_snr=per_snr)


def h4(hm, rng_seed=0):
    """F1(FSD50K) - F1(ESC-50); dua himpunan klip berbeda, jadi bootstrap independen."""
    seeds = sorted(hm)
    y, yf = hm[0]["y"], hm[0]["y_fsd"]
    Pe = np.stack([hm[s]["p_bersih"].argmax(1) for s in seeds])
    Pf = np.concatenate([hm[s]["p_fsd"].argmax(2) for s in seeds])          # (fold x seed, 155)
    rng = np.random.RandomState(rng_seed)
    ie = rng.randint(0, len(y), (K.N_BOOTSTRAP, len(y)))
    i_f = rng.randint(0, len(yf), (K.N_BOOTSTRAP, len(yf)))
    ve = np.concatenate([_f1_batch(y, Pe, ie[i:i + 500]) for i in range(0, K.N_BOOTSTRAP, 500)])
    vf = np.concatenate([_f1_batch(yf, Pf, i_f[i:i + 500]) for i in range(0, K.N_BOOTSTRAP, 500)])
    fe = float(np.mean([macro_f1(y, p) for p in Pe]))
    ff = float(np.mean([macro_f1(yf, p) for p in Pf]))
    return dict(f1_esc50=fe, f1_fsd50k=ff, selisih_fsd_min_esc=ff - fe, selang95=selang(vf - ve),
                selang95_fsd50k=selang(vf), n_klip_fsd50k=int(len(yf)))


# ---------------------------------------------------------------------------------------------
# Metrik pendukung dengan kelima seed
# ---------------------------------------------------------------------------------------------
def pendukung(hm):
    seeds = sorted(hm)
    y, yf = hm[0]["y"], hm[0]["y_fsd"]
    km_bersih = np.zeros((NK, NK), int)
    km_fsd = np.zeros((NK, NK), int)
    alarm, lolos = [], []
    for s in seeds:
        p = hm[s]["p_bersih"].argmax(1)
        np.add.at(km_bersih, (y, p), 1)
        for pf in hm[s]["p_fsd"].argmax(2):
            np.add.at(km_fsd, (yf, pf), 1)
        alarm.append(np.mean(p[y == LATAR] != LATAR))
        lolos.append(np.mean(p[y != LATAR] == LATAR))
    # E5 dirinci: per kategori pengecoh, dan kelas berisiko yang paling sering ditebak
    kat = hm[seeds[0]]["kat_alarm"]
    pa = np.stack([hm[s]["p_alarm"].argmax(2) for s in seeds])        # (seed, fold, 160)
    e5_kat = {k: float(np.mean(pa[:, :, kat == k] != LATAR)) for k in TARGET_PENGECOH.values()}
    jadi = pa[pa != LATAR]
    e5_jadi = {K.KELAS[k]: float(np.mean(jadi == k)) for k in range(NK) if k != LATAR}
    return dict(e5_per_kategori=e5_kat, e5_ditebak_sebagai=e5_jadi,laju_alarm_palsu=float(np.mean(alarm)), laju_alarm_palsu_seed=[float(a) for a in alarm],
                laju_lolos=float(np.mean(lolos)), laju_lolos_seed=[float(a) for a in lolos],
                kebingungan_bersih=km_bersih.tolist(), kebingungan_fsd50k=km_fsd.tolist(),
                catatan="kebingungan = jumlah atas semua seed (bersih: 400 klip x seed; FSD50K: 155 klip x 5 model fold x seed)")


# ---------------------------------------------------------------------------------------------
# AUROC dan mAP
# ---------------------------------------------------------------------------------------------
def _matriks_pasangan(s_pos, s_neg):
    """G[i, j] = 1 bila skor positif i > skor negatif j, 0,5 bila sama."""
    return (s_pos[:, None] > s_neg[None, :]) + 0.5 * (s_pos[:, None] == s_neg[None, :])


def _bobot_bootstrap(rng, n, B):
    return np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(B)]).astype(np.float64)


def auroc(hm, rng_seed=0):
    """Skor risiko = 1 - p(latar). (a) berisiko vs latar pada ESC-50 bersih. (b) berisiko ESC-50 vs
    klip pengecoh E5 (setiap klip pengecoh diprediksi oleh 5 model fold; kelimanya ikut sebagai negatif)."""
    seeds = sorted(hm)
    y = hm[0]["y"]
    pos = np.flatnonzero(y != LATAR)
    neg = np.flatnonzero(y == LATAR)
    G_a, G_b = [], []
    for s in seeds:
        r = 1 - hm[s]["p_bersih"][:, LATAR]
        G_a.append(_matriks_pasangan(r[pos], r[neg]))
        ra = 1 - hm[s]["p_alarm"][:, :, LATAR]                  # (5 fold, 160)
        G_b.append(_matriks_pasangan(r[pos], ra.T.reshape(-1)))  # kolom: klip j, fold 1..5
    G_a, G_b = np.mean(G_a, 0), np.mean(G_b, 0)                 # rata-rata seed di tiap pasangan
    n_alarm = hm[seeds[0]]["p_alarm"].shape[1]
    rng = np.random.RandomState(rng_seed)
    B = K.N_BOOTSTRAP
    wp = _bobot_bootstrap(rng, len(pos), B)
    wn = _bobot_bootstrap(rng, len(neg), B)
    wa = np.repeat(_bobot_bootstrap(rng, n_alarm, B), len(K.FOLDS), axis=1)
    va = np.einsum("bi,ij,bj->b", wp, G_a, wn) / (wp.sum(1) * wn.sum(1))
    vb = np.einsum("bi,ij,bj->b", wp, G_b, wa) / (wp.sum(1) * wa.sum(1))
    return dict(berisiko_vs_latar=dict(auroc=float(G_a.mean()), selang95=selang(va)),
                berisiko_vs_pengecoh=dict(auroc=float(G_b.mean()), selang95=selang(vb)))


def map_kelas(hm):
    seeds = sorted(hm)
    y = hm[0]["y"]
    per_seed = []
    for s in seeds:
        p = hm[s]["p_bersih"]
        per_seed.append([average_precision_score(y == k, p[:, k]) for k in range(NK)])
    per_seed = np.array(per_seed)
    return dict(mAP=float(per_seed.mean()), mAP_seed_min_maks=[float(per_seed.mean(1).min()), float(per_seed.mean(1).max())],
                AP_per_kelas={K.KELAS[k]: float(per_seed[:, k].mean()) for k in range(NK)})


# ---------------------------------------------------------------------------------------------
# Kalibrasi
# ---------------------------------------------------------------------------------------------
def kalibrasi(hm):
    seeds = sorted(hm)
    y = hm[0]["y"]
    tepi = np.linspace(0, 1, N_BIN_ECE + 1)
    ece, yakin_semua, benar_semua = [], [], []
    for s in seeds:
        p = hm[s]["p_bersih"]
        yakin, benar = p.max(1), (p.argmax(1) == y).astype(float)
        b = np.clip(np.digitize(yakin, tepi[1:-1]), 0, N_BIN_ECE - 1)
        e = sum(np.sum(b == i) / len(y) * abs(benar[b == i].mean() - yakin[b == i].mean())
                for i in range(N_BIN_ECE) if np.any(b == i))
        ece.append(e)
        yakin_semua.append(yakin); benar_semua.append(benar)
    yakin, benar = np.concatenate(yakin_semua), np.concatenate(benar_semua)
    b = np.clip(np.digitize(yakin, tepi[1:-1]), 0, N_BIN_ECE - 1)
    bins = [dict(bawah=float(tepi[i]), atas=float(tepi[i + 1]), n=int(np.sum(b == i)),
                 yakin=float(yakin[b == i].mean()) if np.any(b == i) else None,
                 akurasi=float(benar[b == i].mean()) if np.any(b == i) else None) for i in range(N_BIN_ECE)]
    return dict(ECE=float(np.mean(ece)), ECE_seed_min_maks=[float(min(ece)), float(max(ece))],
                yakin_median=float(np.median(yakin)), akurasi=float(benar.mean()), bin=bins)


# ---------------------------------------------------------------------------------------------
# Ambang penolakan (eksploratif)
# ---------------------------------------------------------------------------------------------
def _alarm(p, tau):
    """p (..., 5) -> bool alarm untuk setiap tau: kelas tebakan berisiko dan keyakinan >= tau."""
    berisiko = p.argmax(-1) != LATAR
    return berisiko[..., None] & (p.max(-1)[..., None] >= tau)


def ambang(hm, rng_seed=0):
    seeds = sorted(hm)
    y, fold = hm[0]["y"], hm[0]["fold"]
    risiko = y != LATAR
    n_alarm = hm[seeds[0]]["p_alarm"].shape[1]
    hasil_per = []                       # per (seed, fold)
    e5_dasar = np.zeros((len(seeds), n_alarm))
    e5_tau = np.zeros((len(seeds), n_alarm))
    kurva_det, kurva_e5, kurva_latar = [], [], []
    for si, s in enumerate(seeds):
        p, pa = hm[s]["p_bersih"], hm[s]["p_alarm"]
        A = _alarm(p, TAU)                                  # (400, n_tau)
        kurva_det.append(A[risiko].mean(0)); kurva_latar.append(A[~risiko].mean(0))
        kurva_e5.append(_alarm(pa, TAU).mean((0, 1)))
        for ri, r in enumerate(K.FOLDS):
            lain = fold != r
            det = A[lain & risiko].mean(0)
            boleh = det >= det[0] - TURUN_DETEKSI_MAKS
            tau = float(TAU[np.flatnonzero(boleh).max()])
            ini = fold == r
            a0 = _alarm(p[ini], np.array([0.0]))[:, 0]
            at = _alarm(p[ini], np.array([tau]))[:, 0]
            pred_tau = np.where(at, p[ini].argmax(1), LATAR)  # ditolak -> dianggap latar
            ea0 = _alarm(pa[ri], np.array([0.0]))[:, 0]
            eat = _alarm(pa[ri], np.array([tau]))[:, 0]
            e5_dasar[si] += ea0 / len(K.FOLDS)
            e5_tau[si] += eat / len(K.FOLDS)
            hasil_per.append(dict(seed=s, fold=r, tau=tau,
                                  deteksi_0=float(a0[risiko[ini]].mean()), deteksi_tau=float(at[risiko[ini]].mean()),
                                  alarm_latar_0=float(a0[~risiko[ini]].mean()), alarm_latar_tau=float(at[~risiko[ini]].mean()),
                                  f1_0=macro_f1(y[ini], p[ini].argmax(1)), f1_tau=macro_f1(y[ini], pred_tau),
                                  e5_0=float(ea0.mean()), e5_tau=float(eat.mean())))
    rata = {k: float(np.mean([h[k] for h in hasil_per])) for k in hasil_per[0] if k not in ("seed", "fold")}
    rng = np.random.RandomState(rng_seed)
    idx = rng.randint(0, n_alarm, (K.N_BOOTSTRAP, n_alarm))
    d0, dt = e5_dasar.mean(0), e5_tau.mean(0)               # per klip pengecoh, rata-rata seed dan fold
    v_turun = d0[idx].mean(1) - dt[idx].mean(1)
    return dict(kriteria=f"tau terbesar dengan deteksi >= deteksi(tau=0) - {TURUN_DETEKSI_MAKS:.2f} pada fold lain",
                rata_rata=rata, tau_min_maks=[min(h["tau"] for h in hasil_per), max(h["tau"] for h in hasil_per)],
                e5_turun=float(d0.mean() - dt.mean()), e5_turun_selang95=selang(v_turun),
                per_seed_fold=hasil_per), \
        dict(tau=TAU.tolist(), deteksi=np.mean(kurva_det, 0).tolist(), alarm_latar=np.mean(kurva_latar, 0).tolist(),
             alarm_pengecoh=np.mean(kurva_e5, 0).tolist())


# ---------------------------------------------------------------------------------------------
def main():
    t0 = time.time()
    h = muat_prob()
    model = [m for m in "ABCDE" if m in h]
    lap = {"waktu": time.strftime("%Y-%m-%d %H:%M"), "seed": {m: sorted(h[m]) for m in model},
           "deskriptif": {}, "eksploratif": {}}
    kurva = {"ambang": {}, "reliabilitas": {}}
    for m in model:
        hm = h[m]
        d = dict(H3=h3(hm), H4=h4(hm), pendukung=pendukung(hm), auroc=auroc(hm), map=map_kelas(hm))
        kal = kalibrasi(hm)
        d["kalibrasi"] = {k: v for k, v in kal.items() if k != "bin"}
        kurva["reliabilitas"][m] = kal["bin"]
        lap["deskriptif"][m] = d
        a, kv = ambang(hm)
        lap["eksploratif"][m] = a
        kurva["ambang"][m] = kv
        print(f"{m} selesai ({time.time() - t0:.0f} s)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ringkasan.json").write_text(json.dumps(lap, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "kurva.json").write_text(json.dumps(kurva, ensure_ascii=False), encoding="utf-8")
    tulis_md(lap, model)


def tulis_md(lap, model):
    D, X = lap["deskriptif"], lap["eksploratif"]
    pt = lambda v: f"{v * 100:+.1f}"
    md = ["# Hasil L11: analisis lanjutan dari prediksi L10", "",
          "Tidak ada pelatihan ulang. Selang = bootstrap per klip, 10.000 kali, 95%.", "",
          "## Deskriptif", "",
          "### H3: derau terlihat (E3a) vs tak terlihat (E3b)", "",
          "Rata-rata macro-F1 atas SNR 20/10/5/0 dB. H3 memprediksi E3b < E3a (selisih positif).", "",
          "| Model | E3a | E3b | E3a − E3b (poin) | selang 95% |", "|---|---|---|---|---|"]
    for m in model:
        v = D[m]["H3"]
        md.append(f"| {m} | {v['f1_E3a']:.3f} | {v['f1_E3b']:.3f} | {pt(v['selisih_a_min_b'])} | "
                  f"[{pt(v['selang95'][0])}, {pt(v['selang95'][1])}] |")
    md += ["", "### H4: FSD50K vs ESC-50", "", "H4 memprediksi FSD50K < ESC-50 (selisih negatif).", "",
           "| Model | ESC-50 | FSD50K | FSD50K − ESC-50 (poin) | selang 95% |", "|---|---|---|---|---|"]
    for m in model:
        v = D[m]["H4"]
        md.append(f"| {m} | {v['f1_esc50']:.3f} | {v['f1_fsd50k']:.3f} | {pt(v['selisih_fsd_min_esc'])} | "
                  f"[{pt(v['selang95'][0])}, {pt(v['selang95'][1])}] |")
    md += ["", "### Metrik tanpa ambang, kalibrasi, dan metrik pendukung (5 seed)", "",
           "| Model | AUROC berisiko vs latar | AUROC berisiko vs pengecoh | mAP | ECE | alarm palsu (5 seed) | lolos (5 seed) |",
           "|---|---|---|---|---|---|---|"]
    for m in model:
        v = D[m]
        a, b = v["auroc"]["berisiko_vs_latar"], v["auroc"]["berisiko_vs_pengecoh"]
        md.append(f"| {m} | {a['auroc']:.3f} [{a['selang95'][0]:.3f}, {a['selang95'][1]:.3f}] | "
                  f"{b['auroc']:.3f} [{b['selang95'][0]:.3f}, {b['selang95'][1]:.3f}] | {v['map']['mAP']:.3f} | "
                  f"{v['kalibrasi']['ECE']:.3f} | {v['pendukung']['laju_alarm_palsu']:.1%} | {v['pendukung']['laju_lolos']:.1%} |")
    md += ["", "## Eksploratif: ambang penolakan (dirancang setelah melihat E5)", "",
           f"Kriteria: {X[model[0]]['kriteria']}. tau dipilih per fold dari fold lain (cross-fitting); "
           "klip pengecoh tidak dipakai untuk memilih.", "",
           "| Model | tau (min–maks) | deteksi berisiko 0 → tau | alarm palsu latar 0 → tau | pengecoh E5 0 → tau | turun E5 (poin) [selang] | macro-F1 0 → tau |",
           "|---|---|---|---|---|---|---|"]
    for m in model:
        x = X[m]; r = x["rata_rata"]
        md.append(f"| {m} | {x['tau_min_maks'][0]:.2f}–{x['tau_min_maks'][1]:.2f} | {r['deteksi_0']:.1%} → {r['deteksi_tau']:.1%} | "
                  f"{r['alarm_latar_0']:.1%} → {r['alarm_latar_tau']:.1%} | {r['e5_0']:.1%} → {r['e5_tau']:.1%} | "
                  f"{x['e5_turun'] * 100:.1f} [{x['e5_turun_selang95'][0] * 100:.1f}, {x['e5_turun_selang95'][1] * 100:.1f}] | "
                  f"{r['f1_0']:.3f} → {r['f1_tau']:.3f} |")
    md += ["", "Hasil eksploratif ini perlu dikonfirmasi pada data baru dan tidak mengubah kesimpulan E1–E5."]
    (OUT / "laporan.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Ditulis: {OUT / 'laporan.md'}")


if __name__ == "__main__":
    main()
