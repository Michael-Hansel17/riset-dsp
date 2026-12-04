"""Gambar siap terbit dari hasil L10 dan L11, dalam bahasa Inggris dan Indonesia. Tidak ada pelatihan;
hanya membaca JSON.

    .venv\\Scripts\\python.exe -m skrip.gambar

Menulis hasil/gambar/en/fig{1..6}_*.png|pdf (paper bahasa Inggris) dan
hasil/gambar/id/gambar{1..6}_*.png|pdf (paper bahasa Indonesia); nomor berkas = nomor gambar di paper. PNG 300 dpi; PDF vektor tanpa cap waktu.

Aturan visual: satu palet kategoris tetap untuk model A-E (urutan slot tidak pernah berubah, lolos
uji buta warna), setiap model juga punya penanda dan gaya garis sendiri agar terbaca dalam cetak
hitam-putih, grid tipis, dan label langsung secukupnya. Judul dan keterangan lengkap ada di caption
paper; di dalam gambar hanya ada judul panel singkat.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from eksperimen import konfig as K

OUT = K.HASIL / "gambar"
MODEL = ["A", "B", "C", "D", "E"]
WARNA = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#ee7fac"}
PENANDA = {"A": "o", "B": "s", "C": "D", "D": "^", "E": "v"}
GARIS = {"A": "-", "B": "--", "C": "-", "D": "-.", "E": ":"}
TINTA, TINTA2, GRID = "#191919", "#666666", "#e6e6e6"
BIRU = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "text.color": TINTA, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})

TEKS = {
    "en": dict(
        desimal=".",
        berkas=["fig1_main_result", "fig3_noise", "fig2_confusion", "fig4_distractors", "fig6_cost", "fig5_calibration"],
        nama={"A": "A · OpenBEATs frozen", "B": "B · OpenBEATs fine-tuned", "C": "C · EAT fine-tuned",
              "D": "D · Cnn14 fine-tuned", "E": "E · log-mel + logistic regression"},
        kelas=["footsteps", "door", "glass\nbreaking", "night\nactivity", "background"],
        g1_x="macro-F1 on clean ESC-50 test clips (n = 400)",
        g1_leg=["pooled estimate", "95% bootstrap interval", "single fold"],
        g2_judul=["(a) noise seen in training (rain, wind)", "(b) unseen noise (washing machine, vacuum cleaner)"],
        g2_x="SNR (dB)", bersih="clean", g2_y="macro-F1",
        g3_x="predicted class", g3_y="true class",
        g4_x="detection rate of risk-class ESC-50 clips (%)", g4_y="false alarms on distractor clips (%)",
        g4_leg=["no threshold (τ = 0)", "cross-fitted threshold"],
        g5_x="CPU latency per 1-s clip (ms)", g5_y="macro-F1 on ESC-50",
        g6_x="confidence", g6_y="accuracy"),
    "id": dict(
        desimal=",",
        berkas=["gambar1_hasil_utama", "gambar3_derau", "gambar2_kebingungan", "gambar4_pengecoh", "gambar6_biaya",
                "gambar5_kalibrasi"],
        nama={"A": "A · OpenBEATs beku", "B": "B · OpenBEATs fine-tune", "C": "C · EAT fine-tune",
              "D": "D · Cnn14 fine-tune", "E": "E · log-mel + regresi logistik"},
        kelas=["langkah\nkaki", "pintu", "kaca\npecah", "aktivitas\nmalam", "latar"],
        g1_x="macro-F1 pada klip uji ESC-50 bersih (n = 400)",
        g1_leg=["estimasi gabungan", "selang bootstrap 95%", "satu fold"],
        g2_judul=["(a) derau terlihat saat latih (hujan, angin)", "(b) derau tak terlihat (mesin cuci, penyedot debu)"],
        g2_x="SNR (dB)", bersih="bersih", g2_y="macro-F1",
        g3_x="kelas tebakan", g3_y="kelas sebenarnya",
        g4_x="laju deteksi klip kelas berisiko ESC-50 (%)", g4_y="alarm palsu pada klip pengecoh (%)",
        g4_leg=["tanpa ambang (τ = 0)", "ambang hasil cross-fitting"],
        g5_x="latensi CPU per klip 1 detik (ms)", g5_y="macro-F1 pada ESC-50",
        g6_x="keyakinan", g6_y="akurasi"),
}


def angka(x, T, d=3):
    return f"{x:.{d}f}".replace(".", T["desimal"])


def format_sumbu(ax, T, sumbu="xy"):
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", T["desimal"]))
    if "x" in sumbu:
        ax.xaxis.set_major_formatter(f)
    if "y" in sumbu:
        ax.yaxis.set_major_formatter(f)


def baca(p):
    return json.loads((K.HASIL / p).read_text(encoding="utf-8"))


def simpan(fig, bahasa, nama):
    d = OUT / bahasa
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None} if ext == "pdf" else {}      # tanpa cap waktu: berkas identik tiap dijalankan
        fig.savefig(d / f"{nama}.{ext}", metadata=meta)
    plt.close(fig)
    print("ditulis", f"{bahasa}/{nama}")


# 1. Hasil utama: macro-F1 + selang 95% + titik per fold -------------------------------------
def gambar1(l10, T):
    from matplotlib.lines import Line2D
    b = l10["bersih"]
    urut = sorted(MODEL, key=lambda m: b[m]["f1_gabungan"])
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for i, m in enumerate(urut):
        lo, hi = b[m]["selang95"]
        ax.plot([lo, hi], [i, i], color=TINTA, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(b[m]["f1_per_fold"], [i + 0.22] * 5, s=12, color=TINTA2, alpha=0.7, lw=0, zorder=2)
        ax.scatter([b[m]["f1_gabungan"]], [i], s=46, color=WARNA[m], marker=PENANDA[m],
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(hi + 0.012, i, f"{angka(b[m]['f1_gabungan'], T)}  [{angka(lo, T)}; {angka(hi, T)}]",
                va="center", fontsize=8, color=TINTA)
    ax.set_yticks(range(len(urut)), [T["nama"][m] for m in urut])
    ax.set_xlim(0.4, 1.08)
    ax.set_xlabel(T["g1_x"])
    format_sumbu(ax, T, "x")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=TINTA2, markersize=6, label=T["g1_leg"][0]),
                       Line2D([], [], color=TINTA, lw=2, label=T["g1_leg"][1]),
                       Line2D([], [], marker="o", ls="", color=TINTA2, alpha=0.7, markersize=3, label=T["g1_leg"][2])],
              loc="upper left", fontsize=7.5)
    simpan(fig, T["_bahasa"], T["berkas"][0])


# 2. Ketahanan derau: E3a vs E3b -------------------------------------------------------------
def gambar2(l10, T):
    b, e3 = l10["bersih"], l10["E3"]
    x = [T["bersih"], "20", "10", "5", "0"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, grup, judul in [(axs[0], "E3a", T["g2_judul"][0]), (axs[1], "E3b", T["g2_judul"][1])]:
        for m in MODEL:
            y = [b[m]["f1_gabungan"]] + [e3[m][grup][s]["f1"] for s in ["20", "10", "5", "0"]]
            ax.plot(range(5), y, color=WARNA[m], ls=GARIS[m], lw=2, marker=PENANDA[m], ms=6,
                    markeredgecolor="white", markeredgewidth=1, label=T["nama"][m])
        ax.set_xticks(range(5), x)
        ax.set_xlabel(T["g2_x"])
        ax.set_title(judul, loc="left")
        ax.set_ylim(0.2, 1.0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", T["desimal"])))
    axs[0].set_ylabel(T["g2_y"])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12), fontsize=8)
    fig.tight_layout()
    simpan(fig, T["_bahasa"], T["berkas"][1])


# 3. Matriks kebingungan (5 seed, dinormalkan per baris) -------------------------------------
def gambar3(l11, T):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("biru", BIRU)
    label = T["kelas"]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5))
    for ax, m in zip(axs, ["C", "E"]):
        km = np.array(l11["deskriptif"][m]["pendukung"]["kebingungan_bersih"], float)
        n = km.sum(1, keepdims=True)
        pr = km / n
        ax.imshow(pr, cmap=cmap, vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{pr[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if pr[i, j] > 0.55 else TINTA)
        ax.set_xticks(range(5), [l.replace(chr(10), " ") for l in label], fontsize=7.5, rotation=35, ha="right",
                      rotation_mode="anchor")
        ax.set_yticks(range(5), [f"{l.replace(chr(10), ' ')} (n={int(n[i, 0] / len(l11['seed'][m]))})"
                                 for i, l in enumerate(label)], fontsize=7.5)
        ax.set_xlabel(T["g3_x"])
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.set_title(("(a) " if m == "C" else "(b) ") + T["nama"][m], loc="left")
    axs[0].set_ylabel(T["g3_y"])
    fig.tight_layout()
    simpan(fig, T["_bahasa"], T["berkas"][2])


# 4. Pengecoh: deteksi vs alarm palsu pengecoh saat ambang digeser (eksploratif) -------------
def gambar4(l11, kurva, T):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for m in MODEL:
        k = kurva["ambang"][m]
        det, pen = np.array(k["deteksi"]) * 100, np.array(k["alarm_pengecoh"]) * 100
        ax.plot(det, pen, color=WARNA[m], ls=GARIS[m], lw=1.8, zorder=2)
    for m in MODEL:                                  # penanda di atas semua garis agar tidak tertutup
        k = kurva["ambang"][m]
        ax.scatter([k["deteksi"][0] * 100], [k["alarm_pengecoh"][0] * 100], s=52, marker=PENANDA[m],
                   facecolor="white", edgecolor=WARNA[m], lw=1.8, zorder=5)
        r = l11["eksploratif"][m]["rata_rata"]
        ax.scatter([r["deteksi_tau"] * 100], [r["e5_tau"] * 100], s=58, marker=PENANDA[m], color=WARNA[m],
                   edgecolor=TINTA, lw=0.8, zorder=6)
    model_leg = [Line2D([], [], color=WARNA[m], ls=GARIS[m], lw=1.8, marker=PENANDA[m], ms=6,
                        markerfacecolor=WARNA[m], markeredgecolor="white", label=T["nama"][m]) for m in MODEL]
    titik_leg = [Line2D([], [], ls="", marker="o", ms=6, markerfacecolor="white", markeredgecolor=TINTA2,
                        label=T["g4_leg"][0]),
                 Line2D([], [], ls="", marker="o", ms=6, color=TINTA2, markeredgecolor=TINTA, label=T["g4_leg"][1])]
    ax.legend(handles=model_leg + titik_leg, loc="upper left", fontsize=7.5)
    ax.set_xlim(40, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel(T["g4_x"])
    ax.set_ylabel(T["g4_y"])
    simpan(fig, T["_bahasa"], T["berkas"][3])


# 5. Biaya vs akurasi --------------------------------------------------------------------------
def gambar5(l10, biaya, T):
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    geser = {"A": (8, -4), "B": (8, -10), "C": (8, 2), "D": (8, 2)}
    for m in ["A", "B", "C", "D"]:
        c = biaya["model"][m]
        f1 = l10["bersih"][m]["f1_gabungan"]
        ax.scatter([c["latensi_cpu_ms"]], [f1], s=60, marker=PENANDA[m], color=WARNA[m], edgecolor="white", lw=1.2, zorder=3)
        ax.annotate(f"{m}  {c['latensi_cpu_ms']:.0f} ms CPU · {c['latensi_gpu_ms']:.0f} ms GPU · {c['ukuran_mb']:.0f} MB",
                    (c["latensi_cpu_ms"], f1), xytext=geser[m], textcoords="offset points", fontsize=7.5, va="center")
    ax.set_xlim(95, 200)
    ax.set_ylim(0.75, 0.95)
    ax.set_xlabel(T["g5_x"])
    ax.set_ylabel(T["g5_y"])
    format_sumbu(ax, T)
    simpan(fig, T["_bahasa"], T["berkas"][4])


# 6. Diagram reliabilitas (kalibrasi) --------------------------------------------------------
def gambar6(l11, kurva, T):
    fig, axs = plt.subplots(1, 5, figsize=(9.0, 2.3), sharey=True)
    for ax, m in zip(axs, MODEL):
        bins = [b for b in kurva["reliabilitas"][m] if b["n"] > 0]
        tengah = [(b["bawah"] + b["atas"]) / 2 for b in bins]
        ax.plot([0, 1], [0, 1], color=TINTA2, lw=0.8, ls="--")
        ax.bar(tengah, [b["akurasi"] for b in bins], width=1 / 15 - 0.008, color=WARNA[m], edgecolor="white", lw=0)
        ax.set_title(f"{m} · ECE {angka(l11['deskriptif'][m]['kalibrasi']['ECE'], T)}", loc="left")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        format_sumbu(ax, T)
        ax.set_xlabel(T["g6_x"])
    axs[0].set_ylabel(T["g6_y"])
    simpan(fig, T["_bahasa"], T["berkas"][5])


def main():
    l10, l11 = baca("L10/laporan.json"), baca("L11/ringkasan.json")
    kurva, biaya = baca("L11/kurva.json"), baca("biaya.json")
    for bahasa, T in TEKS.items():
        T = dict(T, _bahasa=bahasa)
        gambar1(l10, T); gambar2(l10, T); gambar3(l11, T); gambar4(l11, kurva, T)
        gambar5(l10, biaya, T); gambar6(l11, kurva, T)


if __name__ == "__main__":
    main()
