"""Gambar siap terbit dari hasil L10 dan L11. Tidak ada pelatihan; hanya membaca JSON.

    .venv\\Scripts\\python.exe -m skrip.gambar

Menulis hasil/gambar/gambarN_*.png (300 dpi) dan .pdf.

Aturan visual: satu palet kategoris tetap untuk model A-E (urutan slot tidak pernah berubah, lolos
uji buta warna), setiap model juga punya penanda dan gaya garis sendiri agar terbaca dalam cetak
hitam-putih, grid tipis, dan label langsung secukupnya.
"""
import json
import locale

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eksperimen import konfig as K

OUT = K.HASIL / "gambar"
MODEL = ["A", "B", "C", "D", "E"]
NAMA = {"A": "A · OpenBEATs beku", "B": "B · OpenBEATs fine-tune", "C": "C · EAT fine-tune",
        "D": "D · Cnn14 fine-tune", "E": "E · log-mel + regresi logistik"}
WARNA = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#ee7fac"}
PENANDA = {"A": "o", "B": "s", "C": "D", "D": "^", "E": "v"}
GARIS = {"A": "-", "B": "--", "C": "-", "D": "-.", "E": ":"}
TINTA, TINTA2, GRID = "#191919", "#666666", "#e6e6e6"
BIRU = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "text.color": TINTA, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})

# koma desimal gaya Indonesia pada sumbu (bila locale tersedia) dan pada teks
for _nama in ("Indonesian_Indonesia.1252", "id_ID.UTF-8", "id_ID"):
    try:
        locale.setlocale(locale.LC_NUMERIC, _nama)
        plt.rcParams["axes.formatter.use_locale"] = True
        break
    except locale.Error:
        pass


def k(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def baca(p):
    return json.loads((K.HASIL / p).read_text(encoding="utf-8"))


def simpan(fig, nama):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None} if ext == "pdf" else {}      # tanpa cap waktu: berkas identik tiap dijalankan
        fig.savefig(OUT / f"{nama}.{ext}", metadata=meta)
    plt.close(fig)
    print("ditulis", nama)


# 1. Hasil utama: macro-F1 + selang 95% + titik per fold -------------------------------------
def gambar1(l10):
    b = l10["bersih"]
    urut = sorted(MODEL, key=lambda m: b[m]["f1_gabungan"])
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for i, m in enumerate(urut):
        lo, hi = b[m]["selang95"]
        ax.plot([lo, hi], [i, i], color=TINTA, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(b[m]["f1_per_fold"], [i + 0.22] * 5, s=12, color=TINTA2, alpha=0.7, lw=0, zorder=2)
        ax.scatter([b[m]["f1_gabungan"]], [i], s=46, color=WARNA[m], marker=PENANDA[m],
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(hi + 0.012, i, f"{k(b[m]['f1_gabungan'])}  [{k(lo)}; {k(hi)}]", va="center", fontsize=8, color=TINTA)
    ax.set_yticks(range(len(urut)), [NAMA[m] for m in urut])
    ax.set_xlim(0.4, 1.08)
    ax.set_xlabel("macro-F1 pada ESC-50 bersih (400 klip uji, 5 fold × 5 seed)")
    ax.set_title("Macro-F1 per model: titik = gabungan, garis = selang bootstrap 95%, titik kecil = tiap fold",
                 loc="left", fontsize=9)
    ax.grid(axis="y", visible=False)
    simpan(fig, "gambar1_hasil_utama")


# 2. Ketahanan derau: E3a vs E3b -------------------------------------------------------------
def gambar2(l10):
    b, e3 = l10["bersih"], l10["E3"]
    x = ["bersih", "20", "10", "5", "0"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, grup, judul in [(axs[0], "E3a", "E3a · derau terlihat saat latih (hujan, angin)"),
                            (axs[1], "E3b", "E3b · derau tak terlihat (mesin cuci, vacuum)")]:
        for m in MODEL:
            y = [b[m]["f1_gabungan"]] + [e3[m][grup][s]["f1"] for s in ["20", "10", "5", "0"]]
            ax.plot(range(5), y, color=WARNA[m], ls=GARIS[m], lw=2, marker=PENANDA[m], ms=6,
                    markeredgecolor="white", markeredgewidth=1, label=NAMA[m])
        ax.set_xticks(range(5), x)
        ax.set_xlabel("SNR (dB)")
        ax.set_title(judul, loc="left")
        ax.set_ylim(0.2, 1.0)
    axs[0].set_ylabel("macro-F1")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12), fontsize=8)
    fig.tight_layout()
    simpan(fig, "gambar2_derau")


# 3. Matriks kebingungan (5 seed, dinormalkan per baris) -------------------------------------
def gambar3(l11):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("biru", BIRU)
    label = ["langkah\nkaki", "pintu", "kaca\npecah", "aktivitas\nmalam", "latar"]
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
        ax.set_xticks(range(5), label, fontsize=7.5)
        ax.set_yticks(range(5), [f"{l.replace(chr(10), ' ')} (n={int(n[i, 0] / len(l11['seed'][m]))})"
                                 for i, l in enumerate(label)], fontsize=7.5)
        ax.set_xlabel("ditebak sebagai")
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.set_title(NAMA[m], loc="left")
    axs[0].set_ylabel("kelas sebenarnya")
    fig.suptitle("Matriks kebingungan ESC-50 bersih, % per baris, gabungan 5 fold × semua seed",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    simpan(fig, "gambar3_kebingungan")


# 4. Pengecoh: deteksi vs alarm palsu pengecoh saat ambang digeser (eksploratif) -------------
def gambar4(l11, kurva):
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
    ax.legend(handles=[Line2D([], [], color=WARNA[m], ls=GARIS[m], lw=1.8, marker=PENANDA[m], ms=6,
                              markerfacecolor=WARNA[m], markeredgecolor="white", label=NAMA[m]) for m in MODEL],
              loc="upper left", fontsize=7.5)
    ax.set_xlim(40, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("deteksi klip berisiko ESC-50 (%)  →  lebih baik")
    ax.set_ylabel("alarm palsu pada pengecoh E5 (%)  ↓  lebih baik")
    ax.set_title("Menggeser ambang keyakinan (eksploratif)\n"
                 "penanda kosong = tanpa ambang · penanda penuh = ambang hasil cross-fitting",
                 loc="left", fontsize=9)
    simpan(fig, "gambar4_pengecoh")


# 5. Biaya vs akurasi --------------------------------------------------------------------------
def gambar5(l10, biaya):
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
    ax.set_xlabel("latensi CPU per klip 1 detik (ms)  ←  lebih cepat")
    ax.set_ylabel("macro-F1 ESC-50")
    ax.set_title(f"Biaya vs akurasi model saraf ({biaya['perangkat_gpu']})\n"
                 f"E tidak digambar: 901 parameter, macro-F1 {k(l10['bersih']['E']['f1_gabungan'])}",
                 loc="left", fontsize=9)
    simpan(fig, "gambar5_biaya")


# 6. Diagram reliabilitas (kalibrasi) --------------------------------------------------------
def gambar6(l11, kurva):
    fig, axs = plt.subplots(1, 5, figsize=(9.0, 2.3), sharey=True)
    for ax, m in zip(axs, MODEL):
        bins = [b for b in kurva["reliabilitas"][m] if b["n"] > 0]
        tengah = [(b["bawah"] + b["atas"]) / 2 for b in bins]
        ax.plot([0, 1], [0, 1], color=TINTA2, lw=0.8, ls="--")
        ax.bar(tengah, [b["akurasi"] for b in bins], width=1 / 15 - 0.008, color=WARNA[m], edgecolor="white", lw=0)
        ax.set_title(f"{m} · ECE {k(l11['deskriptif'][m]['kalibrasi']['ECE'])}", loc="left")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("keyakinan")
    axs[0].set_ylabel("akurasi")
    fig.suptitle("Kalibrasi pada ESC-50 bersih: batang di bawah garis = terlalu yakin, di atas = kurang yakin",
                 x=0.01, ha="left", y=1.08, fontsize=9)
    simpan(fig, "gambar6_kalibrasi")


def main():
    l10, l11 = baca("L10/laporan.json"), baca("L11/ringkasan.json")
    kurva, biaya = baca("L11/kurva.json"), baca("biaya.json")
    gambar1(l10); gambar2(l10); gambar3(l11); gambar4(l11, kurva); gambar5(l10, biaya); gambar6(l11, kurva)


if __name__ == "__main__":
    main()
