"""
review_app.py - aplikasi lokal untuk mendengarkan klip review/ dan mengisi kolom 'putusan'
di review.csv (hasil `python fsd_kurasi.py ekstrak`), hanya dengan keyboard.

Jalankan (di folder kerja, dengan venv):
    .venv\\Scripts\\python.exe review_app.py            # memakai review.csv di folder ini
    .venv\\Scripts\\python.exe review_app.py --csv X.csv

Tombol:
    Y / 1      sesuai label   -> putusan 1, simpan, lanjut
    N / 0      tidak sesuai   -> putusan 0, simpan, lanjut
    S / Kanan  lewati (tidak menulis apa pun)
    Kiri       kembali ke klip sebelumnya
    Spasi / R  putar ulang
    Backspace  hapus putusan klip ini (kembali kosong)
    U          lompat ke klip berikutnya yang belum dinilai
    Esc        keluar

Setiap putusan langsung ditulis ke review.csv lewat berkas sementara + os.replace,
dengan encoding, urutan kolom, dan format yang sama seperti fsd_kurasi.py.
Hanya kolom 'putusan' yang diubah. Tutup review.csv di Excel/LibreOffice selama review.
"""
import argparse, os, sys, time
import tkinter as tk
from tkinter import ttk
import winsound

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsd_kurasi import baca_csv, tulis_csv, YA, TIDAK, CSV_REVIEW  # noqa: E402

KUNCI = ["split", "kelas", "fname", "jendela"]
SEMUA = "(semua)"


def status(p):
    p = str(p).strip().lower()
    return "ya" if p in YA else ("tidak" if p in TIDAK else "")


# ================================ penyimpanan ========================================
class Penyimpan:
    """Menulis putusan ke review.csv secara atomik. Putusan yang gagal ditulis disimpan
    di antrean dan dicoba lagi pada penyimpanan berikutnya."""

    def __init__(self, path):
        self.path = path
        self.antre = {}          # kunci -> nilai putusan yang belum tertulis

    def simpan(self, kunci, nilai):
        """Mengembalikan (berhasil, DataFrame terbaru atau pesan galat)."""
        self.antre[kunci] = nilai
        try:
            df = baca_csv(self.path)
        except Exception as e:                       # berkas sedang dikunci/ditulis pihak lain
            return False, f"gagal membaca {os.path.basename(self.path)}: {e}"
        k = df[KUNCI].agg("\x1f".join, axis=1)
        for kk, v in self.antre.items():
            m = k == "\x1f".join(kk)
            if m.sum() != 1:
                return False, f"baris {kk} tidak ditemukan (unik) di review.csv; jalankan ulang aplikasi"
            df.loc[m, "putusan"] = v
        tmp = self.path + ".tmp"
        galat = None
        for _ in range(10):
            try:
                tulis_csv(df, tmp)
                os.replace(tmp, self.path)
                self.antre.clear()
                return True, df
            except OSError as e:                     # OneDrive/LibreOffice bisa mengunci sesaat
                galat = e
                time.sleep(0.2)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False, f"gagal menulis review.csv ({galat}). Putusan disimpan sementara, akan dicoba lagi."


# ================================ aplikasi ===========================================
class App:
    def __init__(self, root, csv_path):
        self.root, self.csv = root, os.path.abspath(csv_path)
        self.dir = os.path.dirname(self.csv)
        self.penyimpan = Penyimpan(self.csv)
        df = baca_csv(self.csv)
        miss = [c for c in KUNCI + ["file", "putusan", "wajib_dengar"] if c not in df.columns]
        if miss:
            raise SystemExit(f"kolom tidak ada di {self.csv}: {miss}")
        self.rows = df.to_dict("records")
        self.idx_kunci = {tuple(r[c] for c in KUNCI): i for i, r in enumerate(self.rows)}
        self.view, self.pos = [], 0
        self.play_t0 = None
        self.dur = 0.0
        self.wave = None

        root.title("Review klip FSD50K")
        root.geometry("1000x720")
        root.configure(bg="#f4f4f4")
        self._bangun_ui()
        self._ikat_tombol()
        self.terapkan_saringan()
        self._cek_kunci()

    # ---------------------------------------------------------------- UI
    def _bangun_ui(self):
        r = self.root
        atas = tk.Frame(r, bg="#f4f4f4"); atas.pack(fill="x", padx=12, pady=(10, 4))
        splits = [SEMUA] + sorted({x["split"] for x in self.rows})
        kelas = [SEMUA] + sorted({x["kelas"] for x in self.rows})
        self.v_split, self.v_kelas = tk.StringVar(value=SEMUA), tk.StringVar(value=SEMUA)
        self.v_wajib, self.v_belum = tk.BooleanVar(value=True), tk.BooleanVar(value=False)
        tk.Label(atas, text="Split", bg="#f4f4f4").pack(side="left")
        for var, vals, w in [(self.v_split, splits, 8), (None, None, None), (self.v_kelas, kelas, 24)]:
            if var is None:
                tk.Label(atas, text="  Kelas", bg="#f4f4f4").pack(side="left"); continue
            cb = ttk.Combobox(atas, textvariable=var, values=vals, state="readonly", width=w, takefocus=0)
            cb.pack(side="left", padx=4)
            cb.bind("<<ComboboxSelected>>", lambda e: self.terapkan_saringan())
        for var, t in [(self.v_wajib, "hanya wajib_dengar = 1"), (self.v_belum, "hanya belum dinilai")]:
            tk.Checkbutton(atas, text=t, variable=var, bg="#f4f4f4", takefocus=0,
                           command=self.terapkan_saringan).pack(side="left", padx=8)

        self.l_peringatan = tk.Label(r, text="", fg="white", bg="#c62828", font=("Segoe UI", 10, "bold"))

        utama = tk.Frame(r, bg="white", bd=1, relief="solid"); utama.pack(fill="x", padx=12, pady=6)
        self.l_posisi = tk.Label(utama, font=("Segoe UI", 11), bg="white", fg="#555", anchor="e")
        self.l_posisi.pack(fill="x", padx=10, pady=(6, 0))
        self.l_kelas = tk.Label(utama, font=("Segoe UI", 26, "bold"), bg="white", anchor="w")
        self.l_kelas.pack(fill="x", padx=10)
        self.l_info = tk.Label(utama, font=("Consolas", 11), bg="white", anchor="w", justify="left")
        self.l_info.pack(fill="x", padx=10)
        self.l_judul = tk.Label(utama, font=("Segoe UI", 10), bg="white", fg="#444", anchor="w",
                                justify="left", wraplength=950)
        self.l_judul.pack(fill="x", padx=10, pady=(2, 0))
        self.l_flag = tk.Label(utama, font=("Segoe UI", 12, "bold"), bg="white", anchor="w")
        self.l_flag.pack(fill="x", padx=10, pady=(2, 0))
        self.cv = tk.Canvas(utama, height=140, bg="#fafafa", highlightthickness=0)
        self.cv.pack(fill="x", padx=10, pady=8)
        self.cv.bind("<Configure>", lambda e: self._gambar_gelombang())
        self.l_putusan = tk.Label(utama, font=("Segoe UI", 18, "bold"), bg="white", anchor="w")
        self.l_putusan.pack(fill="x", padx=10, pady=(0, 8))

        tk.Label(r, text="Y/1 = sesuai   N/0 = tidak   S/→ = lewati   ← = kembali   "
                         "Spasi/R = ulang   Backspace = hapus   U = berikutnya yg belum   Esc = keluar",
                 bg="#f4f4f4", fg="#333", font=("Segoe UI", 10)).pack(fill="x", padx=12)
        self.l_simpan = tk.Label(r, text="", bg="#f4f4f4", fg="#2e7d32", font=("Segoe UI", 9), anchor="w")
        self.l_simpan.pack(fill="x", padx=12)

        bawah = tk.Frame(r, bg="#f4f4f4"); bawah.pack(fill="both", expand=True, padx=12, pady=(4, 10))
        self.l_ring = tk.Label(bawah, text="Ringkasan", bg="#f4f4f4", font=("Segoe UI", 10, "bold"), anchor="w")
        self.l_ring.pack(fill="x")
        kol = ("kelas", "total", "dinilai", "ya", "tidak", "presisi", "belum")
        self.tv = ttk.Treeview(bawah, columns=kol, show="headings", height=8, takefocus=0)
        for c, w in zip(kol, (220, 70, 70, 70, 70, 80, 70)):
            self.tv.heading(c, text=c); self.tv.column(c, width=w, anchor="w" if c == "kelas" else "e")
        self.tv.pack(fill="both", expand=True)

    def _ikat_tombol(self):
        aksi = {"y": lambda: self.nilai("1"), "1": lambda: self.nilai("1"),
                "n": lambda: self.nilai("0"), "0": lambda: self.nilai("0"),
                "s": self.lanjut, "Right": self.lanjut, "Left": self.kembali,
                "space": self.putar, "r": self.putar, "BackSpace": lambda: self.nilai(""),
                "u": self.ke_belum, "Escape": self.keluar,
                "KP_1": lambda: self.nilai("1"), "KP_0": lambda: self.nilai("0")}

        def h(e):
            f = aksi.get(e.keysym if len(e.keysym) > 1 else e.keysym.lower())
            if f:
                f()
                return "break"
        self.root.bind_all("<Key>", h)
        self.root.protocol("WM_DELETE_WINDOW", self.keluar)

    # ---------------------------------------------------------------- data/saringan
    def _cocok(self, r, pakai_kelas=True):
        if self.v_split.get() != SEMUA and r["split"] != self.v_split.get():
            return False
        if pakai_kelas and self.v_kelas.get() != SEMUA and r["kelas"] != self.v_kelas.get():
            return False
        if self.v_wajib.get() and r["wajib_dengar"] != "1":
            return False
        return True

    def terapkan_saringan(self):
        self.view = [i for i, r in enumerate(self.rows)
                     if self._cocok(r) and not (self.v_belum.get() and status(r["putusan"]))]
        belum = [p for p, i in enumerate(self.view) if not status(self.rows[i]["putusan"])]
        self.pos = belum[0] if belum else 0
        self.root.focus_set()
        self.tampil()

    def ringkasan(self):
        self.tv.delete(*self.tv.get_children())
        agg = {}
        for r in self.rows:
            if not self._cocok(r, pakai_kelas=False):
                continue
            a = agg.setdefault(r["kelas"], [0, 0, 0])
            a[0] += 1
            s = status(r["putusan"])
            if s == "ya": a[1] += 1
            elif s == "tidak": a[2] += 1
        tot = [0, 0, 0]
        for k in sorted(agg):
            n, ya, td = agg[k]
            tot = [tot[0] + n, tot[1] + ya, tot[2] + td]
            d = ya + td
            self.tv.insert("", "end", values=(k, n, d, ya, td, f"{ya / d:.2f}" if d else "-", n - d))
        n, ya, td = tot
        d = ya + td
        self.tv.insert("", "end", values=("TOTAL", n, d, ya, td, f"{ya / d:.2f}" if d else "-", n - d))
        self.l_ring.config(text=f"Ringkasan per kelas (split: {self.v_split.get()}"
                                f"{', wajib_dengar=1' if self.v_wajib.get() else ''})  -  presisi = ya / dinilai")

    # ---------------------------------------------------------------- tampilan klip
    def tampil(self):
        self.ringkasan()
        n = len(self.view)
        belum = sum(1 for i in self.view if not status(self.rows[i]["putusan"]))
        if n == 0:
            self.l_posisi.config(text="0/0")
            self.l_kelas.config(text="(tidak ada klip untuk saringan ini)")
            for w in (self.l_info, self.l_judul, self.l_flag, self.l_putusan):
                w.config(text="")
            self.wave = None; self._gambar_gelombang()
            return
        self.pos = max(0, min(self.pos, n - 1))
        r = self.rows[self.view[self.pos]]
        self.l_posisi.config(text=f"{self.pos + 1}/{n}   |   belum dinilai: {belum}"
                                  + ("   |   SEMUA SUDAH DINILAI" if belum == 0 else ""))
        self.l_kelas.config(text=r["kelas"])
        self.l_info.config(text=f"split={r['split']}   berkas={r['fname']}_{r['jendela']}.wav   "
                                f"durasi asli={r.get('durasi_s', '')} s   rms={r.get('rms_db', '')} dB   "
                                f"kontras={r.get('kontras_db', '')} dB   wajib={r['wajib_dengar']}")
        self.l_judul.config(text=f"judul: {r.get('judul', '')}\ntag: {r.get('tag', '')}")
        fl = r.get("flag", "")
        self.l_flag.config(text=("⚠ " + fl.replace(",", ", ")) if fl else "tanpa tanda masalah",
                           fg="#c62828" if fl else "#2e7d32")
        self._tampil_putusan(r)
        self._muat_audio(r)
        self.putar()

    def _tampil_putusan(self, r):
        s = status(r["putusan"])
        cat = r.get("catatan", "")
        if s == "ya":
            self.l_putusan.config(text="putusan: YA (sesuai label)", fg="#2e7d32")
        elif s == "tidak":
            self.l_putusan.config(text="putusan: TIDAK" + (f"   [{cat}]" if cat else ""), fg="#c62828")
        else:
            self.l_putusan.config(text="putusan: belum dinilai", fg="#888")

    def _path(self, r):
        p = r["file"].replace("\\", os.sep).replace("/", os.sep)
        return p if os.path.isabs(p) else os.path.join(self.dir, p)

    def _muat_audio(self, r):
        self.wave, self.dur = None, 0.0
        try:
            x, sr = sf.read(self._path(r), dtype="float32", always_2d=True)
            self.wave, self.dur = x.mean(axis=1), len(x) / sr
        except Exception as e:
            self.l_flag.config(text=f"audio tidak bisa dibaca: {e}", fg="#c62828")
        self._gambar_gelombang()

    def _gambar_gelombang(self):
        cv = self.cv
        cv.delete("all")
        W, H = max(cv.winfo_width(), 10), max(cv.winfo_height(), 10)
        if self.wave is None or len(self.wave) == 0:
            return
        x = self.wave
        m = min(W, len(x))
        b = np.array_split(x, m)
        lo = np.array([c.min() for c in b]); hi = np.array([c.max() for c in b])
        sk = max(np.abs(x).max(), 1e-6)
        for i in range(m):
            px = i * W / m
            cv.create_line(px, H / 2 - hi[i] / sk * H * 0.45, px, H / 2 - lo[i] / sk * H * 0.45 + 1, fill="#1565c0")
        cv.create_line(0, H / 2, W, H / 2, fill="#ccc")
        cv.create_text(W - 4, 4, anchor="ne", text=f"{self.dur:.2f} s (puncak {20*np.log10(sk):.0f} dBFS)",
                       fill="#666", font=("Segoe UI", 8))
        self.kursor = cv.create_line(0, 0, 0, H, fill="#e53935", width=2)

    # ---------------------------------------------------------------- audio
    def putar(self):
        if not self.view:
            return
        p = self._path(self.rows[self.view[self.pos]])
        winsound.PlaySound(None, winsound.SND_PURGE)
        try:
            winsound.PlaySound(p, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except RuntimeError as e:
            self.l_flag.config(text=f"gagal memutar: {e}", fg="#c62828")
            return
        self.play_t0 = time.perf_counter()
        self._gerak_kursor(self.play_t0)

    def _gerak_kursor(self, t0):
        if t0 != self.play_t0 or self.dur <= 0 or not hasattr(self, "kursor"):
            return
        t = time.perf_counter() - t0
        W, H = self.cv.winfo_width(), self.cv.winfo_height()
        x = min(t / self.dur, 1.0) * W
        self.cv.coords(self.kursor, x, 0, x, H)
        if t < self.dur:
            self.root.after(30, self._gerak_kursor, t0)

    # ---------------------------------------------------------------- aksi
    def nilai(self, v):
        if not self.view:
            return
        r = self.rows[self.view[self.pos]]
        kunci = tuple(r[c] for c in KUNCI)
        ok, hasil = self.penyimpan.simpan(kunci, v)
        r["putusan"] = v                      # tampilan selalu mengikuti putusan terakhir
        if ok:
            self._sinkron(hasil)
            jam = time.strftime("%H:%M:%S")
            self.l_simpan.config(text=f"tersimpan {jam}: {r['fname']}_{r['jendela']} -> "
                                      f"{v if v else '(kosong)'}", fg="#2e7d32")
            self._cek_kunci()
        else:
            self._peringatan(hasil)
        if v:
            self.lanjut()
        else:
            self.tampil()

    def _sinkron(self, df):
        """Menyamakan putusan di memori dengan isi review.csv terbaru (termasuk suntingan luar)."""
        for d in df[KUNCI + ["putusan", "catatan"] if "catatan" in df.columns else KUNCI + ["putusan"]] \
                .to_dict("records"):
            i = self.idx_kunci.get(tuple(d[c] for c in KUNCI))
            if i is not None:
                self.rows[i]["putusan"] = d["putusan"]
                if "catatan" in d:
                    self.rows[i]["catatan"] = d["catatan"]

    def lanjut(self):
        if self.view and self.pos < len(self.view) - 1:
            self.pos += 1
        self.tampil()

    def kembali(self):
        if self.pos > 0:
            self.pos -= 1
        self.tampil()

    def ke_belum(self):
        n = len(self.view)
        for k in range(1, n + 1):
            p = (self.pos + k) % n
            if not status(self.rows[self.view[p]]["putusan"]):
                self.pos = p
                break
        self.tampil()

    def _peringatan(self, teks):
        if teks:
            self.l_peringatan.config(text=teks)
            self.l_peringatan.pack(fill="x", padx=12, after=self.root.winfo_children()[0])
        else:
            self.l_peringatan.pack_forget()

    def _cek_kunci(self):
        b = os.path.basename(self.csv)
        kunci = [f for f in (f".~lock.{b}#", f"~${b}") if os.path.exists(os.path.join(self.dir, f))]
        if self.penyimpan.antre:
            self._peringatan(f"{len(self.penyimpan.antre)} putusan belum tertulis ke {b}; "
                             "akan dicoba lagi pada putusan berikutnya.")
        elif kunci:
            self._peringatan(f"{b} sedang terbuka di LibreOffice/Excel ({kunci[0]}). "
                             "Tutup TANPA menyimpan, supaya putusan dari aplikasi ini tidak tertimpa.")
        else:
            self._peringatan("")

    def keluar(self):
        winsound.PlaySound(None, winsound.SND_PURGE)
        if self.penyimpan.antre:
            ok, _ = self.penyimpan.simpan(*next(iter(self.penyimpan.antre.items())))
            if not ok:
                from tkinter import messagebox
                if not messagebox.askyesno("Belum tersimpan",
                                           f"{len(self.penyimpan.antre)} putusan gagal ditulis ke review.csv.\n"
                                           "Keluar dan buang putusan tersebut?"):
                    return
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="Review klip review/ dan isi putusan di review.csv")
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--csv", default=os.path.join(here, CSV_REVIEW))
    a = ap.parse_args()
    if not os.path.exists(a.csv):
        raise SystemExit(f"{a.csv} tidak ditemukan. Jalankan dulu: python fsd_kurasi.py ekstrak ...")
    root = tk.Tk()
    App(root, a.csv)
    root.mainloop()


if __name__ == "__main__":
    main()
