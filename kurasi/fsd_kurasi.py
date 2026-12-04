"""
fsd_kurasi.py - alat bantu kurasi manual klip FSD50K untuk uji lintas dataset (E4).

Tiga tahap, dijalankan berurutan di folder yang sama:

  1) python fsd_kurasi.py kandidat
       Memilih klip kandidat per kelas (label, lisensi, bukan klip ESC-50, judul/tag),
       menulis candidates.csv.

  2) python fsd_kurasi.py ekstrak --eval LOKASI_AUDIO_EVAL [--dev LOKASI_AUDIO_DEV] --W 1.5
       Memotong tiap klip panjang menjadi jendela W detik yang paling berenergi,
       menyimpannya di folder review/, dan menulis review.csv.
       LOKASI_AUDIO = berkas .zip gabungan atau folder berisi berkas .wav.
       Anda mendengarkan berkas di review/ lalu mengisi kolom 'putusan' di review.csv
       (1 = sesuai label dan layak, 0 = tidak).

  3) python fsd_kurasi.py final
       Menghitung klip yang diterima per kelas, membandingkannya dengan target,
       menyalin klip yang diterima ke dataset_e4/ dan menulis e4_manifest.csv.

Instal: pip install pandas numpy soundfile   (di dalam venv)
"""
import argparse, io, json, os, random, shutil, zipfile, urllib.request
import numpy as np
import pandas as pd

Z = "https://zenodo.org/records/4060432/files/"
ESC_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"

# ---- Pengaturan (ubah di sini, bukan di bawah) -------------------------------------
TARGET = {
    "langkah_kaki": ["Walk_and_footsteps"],
    "pintu": ["Knock"],
    "kaca_pecah": ["Shatter"],
    "aktivitas_malam": ["Toilet_flush", "Pour"],
    "latar": ["Breathing", "Tick", "Tick-tock", "Drip"],
    "pintu_dibuka_dibanting": ["Slam", "Sliding_door"],
    "benda_jatuh": ["Thump_and_thud"],
}
E4A = ["langkah_kaki", "pintu", "kaca_pecah", "aktivitas_malam", "latar"]
E4B = ["pintu_dibuka_dibanting", "benda_jatuh"]
KW_IN = {   # kata kunci wajib di judul/deskripsi/tag (kelas yang tidak tercantum: tanpa filter)
    "langkah_kaki": ["footstep", "walk", "steps"],
    "pintu": ["knock"],
    "kaca_pecah": ["glass", "shatter", "break"],
    "aktivitas_malam": ["toilet", "flush", "pour", "water"],
    "pintu_dibuka_dibanting": ["door", "slam"],
    "benda_jatuh": ["fall", "drop", "thud", "thump"],
}
KW_OUT = ["ambience", "ambient", "atmosphere", "soundscape", "crowd", "music", "speech", "voice"]
# jumlah klip (bukan jendela) yang harus diterima per kelas
BUTUH = {"eval": {**{k: 50 for k in E4A}, **{k: 30 for k in E4B}}, "dev": {k: 100 for k in E4B}}
N_PERIKSA_DEV = 20          # klip dev per kelas yang wajib didengar (sisanya diterima jika presisi >= 0.9)
BATAS_SENYAP_DB = -50       # jendela dengan RMS di bawah ini ditolak otomatis
# ------------------------------------------------------------------------------------

CSV_KAND, CSV_REVIEW = "candidates.csv", "review.csv"


def get(url, out):
    if not os.path.exists(out):
        print("mengunduh", out)
        urllib.request.urlretrieve(url, out)


def baca_csv(p):
    return pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def tulis_csv(df, p):
    df.to_csv(p, index=False, encoding="utf-8-sig")   # utf-8-sig agar Excel Windows membaca benar


# ================================= 1. kandidat ======================================
def kandidat(a):
    get(Z + "FSD50K.ground_truth.zip?download=1", "gt.zip")
    get(Z + "FSD50K.metadata.zip?download=1", "meta.zip")
    get(ESC_URL, "esc50.csv")
    gt = zipfile.ZipFile("gt.zip")

    def read(name):
        f = [n for n in gt.namelist() if n.endswith(name)][0]
        return pd.read_csv(gt.open(f))
    dev, ev = read("dev.csv"), read("eval.csv")
    esc_ids = set(pd.read_csv("esc50.csv").src_file.astype(str))
    info = {}
    mz = zipfile.ZipFile("meta.zip")
    for n in mz.namelist():
        if n.endswith("clips_info_FSD50K.json"):
            info.update(json.load(mz.open(n)))

    has = lambda s, L: any(d in str(s).split(",") for d in L)

    def teks(f):
        i = info.get(str(f), {})
        return (str(i.get("title", "")) + " " + str(i.get("description", "")) + " "
                + " ".join(i.get("tags", []))).lower()

    def lic_ok(f):
        lic = str(info.get(str(f), {}).get("license", "")).lower()
        return lic != "" and "sampling" not in lic

    rng = random.Random(0)
    rows = []
    for split, df, daftar_kelas, n_ambil in [("eval", ev, E4A + E4B, a.per_kelas),
                                              ("dev", dev, E4B, a.per_kelas_dev)]:
        for kelas in daftar_kelas:
            lain = [d for k, v in TARGET.items() if k != kelas for d in v]
            m = df.labels.apply(lambda s: has(s, TARGET[kelas])) & ~df.labels.apply(lambda s: has(s, lain))
            h = df[m]
            h = h[~h.fname.astype(str).isin(esc_ids) & h.fname.apply(lic_ok)]
            h = h[h.fname.apply(lambda f: not any(k in teks(f) for k in KW_OUT))]
            if kelas in KW_IN:
                h = h[h.fname.apply(lambda f: any(k in teks(f) for k in KW_IN[kelas]))]
            ids = [str(f) for f in h.fname]
            rng.shuffle(ids)
            print(f"{split:5s} {kelas:24s} lolos penyaringan: {len(ids):4d} | diambil: {min(n_ambil, len(ids))}")
            for urut, f in enumerate(ids[:n_ambil]):
                i = info.get(f, {})
                rows.append(dict(split=split, kelas=kelas, fname=f, urut=urut,
                                 judul=str(i.get("title", "")), tag=" ".join(i.get("tags", [])),
                                 lisensi=str(i.get("license", "")), uploader=str(i.get("uploader", "")),
                                 url=f"https://freesound.org/s/{f}/"))
    tulis_csv(pd.DataFrame(rows), CSV_KAND)
    print("ditulis:", CSV_KAND, len(rows), "baris")


# ================================== 2. ekstrak ======================================
class Sumber:
    """Membaca .wav dari berkas zip gabungan atau dari folder."""
    def __init__(self, path):
        import soundfile as sf
        self.sf, self.zip, self.map = sf, None, {}
        if os.path.isdir(path):
            for r, _, fs in os.walk(path):
                for f in fs:
                    if f.lower().endswith(".wav"):
                        self.map[os.path.splitext(f)[0]] = os.path.join(r, f)
        else:
            self.zip = zipfile.ZipFile(path)
            for n in self.zip.namelist():
                if n.lower().endswith(".wav"):
                    self.map[os.path.splitext(os.path.basename(n))[0]] = n
        print(f"{path}: {len(self.map)} berkas wav terdeteksi")

    def baca(self, fname):
        p = self.map.get(str(fname))
        if p is None:
            return None
        data = self.zip.read(p) if self.zip else open(p, "rb").read()
        x, sr = self.sf.read(io.BytesIO(data), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        return x, sr


def cari_jendela(x, sr, W, maks, rasio_min):
    """Mengembalikan daftar (awal, potongan) jendela W detik berenergi terbesar, tidak tumpang tindih.
    Jendela ke-2 dst hanya diambil jika energinya >= rasio_min x jendela pertama."""
    n = int(W * sr)
    nz = np.flatnonzero(x)
    if len(nz) == 0:
        return [], x
    y = x[nz[0]:nz[-1] + 1]                       # pangkas nol di awal dan akhir
    if len(y) <= n:
        return [(0, y)], y                        # klip pendek: dipakai apa adanya
    hop = int(0.05 * sr)
    c = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    awal = np.arange(0, len(y) - n + 1, hop)
    e = c[awal + n] - c[awal]
    e1 = e.max()
    hasil = []
    for _ in range(maks):
        if e.max() <= 0:
            break
        i = int(np.argmax(e))
        if hasil and e[i] < rasio_min * e1:
            break
        s = int(awal[i])
        hasil.append((s, y[s:s + n]))
        e[(awal > s - n) & (awal < s + n)] = -1.0   # jendela berikutnya tidak boleh tumpang tindih
    return hasil, y


def ekstrak(a):
    import soundfile as sf
    kand = baca_csv(CSV_KAND)
    sumber = {}
    if a.eval:
        sumber["eval"] = Sumber(a.eval)
    if a.dev:
        sumber["dev"] = Sumber(a.dev)
    lama = {}
    if os.path.exists(CSV_REVIEW):
        for r in baca_csv(CSV_REVIEW).to_dict("records"):
            lama[(r["split"], r["kelas"], r["fname"], r["jendela"])] = (r["putusan"], r["catatan"])
    rows, hilang = [], 0
    for r in kand.to_dict("records"):
        if r["split"] not in sumber:
            continue
        got = sumber[r["split"]].baca(r["fname"])
        if got is None:
            hilang += 1
            continue
        x, sr = got
        dur = len(x) / sr
        maks = a.jendela_per_klip if dur > a.panjang_min_2 else 1
        wins, y = cari_jendela(x, sr, a.W, maks, a.rasio_min)
        if not wins:
            continue
        fr = max(1, int(0.1 * sr))
        rms_frame = np.sqrt(np.mean(y[:len(y) // fr * fr].reshape(-1, fr) ** 2, axis=1)) if len(y) >= fr else np.array([0.0])
        med_db = 20 * np.log10(np.median(rms_frame) + 1e-9)
        for j, (s, w) in enumerate(wins, start=1):
            rms_db = 20 * np.log10(np.sqrt(np.mean(w.astype(np.float64) ** 2)) + 1e-9)
            flag = []
            if rms_db < BATAS_SENYAP_DB: flag.append("senyap")
            if np.mean(np.abs(w) >= 0.99) > 0.01: flag.append("clipping")
            if np.mean(w == 0) > 0.2: flag.append("banyak_nol")
            if len(w) < int(a.W * sr * 0.99): flag.append("pendek")
            if rms_db - med_db < 3: flag.append("kontras_rendah")
            rel = os.path.join("review", r["split"], r["kelas"], f"{r['fname']}_{j}.wav")
            os.makedirs(os.path.dirname(rel), exist_ok=True)
            sf.write(rel, w, sr, subtype="PCM_16")
            kunci = (r["split"], r["kelas"], r["fname"], str(j))
            put, cat = lama.get(kunci, ("", ""))
            if not put and "senyap" in flag:
                put, cat = "0", "otomatis: senyap"
            wajib = "1" if (r["split"] == "eval" or int(r["urut"]) < N_PERIKSA_DEV) else "0"
            rows.append(dict(split=r["split"], kelas=r["kelas"], fname=r["fname"], jendela=str(j),
                             file=rel, url=r["url"], judul=r["judul"], tag=r["tag"],
                             lisensi=r["lisensi"], uploader=r["uploader"],
                             durasi_s=f"{dur:.1f}", rms_db=f"{rms_db:.0f}",
                             kontras_db=f"{rms_db - med_db:.0f}", flag=",".join(flag),
                             wajib_dengar=wajib, putusan=put, catatan=cat))
    tulis_csv(pd.DataFrame(rows), CSV_REVIEW)
    print(f"ditulis: {CSV_REVIEW} ({len(rows)} jendela). Klip tidak ditemukan di audio: {hilang}")
    print("Dengarkan berkas di folder review/, isi kolom 'putusan' (1 = sesuai dan layak, 0 = tidak).")


# =================================== 3. final =======================================
YA, TIDAK = {"1", "y", "ya", "ok"}, {"0", "n", "tidak"}


def final(a):
    df = baca_csv(CSV_REVIEW)
    df["p"] = df.putusan.str.strip().str.lower()
    lap, ok_rows = [], []
    for (split, kelas), g in df.groupby(["split", "kelas"]):
        w = g[g.wajib_dengar == "1"]
        terima, tolak = w[w.p.isin(YA)], w[w.p.isin(TIDAK)]
        belum = len(w) - len(terima) - len(tolak)
        presisi = len(terima) / max(1, len(terima) + len(tolak))
        if split == "dev":
            # dev: hanya contoh yang wajib didengar yang diperiksa; sisanya diterima jika presisi >= 0.9
            tak_diperiksa = g[g.wajib_dengar == "0"]
            lolos = (len(terima) + len(tolak) >= N_PERIKSA_DEV) and presisi >= 0.9
            dipakai = pd.concat([terima, tak_diperiksa[~tak_diperiksa.p.isin(TIDAK)]]) if lolos else terima
        else:
            dipakai = terima
        n_klip = dipakai.fname.nunique()
        butuh = BUTUH[split][kelas]
        status = "LOLOS" if n_klip >= butuh and belum == 0 else ("KURANG" if belum == 0 else "BELUM SELESAI")
        lap.append(dict(split=split, kelas=kelas, diperiksa=len(terima) + len(tolak), belum_didengar=belum,
                        diterima=len(terima), ditolak=len(tolak), presisi=f"{presisi:.2f}",
                        klip_dipakai=n_klip, target=butuh, status=status))
        ok_rows.append(dipakai)
    lap = pd.DataFrame(lap)
    print(lap.to_string(index=False))
    tulis_csv(lap, "laporan_kurasi.csv")
    ok = pd.concat(ok_rows) if ok_rows else pd.DataFrame()
    for _, r in ok.iterrows():
        dst = os.path.join("dataset_e4", r.split, r.kelas, os.path.basename(r.file))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(r.file, dst)
    cols = ["split", "kelas", "fname", "jendela", "lisensi", "uploader", "judul", "url"]
    tulis_csv(ok[cols] if len(ok) else ok, "e4_manifest.csv")
    print(f"\ndisalin {len(ok)} jendela ke dataset_e4/ ; manifes atribusi: e4_manifest.csv ; laporan: laporan_kurasi.csv")
    print("Catatan: satu klip = satu unit. Jika ada >1 jendela dari klip yang sama, hitung bootstrap per fname.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kandidat")
    k.add_argument("--per-kelas", type=int, default=120, help="kandidat eval per kelas")
    k.add_argument("--per-kelas-dev", type=int, default=120, help="kandidat dev per kelas (E4b)")
    e = sub.add_parser("ekstrak")
    e.add_argument("--eval"); e.add_argument("--dev")
    e.add_argument("--W", type=float, default=1.5, help="durasi jendela (detik), samakan dengan hasil L4")
    e.add_argument("--jendela-per-klip", type=int, default=1, help="maksimal jendela per klip panjang")
    e.add_argument("--panjang-min-2", type=float, default=10.0, help="klip lebih panjang dari ini boleh >1 jendela")
    e.add_argument("--rasio-min", type=float, default=0.25, help="energi jendela ke-2 minimal sekian x jendela pertama")
    sub.add_parser("final")
    a = ap.parse_args()
    {"kandidat": kandidat, "ekstrak": ekstrak, "final": final}[a.cmd](a)
