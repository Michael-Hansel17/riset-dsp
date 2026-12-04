r"""Pemeriksa angka paper: setiap angka di Abstrak dan Bagian 4-7 paper harus berasal dari berkas hasil.

    .venv\Scripts\python.exe verifikasi\cek_angka.py paper\paper_en.docx paper\paper_id.docx

Ini alat pemeriksa, bukan pembuat paper. Cara kerjanya:
1. Semua angka di hasil/L10/laporan.json, hasil/L11/ringkasan.json, hasil/L11/kepekaan.json, hasil/biaya.json, hasil/L1..L9/ringkasan.json,
   jumlah putusan di kurasi/review.csv, dan konstanta di eksperimen/konfig.py diubah ke bentuk tulisan yang
   mungkin muncul di paper (3 desimal, persen 1 desimal, poin 1 desimal, bilangan bulat, dst.).
2. Teks paper dibaca dari .docx. Bagian Literature Review, Methodology (rumus), dan References dilewati,
   karena angka di sana berasal dari paper lain (dicek di verifikasi/sitasi.md) atau dari rumus.
3. Angka paper yang tidak ditemukan di langkah 1 dan tidak ada di DAFTAR_LAIN dicetak. Hasil yang diharapkan: 0.
"""
import json
import re
import sys
import zipfile
from pathlib import Path

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR))
from eksperimen import konfig as K  # noqa: E402

# Angka yang sah tetapi bukan keluaran skrip hasil. Setiap entri disertai alasannya.
DAFTAR_LAIN = {
    "2026": "tanggal dokumen desain (docs/desain_eksperimen.pdf)",
    "16": "tanggal dokumen desain 16 November; ukuran batch dan kHz ada di konfig",
    "1": "nomor bagian, gerbang L1, seed tunggal, (i)",
    "2": "aturan keputusan 2 poin (konfig.AMBANG_SELISIH) dan nomor bagian",
    "3": "nomor bagian; tiga perbandingan H2",
    "4": "nomor bagian; empat SNR; empat jenis derau",
    "5": "nomor bagian; lima fold/seed/kelas",
    "6": "nomor bagian; rentang 4-6 poin dari batas_klaim L9; E4b: 6 klip eval benda_jatuh lolos kurasi (dokumen desain)",
    "7": "nomor bagian",
    "8": "lebar selang ~8 poin dari L9 (8.4) dan kriteria L9 (8 poin)",
    "10": "10 kali laju belajar head (konfig.KALI_LR_HEAD); pemanasan 10 kali (skrip/biaya.py)",
    "50": "50 kali pengukuran latensi (skrip/biaya.py)",
    "30": "kriteria L8: minimal 30 klip per kelas (dokumen desain)",
    "0.1": "kriteria L7: galat SNR di bawah 0,1 dB (dokumen desain)",
    "0.98": "kriteria L3 (dokumen desain)",
    "0.15": "kriteria L6 (dokumen desain)",
    "0.35": "kriteria L6 (dokumen desain)",
    "100": "L6: akurasi latih 100% pada 16 klip (L6 akurasi_16_klip = 1.0)",
    "44.1": "laju sampel asli ESC-50",
    "40": "ESC-50: 40 klip per kategori",
    "2000": "ESC-50: 2.000 klip (Piczak 2015, hlm. 2)",
    "10231": "FSD50K: 10.231 klip di split evaluasi (Fonseca dkk. 2020, hlm. 10)",
    "200": "FSD50K: 200 kelas AudioSet Ontology (Fonseca dkk. 2020, hlm. 1-2)",
    "105": "jumlah berkas di hasil/L10/prediksi (4 model x 25 + 5)",
    "25": "5 fold x 5 seed",
    "80": "waktu jalan reproduksi.py (sekitar 80 detik, diukur)",
    "15": "jumlah bin ECE (skrip/analisis_lanjut.py N_BIN_ECE)",
    "128": "jumlah fitur model E dan jumlah pita mel",
    "64": "jumlah pita log-mel model E dan Cnn14",
    "768": "dimensi embedding OpenBEATs (hasil/L2/ringkasan.json dimensi)",
    "2.11.0": "versi PyTorch (requirements.lock)",
    "3.14.7": "versi Python (requirements.lock)",
    "12.8": "versi CUDA (requirements.lock)",
    "3050": "nama GPU",
    "11": "Windows 11",
    "256": "SHA-256",
    "0.0": "L6: selisih 0,0 poin antar jalan dengan seed sama",
    "75": "tabel jumlah pelatihan di dokumen desain (bagian 7) untuk B-D",
}


def angka_json(x, out):
    if isinstance(x, dict):
        for v in x.values():
            angka_json(v, out)
    elif isinstance(x, list):
        for v in x:
            angka_json(v, out)
    elif isinstance(x, bool):
        return
    elif isinstance(x, (int, float)):
        out.append(float(x))


def bentuk(v):
    """Semua cara sebuah nilai hasil mungkin ditulis di paper."""
    s = set()
    for d in (1, 2, 3, 4):
        s.add(f"{abs(v):.{d}f}")
    s.add(f"{abs(v) * 100:.1f}")                      # proporsi -> persen / selisih -> poin
    s.add(f"{abs(v) * 100:.0f}")
    s.add(f"{abs(v):.0f}")
    if float(v).is_integer():
        s.add(str(int(abs(v))))
    if v and abs(v) < 1e-3:                              # notasi ilmiah: mantisa 1 desimal
        s.add(f"{abs(v):.1e}".split("e")[0])
    return s


def kumpulkan_sah():
    nilai = []
    for p in ["L10/laporan.json", "L11/ringkasan.json", "L11/kepekaan.json", "biaya.json"] + [f"L{i}/ringkasan.json" for i in (1, 2, 3, 4, 5, 6, 7, 9)] + ["L3_lr/ringkasan.json"]:
        angka_json(json.loads((AKAR / "hasil" / p).read_text(encoding="utf-8")), nilai)
    import csv
    with open(AKAR / "kurasi" / "review.csv", encoding="utf-8-sig") as f:
        baris = list(csv.DictReader(f))
    otomatis = sum(r["catatan"].startswith("otomatis") for r in baris)
    lima = set(K.KELAS)
    diterima = [r for r in baris if r["putusan"] == "1"]
    nilai += [len(baris), len(diterima), otomatis, len(baris) - otomatis,
              sum(r["kelas"] in lima for r in diterima), sum(r["kelas"] not in lima for r in diterima)]
    for k in dir(K):
        v = getattr(K, k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            nilai.append(v)
        elif isinstance(v, (list, tuple)):
            nilai += [x for x in v if isinstance(x, (int, float))]
        elif isinstance(v, dict):
            nilai += [x for x in v.values() if isinstance(x, (int, float))]
    # nilai turunan yang ditulis di paper: biaya deteksi akibat ambang (deteksi_0 - deteksi_tau)
    l11 = json.loads((AKAR / "hasil" / "L11" / "ringkasan.json").read_text(encoding="utf-8"))
    for r in l11["eksploratif"].values():
        nilai.append(r["rata_rata"]["deteksi_0"] - r["rata_rata"]["deteksi_tau"])
    sah = set()
    for v in nilai:
        sah |= bentuk(v)
    return sah


def teks_paper(docx):
    xml = zipfile.ZipFile(docx).read("word/document.xml").decode("utf-8")
    paragraf = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        t = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, flags=re.S))
        paragraf.append(t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"'))
    return paragraf


JUDUL_LEWATI = re.compile(r"^(2\. |3\. |References|Daftar Pustaka|Code and Data|Ketersediaan Kode)")
JUDUL_PERIKSA = re.compile(r"^(4\. |5\. |6\. |7\. )")


def bagian_diperiksa(paragraf):
    out, aktif = [], True          # abstrak di awal diperiksa
    for t in paragraf:
        if JUDUL_LEWATI.match(t):
            aktif = False
        elif JUDUL_PERIKSA.match(t):
            aktif = True
        if aktif and t.strip():
            t = re.sub(r"^\d+(\.\d+)*\.\s", "", t)                       # nomor judul subbagian
            t = re.sub(r"\[\d+\]", "", t)                                    # nomor rujukan pustaka
            out.append(re.sub(r"(Section|Sections|Subbagian|Bagian) \d+(\.\d+)?", "", t))   # rujukan bagian
    return out


POLA = re.compile(r"(?<![\w.,])[−+-]?\d[\d.,]*")


def normal(tok, bahasa):
    tok = tok.lstrip("−+-").rstrip(".,")
    if bahasa == "id":
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", tok):
            return tok.replace(".", "")
        return tok.replace(",", ".")
    if re.fullmatch(r"\d{1,3}(,\d{3})+", tok):
        return tok.replace(",", "")
    return tok


def main(berkas):
    sah = kumpulkan_sah()
    lain = {k for k in DAFTAR_LAIN}
    total_gagal = 0
    for f in berkas:
        bahasa = "id" if "_id" in Path(f).stem else "en"
        par = bagian_diperiksa(teks_paper(f))
        gagal, n = [], 0
        for t in par:
            for m in POLA.finditer(t):
                x = normal(m.group(0), bahasa)
                if not x or not x[0].isdigit():
                    continue
                n += 1
                if x in sah or x in lain:
                    continue
                gagal.append((x, t[max(0, m.start() - 50):m.end() + 30]))
        print(f"{f}: {n} angka diperiksa, {len(gagal)} tidak ditemukan di berkas hasil")
        for x, konteks in gagal:
            print(f"   {x:>10}  ...{konteks}...")
        total_gagal += len(gagal)
    sys.exit(1 if total_gagal else 0)


if __name__ == "__main__":
    main(sys.argv[1:] or [str(AKAR / "paper" / "paper_en.docx"), str(AKAR / "paper" / "paper_id.docx")])
