"""Satu perintah untuk membuat ulang semua angka, tabel, dan gambar dari prediksi tersimpan.

    .venv\\Scripts\\python.exe reproduksi.py

Tidak ada pelatihan dan tidak perlu audio atau GPU: semua dihitung dari
hasil/L10/prediksi/*.npz (probabilitas per klip dari 105 pelatihan L10).

Keluaran:
    hasil/L10/laporan.json, laporan.md   E1-E5: macro-F1, selang bootstrap, perbandingan model
    hasil/L11/ringkasan.json, laporan.md H3, H4, AUROC, mAP, ECE, ambang penolakan (eksploratif)
    hasil/L11/kurva.json                 data kurva untuk gambar
    hasil/L11/kepekaan.json              E1/E2 dengan bootstrap per rekaman sumber dan selang-t per fold
    hasil/gambar/en/, hasil/gambar/id/  enam gambar, versi Inggris dan Indonesia (PNG + PDF)
"""
import subprocess
import sys
import time
from pathlib import Path

AKAR = Path(__file__).resolve().parent
LANGKAH = [
    ("analisis utama (E1-E5)", "skrip.analisis"),
    ("analisis lanjutan (H3, H4, AUROC, kalibrasi, ambang)", "skrip.analisis_lanjut"),
    ("analisis kepekaan (bootstrap per rekaman sumber, selang-t per fold)", "skrip.analisis_kepekaan"),
    ("gambar", "skrip.gambar"),
]


def main():
    if not any((AKAR / "hasil" / "L10" / "prediksi").glob("*.npz")):
        sys.exit("hasil/L10/prediksi/*.npz tidak ditemukan; prediksi tersimpan diperlukan.")
    mulai = time.time()
    for i, (nama, modul) in enumerate(LANGKAH, 1):
        print(f"[{i}/{len(LANGKAH)}] {nama}: python -m {modul}", flush=True)
        t = time.time()
        subprocess.run([sys.executable, "-m", modul], cwd=AKAR, check=True)
        print(f"      selesai dalam {time.time() - t:.0f} detik", flush=True)
    print(f"Semua selesai dalam {time.time() - mulai:.0f} detik. Lihat hasil/L10, hasil/L11, hasil/gambar.")


if __name__ == "__main__":
    main()
