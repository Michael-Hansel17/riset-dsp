"""Cek bahwa data dan bobot di mesin ini identik dengan yang menghasilkan angka di hasil/.

Menghitung SHA-256 setiap berkas yang dipakai eksperimen (bobot pralatih, meta ESC-50, audio ESC-50
yang dipakai, dan klip FSD50K hasil kurasi) lalu membandingkannya dengan alat/checksum_data.sha256.

    .venv\\Scripts\\python.exe -m alat.cek_data          # periksa
    .venv\\Scripts\\python.exe -m alat.cek_data --buat   # tulis ulang daftar (hanya oleh peneliti)
"""
import hashlib
import sys
from pathlib import Path

from eksperimen import konfig as K
from eksperimen.data import meta_esc50, pilih

DAFTAR = Path(__file__).resolve().parent / "checksum_data.sha256"


def berkas_dipakai():
    out = [p for p in sorted((K.BOBOT).rglob("*")) if p.is_file()]
    out.append(K.ESC50_META)
    m = meta_esc50()
    for peran in ("kelas", "derau", "alarm"):
        out += [K.ESC50_AUDIO / f for f in sorted(pilih(m, peran).filename)]
    out += sorted((K.KURASI / "dataset_e4").rglob("*.wav"))
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def relatif(p):
    return p.resolve().relative_to(K.AKAR).as_posix()


def main():
    if "--buat" in sys.argv:
        baris = [f"{sha256(p)}  {relatif(p)}" for p in berkas_dipakai()]
        DAFTAR.write_text("\n".join(baris) + "\n", encoding="utf-8", newline="\n")
        print(f"{len(baris)} berkas ditulis ke {DAFTAR.name}")
        return
    hilang, beda, cocok = [], [], 0
    for baris in DAFTAR.read_text(encoding="utf-8").splitlines():
        h, rel = baris.split("  ", 1)
        p = K.AKAR / rel
        if not p.exists():
            hilang.append(rel)
        elif sha256(p) != h:
            beda.append(rel)
        else:
            cocok += 1
    print(f"cocok: {cocok} | hilang: {len(hilang)} | berbeda: {len(beda)}")
    for rel in (hilang + beda)[:20]:
        print("  ", "HILANG " if rel in hilang else "BERBEDA", rel)
    sys.exit(0 if not (hilang or beda) else 1)


if __name__ == "__main__":
    main()
