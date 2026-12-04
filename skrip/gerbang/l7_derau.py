"""L7 - Cek pencampuran derau pada 20, 10, 5, 0 dB.
Lolos jika SNR terukur beda kurang dari 0,1 dB dari target (diukur dari campuran - sinyal, setelah
float32), DAN 5 hasil campuran terdengar wajar (pemeriksaan telinga oleh peneliti; berkas wav di
hasil/L7/dengar/).

Jalankan: .venv\\Scripts\\python.exe -m skrip.gerbang.l7_derau
Setelah mendengar contoh dan menilainya wajar:
          .venv\\Scripts\\python.exe -m skrip.gerbang.l7_derau --wajar
"""
import numpy as np
import soundfile as sf

from eksperimen import konfig as K
from eksperimen.data import muat
from eksperimen.derau import campur, snr_terukur
from ._umum import Catatan, W_terpilih


def tandai_wajar():
    """Dipanggil peneliti setelah mendengar 5 contoh: --wajar menandai L7 lolos bila cek SNR lolos."""
    import json
    p = K.HASIL / "L7" / "ringkasan.json"
    r = json.loads(p.read_text(encoding="utf-8"))
    r["didengar_wajar"] = True
    r["lolos"] = bool(r["lolos_otomatis"])
    p.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"L7 ditandai: terdengar wajar; lolos = {r['lolos']}")


def main():
    import sys
    if "--wajar" in sys.argv:
        return tandai_wajar()
    c = Catatan("L7")
    W = W_terpilih()
    d, derau = muat("kelas", W), muat("derau", W)
    rng = np.random.RandomState(0)
    galat, baris = [], []
    for kat in K.DERAU:
        bank = derau["X"][derau["category"] == kat]
        for snr in K.SNR_UJI:
            g = []
            for x in d["X"]:
                mix, _ = campur(x, bank[rng.randint(len(bank))], snr, K.SR, rng)
                g.append(snr_terukur(x, mix.astype(np.float64) - x.astype(np.float64), K.SR) - snr)
            g = np.abs(g)
            galat.append(g.max())
            baris.append(dict(derau=kat, snr=snr, galat_maks_db=float(g.max()), galat_rata_db=float(g.mean())))
            c(f"{kat:16s} {snr:2d} dB: galat SNR maks {g.max():.4f} dB, rata-rata {g.mean():.4f} dB")
    # 5 contoh untuk didengar
    out = c.dir / "dengar"; out.mkdir(exist_ok=True)
    contoh = [(0, "rain", 20), (100, "wind", 10), (200, "washing_machine", 5), (300, "vacuum_cleaner", 0), (350, "rain", 0)]
    for i, kat, snr in contoh:
        bank = derau["X"][derau["category"] == kat]
        mix, _ = campur(d["X"][i], bank[0], snr, K.SR, np.random.RandomState(i))
        sk = 0.9 / max(1e-6, np.abs(mix).max())
        nama = f"{i:03d}_{d['category'][i] if 'category' in d else d['y'][i]}_{kat}_{snr}dB.wav"
        sf.write(out / nama, mix * sk, K.SR)
        sf.write(out / nama.replace(".wav", "_bersih.wav"), d["X"][i] * sk, K.SR)
    ok = max(galat) < 0.1
    c(f"galat maks seluruh kondisi: {max(galat):.4f} dB -> {'OK' if ok else 'GAGAL'}; "
      f"contoh untuk didengar: {out}")
    c.ringkasan(dict(lolos=None if ok else False, lolos_otomatis=bool(ok), perlu_didengar=str(out), W=W,
                     galat_maks_db=float(max(galat)), per_kondisi=baris,
                     catatan="Bagian 'terdengar wajar' harus diputuskan peneliti setelah mendengar 5 contoh."))


if __name__ == "__main__":
    main()
