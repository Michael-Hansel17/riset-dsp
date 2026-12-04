"""Pengaturan bersama untuk semua gerbang (L1-L10). Ubah di sini, bukan di skrip gerbang.

Semua nilai mengikuti dokumen "Desain Eksperimen: Deteksi Suara Pergerakan Malam Hari"
(bagian 3, 4, 7, 8). Bila dokumen berubah, sesuaikan berkas ini.
"""
from pathlib import Path

AKAR = Path(__file__).resolve().parent.parent          # folder "Riset DSP"
DATA = AKAR / "data"
ESC50_DIR = DATA / "esc50" / "ESC-50-master"
ESC50_AUDIO = ESC50_DIR / "audio"
ESC50_META = ESC50_DIR / "meta" / "esc50.csv"
BOBOT = DATA / "bobot"
HASIL = AKAR / "hasil"
PRAPROSES = HASIL / "praproses"                         # cache .npz hasil L1
KURASI = AKAR / "kurasi"                                # fsd_kurasi.py, review.csv, dataset_e4/

# ---- kelas (bagian 3) -----------------------------------------------------------------
KELAS = ["langkah_kaki", "pintu", "kaca_pecah", "aktivitas_malam", "latar"]
ESC_KE_KELAS = {
    "footsteps": "langkah_kaki",
    "door_wood_knock": "pintu", "door_wood_creaks": "pintu",
    "glass_breaking": "kaca_pecah",
    "toilet_flush": "aktivitas_malam", "pouring_water": "aktivitas_malam",
    "snoring": "latar", "clock_tick": "latar", "breathing": "latar", "water_drops": "latar",
}
KELAS_BERISIKO = [k for k in KELAS if k != "latar"]     # untuk laju alarm palsu / lolos

# ---- derau (E3) dan alarm palsu (E5) ---------------------------------------------------
DERAU_TERLIHAT = ["rain", "wind"]                       # dipakai saat pelatihan dan E3a
DERAU_TAK_TERLIHAT = ["washing_machine", "vacuum_cleaner"]   # hanya saat uji (E3b)
DERAU = DERAU_TERLIHAT + DERAU_TAK_TERLIHAT
ALARM_PALSU = ["mouse_click", "keyboard_typing", "clapping", "can_opening"]   # E5
SNR_UJI = [20, 10, 5, 0]                                # dB
SNR_AUGMENTASI = (5.0, 20.0)                            # dB, derau rain/wind saat latih

# ---- praproses (bagian 3) --------------------------------------------------------------
SR = 16000
W_KANDIDAT = [1.0, 1.5, 2.0, 3.0]                       # detik; dipilih sekali di L4
RMS_TARGET_DB = -20.0                                   # dBFS setelah RMS disamakan

# ---- fold (bagian 3) --------------------------------------------------------------------
FOLDS = [1, 2, 3, 4, 5]


def pembagian_fold(putaran):
    """Putaran r: fold uji = r, validasi = fold berikutnya (melingkar), latih = 3 sisanya."""
    uji = putaran
    val = putaran % 5 + 1
    latih = [f for f in FOLDS if f not in (uji, val)]
    return latih, val, uji


# ---- pelatihan (bagian 4) ---------------------------------------------------------------
SEEDS = [0, 1, 2, 3, 4]
MAKS_EPOCH = 30
SABAR = 5                     # early stopping: berhenti bila F1 validasi tidak naik 5 epoch
UKURAN_BATCH = 16
LAJU_BELAJAR = [1e-5, 3e-5, 1e-4]
KALI_LR_HEAD = 10             # head 10x lebih besar
WEIGHT_DECAY = 0.01
MIXUP_ALPHA = 0.2
GESER_MAKS = 0.2              # proporsi panjang klip untuk geser waktu (melingkar)
SPECAUG = dict(frek_mask=2, frek_lebar=8, waktu_mask=2, waktu_lebar=10)

# ---- statistik (bagian 8) ---------------------------------------------------------------
N_BOOTSTRAP = 10_000
AMBANG_SELISIH = 0.02         # 2 poin macro-F1
