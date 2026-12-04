# Riset DSP: deteksi suara pergerakan malam hari

Kode dan data untuk dokumen "Desain Eksperimen: Deteksi Suara Pergerakan Malam Hari".
Semua perintah dijalankan dari folder ini (`Riset DSP`) dengan venv.

## Struktur folder

```
Riset DSP/
├── .venv/                     lingkungan Python 3.14
├── requirements.txt
├── data/                      data mentah dan bobot (tidak diubah oleh kode)
│   ├── esc50/ESC-50-master/   audio + meta ESC-50
│   ├── fsd50k/                FSD50K.eval_audio/ (+ .z01)
│   └── bobot/                 openbeats_base_i3/, eat_base/, cnn14_16k/, cnn14_32k/
├── kurasi/                    gerbang L8: kurasi manual FSD50K
│   ├── fsd_kurasi.py          kandidat -> ekstrak -> final
│   ├── review_app.py          aplikasi dengar + putusan (keyboard)
│   ├── review.csv, review/    hasil ekstrak dan putusan
│   └── dataset_e4/, e4_manifest.csv, laporan_kurasi.csv   hasil final
├── eksperimen/                paket Python gerbang L1-L10
│   ├── konfig.py              semua pengaturan (kelas, fold, W, SNR, pelatihan)
│   ├── praproses.py, data.py  potong nol, jendela W terkeras, 16 kHz, RMS sama; cache .npz
│   ├── derau.py               campur derau pada SNR jendela aktif
│   ├── augmentasi.py          derau rain/wind, geser waktu, mixup, SpecAugment
│   ├── latih.py               protokol satu putaran (AdamW, early stopping, CE berbobot)
│   ├── statistik.py           macro-F1, bootstrap per klip, aturan keputusan
│   ├── analisis.py, biaya.py  analisis E1-E5 dan biaya model
│   ├── model/                 A/B OpenBEATs, C EAT, D Cnn14, E log-mel + regresi logistik
│   └── gerbang/               l1_... sampai l10_... (satu skrip per gerbang)
└── hasil/                     keluaran: hasil/<gerbang>/log.txt + ringkasan.json
```

## Perintah

```bash
.venv\Scripts\python.exe -m eksperimen.gerbang.l1_praproses
.venv\Scripts\python.exe -m eksperimen.gerbang.l2_openbeats
.venv\Scripts\python.exe -m eksperimen.gerbang.l3_a_dan_e
.venv\Scripts\python.exe -m eksperimen.gerbang.l4_pilih_w
.venv\Scripts\python.exe -m eksperimen.gerbang.l5_cnn14_sr
.venv\Scripts\python.exe -m eksperimen.gerbang.l6_cek_kode
.venv\Scripts\python.exe -m eksperimen.gerbang.l7_derau
.venv\Scripts\python.exe -m eksperimen.gerbang.l9_bootstrap
.venv\Scripts\python.exe -m eksperimen.gerbang.l10_eksperimen
.venv\Scripts\python.exe -m eksperimen.analisis
```

Setelah L4, gerbang lain otomatis memakai W terpilih (dibaca dari `hasil/L4/ringkasan.json`).

Kurasi (dijalankan dari folder `kurasi`):

```bash
cd kurasi
..\.venv\Scripts\python.exe review_app.py
..\.venv\Scripts\python.exe fsd_kurasi.py final
```

## Sumber kode pihak ketiga

- `eksperimen/model/openbeats/` disalin dari ESPnet `espnet2/beats/` (Apache-2.0).
- `eksperimen/model/eat/` disalin dari Hugging Face `worstchan/EAT-base_epoch30_pretrain` (MIT).
- `eksperimen/model/cnn14.py` mengikuti arsitektur PANNs `qiuqiangkong/audioset_tagging_cnn` (MIT).
