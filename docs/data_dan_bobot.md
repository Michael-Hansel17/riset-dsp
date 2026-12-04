# Data dan bobot: sumber, lisensi, dan cara menyiapkan ulang

Repo ini **tidak menyertakan** audio maupun bobot pralatih. Semuanya diunduh dari sumber aslinya, lalu diperiksa dengan sidik jari SHA-256 agar identik dengan yang menghasilkan angka di `hasil/`.

## Tata letak yang diharapkan

```
data/
├── esc50/ESC-50-master/          isi arsip ESC-50 (audio/ dan meta/esc50.csv)
├── fsd50k/FSD50K.eval_audio/     audio eval FSD50K (hanya untuk tahap ekstrak kurasi)
└── bobot/
    ├── openbeats_base_i3/        config.yaml, epoch_latest.pt
    ├── eat_base/                 config.json, model.safetensors
    ├── cnn14_16k/                Cnn14_16k_mAP=0.438.pth
    └── cnn14_32k/                Cnn14_mAP=0.431.pth   (hanya untuk gerbang L5)
```

## Sumber

| Berkas | Sumber | Lisensi | Dipakai untuk |
|---|---|---|---|
| ESC-50 | github.com/karolpiczak/ESC-50 (arsip `master`) | CC BY-NC 3.0 | data latih/uji utama, derau E3, pengecoh E5 |
| FSD50K eval | zenodo.org/records/4060432 (`FSD50K.eval_audio.zip` + `.z01`, `FSD50K.ground_truth.zip`, `FSD50K.metadata.zip`) | CC BY 4.0 (dataset); lisensi per klip tercatat di `kurasi/e4_manifest.csv` | uji lintas dataset E4a |
| OpenBEATs-Base-i3 | Hugging Face `shikhar7ssu/OpenBEATs-Base-i3` | CC BY 4.0 | model A dan B |
| EAT Base | Hugging Face `worstchan/EAT-base_epoch30_pretrain` | MIT | model C |
| PANNs Cnn14 | Zenodo, rilis PANNs (`qiuqiangkong/audioset_tagging_cnn`) | MIT (kode) | model D |

Karena lisensi ESC-50 bersifat non-komersial (NC), hasil riset ini, termasuk bobot hasil fine-tune, hanya boleh dipakai untuk keperluan non-komersial.

## Menyiapkan ulang

1. Unduh dan ekstrak berkas di atas ke tata letak tersebut.
2. Bangun ulang klip FSD50K hasil kurasi. Putusan dengar manual sudah tersimpan di `kurasi/review.csv`, jadi tidak perlu mendengarkan ulang:
   ```
   cd kurasi
   ..\.venv\Scripts\python.exe fsd_kurasi.py kandidat
   ..\.venv\Scripts\python.exe fsd_kurasi.py ekstrak --eval ..\data\fsd50k\FSD50K.eval_audio --W 1.5
   ..\.venv\Scripts\python.exe fsd_kurasi.py final
   ```
   Tahap `ekstrak` membaca `review.csv` yang sudah ada dan mempertahankan kolom `putusan` serta `catatan`, sehingga hasil kurasi manual tidak hilang.
3. Periksa bahwa semuanya identik:
   ```
   .venv\Scripts\python.exe -m alat.cek_data
   ```
   Hasil yang diharapkan: `cocok: 1004 | hilang: 0 | berbeda: 0`.
