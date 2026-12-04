# Hasil L11: analisis lanjutan dari prediksi L10

Tidak ada pelatihan ulang. Selang = bootstrap per klip, 10.000 kali, 95%.

## Deskriptif

### H3: derau terlihat (E3a) vs tak terlihat (E3b)

Rata-rata macro-F1 atas SNR 20/10/5/0 dB. H3 memprediksi E3b < E3a (selisih positif).

| Model | E3a | E3b | E3a − E3b (poin) | selang 95% |
|---|---|---|---|---|
| A | 0.615 | 0.661 | -4.6 | [-6.9, -2.3] |
| B | 0.815 | 0.804 | +1.1 | [-0.5, +2.7] |
| C | 0.857 | 0.865 | -0.8 | [-1.7, +0.2] |
| D | 0.811 | 0.812 | -0.1 | [-1.6, +1.4] |
| E | 0.372 | 0.343 | +2.9 | [+0.9, +4.8] |

### H4: FSD50K vs ESC-50

H4 memprediksi FSD50K < ESC-50 (selisih negatif).

| Model | ESC-50 | FSD50K | FSD50K − ESC-50 (poin) | selang 95% |
|---|---|---|---|---|
| A | 0.778 | 0.819 | +4.1 | [-2.6, +10.6] |
| B | 0.887 | 0.857 | -3.0 | [-7.8, +1.3] |
| C | 0.925 | 0.902 | -2.3 | [-6.2, +1.2] |
| D | 0.893 | 0.891 | -0.1 | [-4.9, +4.2] |
| E | 0.508 | 0.499 | -0.9 | [-8.5, +6.1] |

### Metrik tanpa ambang, kalibrasi, dan metrik pendukung (5 seed)

| Model | AUROC berisiko vs latar | AUROC berisiko vs pengecoh | mAP | ECE | alarm palsu (5 seed) | lolos (5 seed) |
|---|---|---|---|---|---|---|
| A | 0.902 [0.872, 0.929] | 0.612 [0.559, 0.662] | 0.892 | 0.383 | 43.4% | 2.1% |
| B | 0.979 [0.969, 0.988] | 0.786 [0.750, 0.821] | 0.953 | 0.116 | 17.9% | 2.4% |
| C | 0.993 [0.989, 0.997] | 0.820 [0.787, 0.851] | 0.977 | 0.074 | 7.9% | 1.6% |
| D | 0.978 [0.967, 0.987] | 0.892 [0.865, 0.917] | 0.947 | 0.185 | 10.4% | 4.1% |
| E | 0.723 [0.671, 0.774] | 0.678 [0.629, 0.727] | 0.508 | 0.164 | 53.8% | 15.8% |

## Eksploratif: ambang penolakan (dirancang setelah melihat E5)

Kriteria: tau terbesar dengan deteksi >= deteksi(tau=0) - 0.02 pada fold lain. tau dipilih per fold dari fold lain (cross-fitting); klip pengecoh tidak dipakai untuk memilih.

| Model | tau (min–maks) | deteksi berisiko 0 → tau | alarm palsu latar 0 → tau | pengecoh E5 0 → tau | turun E5 (poin) [selang] | macro-F1 0 → tau |
|---|---|---|---|---|---|---|
| A | 0.21–0.26 | 97.9% → 94.4% | 43.4% → 37.4% | 90.3% → 81.0% | 9.3 [7.6, 11.2] | 0.778 → 0.779 |
| B | 0.20–0.59 | 97.6% → 91.1% | 17.9% → 11.9% | 75.3% → 60.9% | 14.4 [13.1, 15.8] | 0.887 → 0.867 |
| C | 0.41–0.56 | 98.4% → 96.3% | 7.9% → 6.2% | 70.4% → 55.4% | 15.0 [13.2, 17.0] | 0.926 → 0.927 |
| D | 0.27–0.37 | 95.9% → 93.8% | 10.4% → 9.4% | 55.7% → 46.4% | 9.3 [7.6, 11.1] | 0.893 → 0.889 |
| E | 0.30–0.37 | 84.2% → 78.8% | 53.8% → 46.2% | 61.0% → 56.8% | 4.2 [3.0, 5.6] | 0.503 → 0.503 |

Hasil eksploratif ini perlu dikonfirmasi pada data baru dan tidak mengubah kesimpulan E1–E5.
