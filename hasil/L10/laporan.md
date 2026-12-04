# Hasil L10

| Model | macro-F1 (rata-rata fold) | selang 95% gabungan | alarm palsu | lolos |
|---|---|---|---|---|
| A | 0.778 | [0.737, 0.816] | 43.4% | 2.1% |
| B | 0.887 | [0.858, 0.912] | 17.9% | 2.4% |
| C | 0.926 | [0.901, 0.946] | 7.9% | 1.6% |
| D | 0.893 | [0.863, 0.919] | 10.4% | 4.1% |
| E | 0.503 | [0.458, 0.554] | 53.8% | 15.8% |

| Perbandingan | selisih (poin) | selang | putusan |
|---|---|---|---|
| B-A (E1, 95.0%) | +11.0 | [+7.5, +14.6] | B lebih baik |
| B-C (E2, 98.3%) | -3.8 | [-6.3, -1.4] | B lebih rendah |
| B-D (E2, 98.3%) | -0.5 | [-4.0, +2.9] | tidak dapat dibedakan |
| B-E (E2, 98.3%) | +37.9 | [+31.7, +44.1] | B lebih baik |

**Batas klaim (L9, klaim diturunkan):** Aturan keputusan bagian 8 tidak diubah (selang tidak memuat 0 dan selisih >= 2 poin). Dengan 400 klip, setengah lebar selang satu model sekitar 4 poin dan selang selisih berpasangan A-E sekitar 6 poin (uji kering), jadi selisih sejati di bawah kira-kira 4-6 poin hampir pasti berakhir 'tidak dapat dibedakan'. Hasil itu ditulis sebagai 'tidak terbukti berbeda pada ukuran data ini', bukan 'setara'. H1 dan H2 hanya bisa terdukung bila selisihnya jauh di atas 2 poin.
