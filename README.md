# Recognising night-time household sounds: a pre-registered comparison of five audio models

Can a fine-tuned audio foundation model tell *footsteps, doors, breaking glass and night-time activity* apart from harmless background sounds in a home, and does that hold up under noise, on a second dataset, and against everyday distractor sounds?

This repository contains the full experiment: design document, code, per-clip predictions from all 105 training runs, analysis, figures and a written report. **Every number in the report can be regenerated in a few minutes on a laptop CPU, without retraining.**

![Macro-F1 per model with 95% bootstrap intervals](hasil/gambar/gambar1_hasil_utama.png)

## Key findings

1. **Full fine-tuning matters far more than architecture.** Fine-tuning OpenBEATs end to end beats a frozen encoder with a linear head by **+11.0 macro-F1 points** (95% CI [+7.5, +14.6]). H1 is supported.
2. **The proposed model was not the best.** EAT (C) beats fine-tuned OpenBEATs (B) by 3.8 points, and Cnn14 (D) cannot be distinguished from B. H2 is not supported, and the report says so.
3. **Distractor sounds are the real problem.** On 160 everyday sounds never seen in training (clapping, typing, mouse clicks, can opening), the best model still raises a false alarm on **70%** of clips. An exploratory confidence threshold only brings this down to 55%. The fix has to happen in training (a rejection class), not in post-processing.

| Model | | Macro-F1 (ESC-50) | 95% CI | FSD50K | False alarms on distractors |
|---|---|---|---|---|---|
| A | OpenBEATs, frozen + linear head | 0.778 | [0.737, 0.816] | 0.819 | 90% |
| B | OpenBEATs, full fine-tune (proposed) | 0.887 | [0.858, 0.912] | 0.857 | 75% |
| **C** | **EAT, full fine-tune** | **0.925** | [0.901, 0.946] | **0.902** | 70% |
| D | PANNs Cnn14 16 kHz, full fine-tune | 0.893 | [0.863, 0.919] | 0.891 | **56%** |
| E | log-mel + logistic regression | 0.508 | [0.458, 0.554] | 0.499 | 61% |

Robustness to noise generalises: noise types never used in training (washing machine, vacuum cleaner) hurt the pretrained models no more than the noise they were trained with (rain, wind). H3 is not supported.

## How the experiment was run

The study is built to avoid the usual small-data traps:

- **Pre-registration.** The hypotheses, the decision rule and ten pass/fail **gates** (L1–L10) were written before any experiment ran ([`docs/desain_eksperimen.pdf`](docs/desain_eksperimen.pdf), dated 16 Nov 2026). The full experiment (L10) could only start after the data, code, noise-mixing and statistical-power checks had passed.
- **Honest failure handling.** Gate L9 (bootstrap interval width < 8 points) failed at 8.4 points. The criterion was not relaxed; the claims were narrowed instead.
- **Fair comparison.** Official ESC-50 folds (recordings never leak across folds), identical preprocessing, 5 seeds per model, and hyperparameters chosen on validation folds only.
- **Statistics.** Per-clip bootstrap (10,000 resamples), with folds as the unit of analysis and a Bonferroni-corrected 98.3% interval for the three model comparisons. A difference counts only if the interval excludes 0 **and** the gap is at least 2 points.
- **Confirmatory vs. exploratory.** Post-hoc analyses (thresholding, calibration, AUROC) are kept separate from the pre-registered results.
- **Stress tests beyond accuracy.** Seen and unseen noise at 20/10/5/0 dB SNR, a hand-curated cross-dataset test on FSD50K, distractor sounds, calibration (ECE) and latency.

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu128

# regenerate every table and figure from the saved predictions (no GPU, no data download needed)
.venv\Scripts\python.exe -m eksperimen.analisis          # hasil/L10/laporan.md  (E1-E5)
.venv\Scripts\python.exe -m eksperimen.analisis_lanjut   # hasil/L11/laporan.md  (H3, H4, AUROC, calibration, threshold)
.venv\Scripts\python.exe -m eksperimen.gambar            # hasil/gambar/*.png|pdf
cd laporan && npm install && node buat_laporan.js        # laporan/laporan_riset_dsp.docx
```

To rerun the gates and training from scratch, download the audio and pretrained weights listed in [`docs/data_dan_bobot.md`](docs/data_dan_bobot.md), check them with `python -m alat.cek_data` (expects 1004/1004 SHA-256 matches), then run `python -m eksperimen.gerbang.l1_praproses` through `l10_eksperimen`. The original runs used an RTX 3050 Laptop GPU.

## Repository layout

```
docs/          design document (pre-registration) and data/weight sources with licences
eksperimen/    Python package: config, preprocessing, models A-E, training, statistics
  gerbang/     one script per gate L1-L10
  analisis.py, analisis_lanjut.py, gambar.py
hasil/         gate logs and summaries, 105 per-clip prediction files, L11 analysis, figures
kurasi/        manual FSD50K curation tool and the listening decisions (review.csv)
laporan/       report generator and the report (Indonesian, .docx)
alat/          data integrity check (SHA-256)
```

Code, comments and the report are in Indonesian; this README and the [model card](MODEL_CARD.md) are in English.

## Limitations

The data are short clips cut to the loudest 1-second window, not continuous night-time recordings. With 400 clips, differences under about 4–6 points cannot be resolved. The background class contains only four calm sound types, which causes the distractor false alarms. OpenBEATs was pretrained on Freesound, the same source as ESC-50. The noise was mixed synthetically. The [report](laporan/laporan_riset_dsp.docx) discusses each of these in detail.

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Third-party code under `eksperimen/model/openbeats/` (Apache-2.0, ESPnet) and `eksperimen/model/eat/` (MIT) keeps its original licence. ESC-50 is CC BY-NC 3.0, so results and any fine-tuned weights are for non-commercial use only. To cite, see [CITATION.cff](CITATION.cff).
