# Recognising night-time household sounds: a pre-registered comparison of five audio models

**Problem.** More than half of people with dementia wander at night, and the caregivers who look after them lose sleep. Home monitoring for this mostly uses motion and door sensors. This project asks whether a fine-tuned audio model can tell *footsteps, doors, breaking glass and night-time activity* apart from harmless background sounds, and whether that still works with noise, on a second dataset, and when the model hears everyday sounds it was never trained on.

**Method.** We took three published audio models that were pretrained on large sound collections (OpenBEATs, EAT and PANNs Cnn14) and adapted them to five household sound classes, using 1-second clips from the public ESC-50 dataset. OpenBEATs was tested twice: *frozen* (only a small output layer is trained) and *fully fine-tuned* (all weights are trained). A simple spectrum-statistics model with logistic regression is the lower bound. All five models used the same data splits, the same preprocessing and five random seeds each. The hypotheses and the decision rule were written down before the main experiment, and fine-tuned OpenBEATs was named in advance as the proposed model.

The score is **macro-F1**: the F1 score (balance of precision and recall) averaged over the five classes, so every class counts equally. 1.0 is perfect; always guessing the largest class (background) gives about 0.11.

![Macro-F1 per model with 95% bootstrap intervals](hasil/gambar/en/fig1_main_result.png)

*Coloured marker: score averaged over five seeds; black bar: 95% confidence interval; grey dots: the five data folds (each fold is one-fifth of the test clips).*

## Key findings

1. **Fine-tuning matters more than the choice of model.** Fine-tuning OpenBEATs end to end beats a frozen encoder by **+11.0 macro-F1 points** (95% CI [+7.5, +14.6]).
2. **The proposed model was not the best.** EAT scored 3.8 points higher than fine-tuned OpenBEATs (98.3% CI [+1.4, +6.3]). Cnn14 and fine-tuned OpenBEATs could not be told apart. Both gaps hold when the test clips are resampled, but with only five data folds a stricter test that also counts variation between training runs could not confirm them (paper, Table VI).
3. **Accuracy holds up under new noise and on a second dataset.** Noise types never used in training (washing machine, vacuum cleaner) hurt the fine-tuned models no more than the rain and wind used in training; at 0 dB signal-to-noise ratio EAT still scored 0.79. On 155 hand-checked clips from a different dataset (FSD50K), scores stayed within the uncertainty of the ESC-50 scores.
4. **Everyday sounds are the real problem.** The most accurate model (EAT) labelled **70%** of 160 unrelated sounds (clapping, typing, mouse clicks, can opening) as a risk class, which would mean a false alarm for the caregiver. Ignoring only low-confidence predictions only brought this down to 55%, which is still far too high. The models must be trained with a "none of these" class of everyday sounds; filtering afterwards is not enough.

| Model | Description | Macro-F1 (ESC-50) ↑ | 95% CI | Macro-F1 (FSD50K) ↑ | False alarms on everyday sounds ↓ |
|---|---|---|---|---|---|
| A | OpenBEATs, frozen + linear head | 0.778 | [0.737, 0.816] | 0.819 | 90% |
| B | OpenBEATs, full fine-tune (proposed) | 0.887 | [0.858, 0.912] | 0.857 | 75% |
| **C** | **EAT, full fine-tune** | **0.925** | [0.901, 0.946] | **0.902** | 70% |
| D | PANNs Cnn14 16 kHz, full fine-tune | 0.893 | [0.863, 0.919] | 0.891 | **56%** |
| E | sound-spectrum statistics (log-mel) + logistic regression | 0.508 | [0.458, 0.554] | 0.499 | 61% |

↑ higher is better, ↓ lower is better. Confidence intervals come from resampling the 400 test clips 10,000 times (bootstrap); scores are averaged over five seeds.

This is a lab study on public recordings. Nothing was deployed in a home, and no people with dementia or caregivers took part.

## Paper

The full write-up is one journal-style paper in two languages, with the same content in each:

- English: [`paper/paper_en.pdf`](paper/paper_en.pdf) ([.docx](paper/paper_en.docx))
- Indonesian: [`paper/paper_id.pdf`](paper/paper_id.pdf) ([.docx](paper/paper_id.docx))

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu128

.venv\Scripts\python.exe reproduksi.py      # every number, table and figure, from saved predictions (~80 s, CPU, no audio needed)
.venv\Scripts\python.exe -m pytest tes      # unit tests for metrics, statistics, preprocessing and noise mixing
.venv\Scripts\python.exe verifikasi\cek_angka.py   # checks that every result number in the paper matches hasil/
```

`reproduksi.py` writes `hasil/L10/` (main comparison), `hasil/L11/` (noise, FSD50K, AUROC, calibration, threshold) and `hasil/gambar/en/` and `hasil/gambar/id/` (figures).

Rerunning training from scratch needs the audio and pretrained weights listed in [`docs/data_dan_bobot.md`](docs/data_dan_bobot.md). Download them, check them with `python -m alat.cek_data` (all SHA-256 checksums should match), then run the gates `python -m skrip.gerbang.l1_praproses` through `l10_eksperimen`. The original runs used an RTX 3050 Laptop GPU.

## How the experiment was kept honest

- **Pre-registration.** The hypotheses, the decision rule and ten pass/fail checks ("gates" L1–L10, e.g. data integrity, code sanity, statistical precision) were written before the main experiment, in [`docs/desain_eksperimen.pdf`](docs/desain_eksperimen.pdf), dated 16 Nov 2026.
- **A failed gate was reported, not loosened.** One gate required the bootstrap interval width to stay below 8 points. It failed at 8.4 points. The criterion was kept and the claims were narrowed.
- **No leakage.** The official ESC-50 folds keep clips from the same recording together. All tuning used validation folds only.
- **Strict decision rule.** A model counts as better only if the interval excludes 0 *and* the gap is at least 2 points. Because three models are compared with the proposed one, those comparisons use a wider 98.3% interval (Bonferroni correction).
- **Literature checked against the PDFs.** Every claim about other work was checked against the original paper in [`literatur/`](literatur/). The checks are recorded in [`verifikasi/sitasi.md`](verifikasi/sitasi.md).

## Repository layout

```
reproduksi.py  one command: all numbers, tables and figures from saved predictions
eksperimen/    core code: config, data, preprocessing, noise mixing, models A-E, training, statistics
skrip/         analysis and figure scripts; gerbang/ holds one script per gate L1-L10
tes/           unit tests (pytest)
hasil/         gate logs, per-clip predictions of all 105 training runs, analysis results, figures
paper/         the paper (English and Indonesian, .docx and .pdf)
literatur/     PDFs of the cited papers
verifikasi/    citation check (sitasi.md) and paper-number check (cek_angka.py)
docs/          design document (pre-registration) and data/weight sources with licences
kurasi/        FSD50K listening tool and decisions (review.csv)
alat/          data integrity check (SHA-256)
```

Code and comments are in Indonesian; this README and the [model card](MODEL_CARD.md) are in English.

## Limitations

- The data are short clips cut to the loudest 1-second window, not continuous night-time recordings.
- With 400 clips, differences under about 4–6 points cannot be resolved.
- The background class contains only four calm sound types, which explains the alarms on distractor sounds.
- OpenBEATs was pretrained on data that include Freesound, the source of ESC-50.
- The noise was mixed in digitally rather than recorded in real rooms.

Section 6 of the paper discusses each of these.

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Third-party code under `eksperimen/model/openbeats/` (Apache-2.0, ESPnet) and `eksperimen/model/eat/` (MIT) keeps its original licence. ESC-50 is CC BY-NC 3.0, so results and any fine-tuned weights are for non-commercial use only. To cite, see [CITATION.cff](CITATION.cff).
