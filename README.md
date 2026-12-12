# Night-time household sounds for a caregiver alarm

Can a fine-tuned pretrained audio model recognise night-time risk sounds and stay quiet for harmless ones, so that a caregiver alarm rings when it should and only then?

This README is the short version. The full study is in **[`REPORT.md`](REPORT.md)**, and every generated number, table and figure is in **[`results/RESULTS.md`](results/RESULTS.md)**.

## Introduction

People with dementia often wander at night, and the caregivers who look after them lose sleep. A microphone works in the dark and is less intrusive than a camera, but an audio alarm has two jobs: catch **risk sounds** (footsteps, doors, breaking glass, night-time bathroom activity), and keep quiet for **harmless sounds** (snoring, breathing, a cough, a dog). Too many false alarms and the caregiver stops listening.

| | Question |
|---|---|
| RQ1 | How much does fine-tuning the whole model gain over training only an output layer on a frozen encoder? (OpenBEATs B vs A) |
| RQ2 | Is fine-tuned OpenBEATs (B) better than EAT (C), Cnn14 at 16 kHz (D) or 32 kHz (D32), and a simple log-mel baseline (E)? |
| RQ3 | Does noise never seen in training hurt more than the noise used in training? |
| RQ4 | Does accuracy hold on a second dataset (FSD50K)? |
| Final | Which model should a caregiver alarm use: few missed risk sounds, few false alarms? |

## Methods

**Data.** 560 ESC-50 clips in six classes:
- **Risk:** footsteps, door (knock, creak), glass breaking, night activity (toilet flush, pouring water).
- **Harmless:** background (snoring, clock tick, breathing, water drops) and `other` (coughing, sneezing, dog, cat).

Test-only sets:
- **Noise** at 20, 10, 5 and 0 dB SNR. Rain and wind are also used in training; washing machine and vacuum cleaner are never seen in training.
- **Distractors:** 160 everyday sounds that are never trained on (mouse click, keyboard typing, clapping, can opening).
- **FSD50K:** 155 hand-checked clips as a second dataset.

**Models.** Each neural model is a pretrained encoder with one linear output layer:
- A: OpenBEATs with a frozen encoder
- B: OpenBEATs, fine-tuned (the proposed model)
- C: EAT, fine-tuned
- D: Cnn14 at 16 kHz, fine-tuned
- D32: Cnn14 at 32 kHz, fine-tuned
- E: log-mel statistics with logistic regression, as a lower bound

**Protocol.**
- Five-fold cross-validation on the official ESC-50 folds. In each round, the window length and every learning rate are tuned on that round's validation fold only.
- Each neural model is trained with 5 seeds per round, and E once per round: 130 runs in total.
- Every result is computed from saved per-clip predictions.

**Statistics.** Each comparison is reported with three intervals: a clip bootstrap, a source-recording bootstrap, and a corrected t-interval over the five folds. A model counts as better only if the interval excludes 0 **and** the gap is at least 2 points.

**Final model rule.** Among models that raise an alarm for at least 95% of risk clips, pick the one with the lowest mean false-alarm rate on harmless test clips and on distractors.

The pipeline is one notebook, `pipeline.ipynb`, with stages s1–s9 in `src/stages.py`:

| Stage | What it does |
|---|---|
| s1 get data | Downloads ESC-50 and the pretrained weights, and checks every file against `manifests/checksums.sha256`. |
| s2 FSD50K | Rebuilds the hand-checked FSD50K clips from the stored listening decisions (`manifests/`). |
| s3 prepare | Trims zeros, keeps the loudest W-second window, resamples and equalises loudness. Checks clip counts, leakage between folds, silent samples and the noise SNR. |
| s4 sanity | Checks that the weights load, that the model can memorise 16 clips, that shuffled labels give chance-level scores, and that the same seed gives the same result. |
| s5 tune | Per round, on the validation fold only: the window W and every learning rate. |
| s6 train | Trains every model × round × seed, and saves per-clip probabilities for clean, noisy, FSD50K and distractor clips. |
| s7 evaluate | Computes every metric and interval from the saved predictions. |
| s8 select | Answers RQ1–RQ4 and picks the final model. |
| s9 report | Writes the figures and `results/RESULTS.md`. |

Every setting lives in [`src/config.py`](src/config.py).

## Results

| Model | macro-F1 (ESC-50) ↑ | 95% CI | Risk clips with alarm ↑ | False alarms, harmless clips ↓ | False alarms, unseen everyday sounds ↓ |
|---|---|---|---|---|---|
| A · OpenBEATs frozen | 0.773 | [0.736, 0.807] | 92.5% | 19.8% | 83.0% |
| B · OpenBEATs fine-tuned | 0.885 | [0.860, 0.906] | 95.8% | 7.1% | 70.5% |
| C · EAT fine-tuned | **0.926** | [0.904, 0.944] | **97.7%** | **5.1%** | 69.5% |
| D · Cnn14 16 kHz fine-tuned | 0.861 | [0.833, 0.886] | 94.4% | 9.8% | 56.0% |
| **D32 · Cnn14 32 kHz fine-tuned (selected)** | 0.903 | [0.881, 0.923] | 95.5% | 8.9% | 59.7% |
| E · log-mel + logistic regression | 0.549 | [0.508, 0.588] | 82.5% | 36.6% | **55.6%** |

- **RQ1.** Fine-tuning beats a frozen encoder by +11.1 points, and all three intervals confirm it.
- **RQ2.** The proposed OpenBEATs (B) is not the best model. EAT (C) beats it by 4.1 points on both bootstraps, but the fold interval cannot confirm the gap. B cannot be told apart from Cnn14 (D, D32), and it clearly beats the baseline (E).
- **RQ3.** Unseen noise hurts a little more than the noise used in training: up to 3.3 points (D32), and only 0.2 points for EAT (C).
- **RQ4.** On FSD50K most models score within the uncertainty of their ESC-50 scores. The exception is B, which drops 7.1 points [−11.9, −2.8].
- **Final model: D32, but not firm.** Its alarm score is 3.1 points lower than that of the most accurate model (C), 95% CI [−5.3, −0.8]. When seeds and clips are resampled, it wins only 44% of the time, so D32, C and D cannot be separated.

## Discussion

The most accurate model is not the best alarm. EAT classifies the six known classes best, but it raises an alarm for 70% of everyday sounds it never heard, against 60% for Cnn14 at 32 kHz. A model for an alarm must therefore be chosen on false alarms, not on macro-F1.

The choice of D32 is not firm. It rests on a close constraint: D32 meets the 95% recall rule at 95.5%, and D misses it at 94.4%. When the whole rule is re-applied with seeds and test clips resampled, D32 wins only 44% of the time, against 27% for C and 26% for D. The learning rates of A, B, D and D32 also sat at the top of the tuning grid, so protocol v2 widens the grid and retrains every model. The main open problem is sounds outside the training classes. Every model, including the selected one, still raises an alarm for more than half of the unseen everyday sounds, mostly mistaking them for doors and footsteps.

**Limitations:**
- The data are short clips cut to their loudest window, not continuous night-time recordings.
- With 400–560 test clips, differences below about 4–6 points cannot be resolved.
- Noise is mixed in digitally, not recorded in real rooms.
- OpenBEATs was pretrained on data that include Freesound, which is also the source of ESC-50.
- This is a lab study: nothing was deployed in a home.

## Run it

Open **`pipeline.ipynb`** and run all cells. It is the only entry point, and each stage is explained in it.

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest tests            # unit tests
```

| Setting at the top of the notebook | What happens |
|---|---|
| `RUN_TRAINING = False` (default) | Every result is rebuilt from the saved predictions in `results/predictions/`. Takes about 2 minutes on a CPU and needs no audio or GPU. |
| `RUN_TRAINING = True` | Runs the full pipeline: download, prepare, check, tune, train, evaluate, select. Roughly 6–10 GPU hours (tuning about half, training about half) on an RTX 3050 laptop GPU on mains power or a Kaggle Tesla P100; several times longer on battery. |
| `SMOKE = True` | A tiny end-to-end run (few clips, one epoch), written to `results_smoke/`, to check that everything works. |
| `ENV = "colab"` / `"kaggle"` | Trains on a cloud GPU. Run stages s1–s3 once on the laptop, then copy the repository with `data/prepared/` and `data/weights/` (no raw audio needed). A Kaggle session lasts at most 12 hours; attach the previous version's output and run again to continue. Merge cloud results on the laptop with `stages.merge_results(...)`. |
| `MODELS`, `ROUNDS`, `SEEDS` | Train only part of the runs. Finished runs are skipped, so training can be split over sessions and machines. |

## Repository

```
REPORT.md        the full study in IMRaD form (introduction, methods, results, discussion)
pipeline.ipynb   the whole study, stage by stage (s1-s9)
src/             config, data, preprocessing, noise, augmentation, models, training, metrics, statistics,
                 evaluation, selection, report, stages
tests/           unit tests (pytest)
manifests/       data checksums, FSD50K listening decisions and accepted clips
results/         RESULTS.md, figures, evaluation/selection JSON, per-clip predictions of every training run
```

## Data and weights

These files are not in the repository. Stage s1 downloads them, except the FSD50K audio, which you get by hand from Zenodo.

| What | Source | Licence |
|---|---|---|
| ESC-50 | github.com/karolpiczak/ESC-50 | CC BY-NC 3.0 |
| FSD50K eval audio | zenodo.org/records/4060432 (extract `.zip` + `.z01` with 7-Zip into `data/fsd50k/FSD50K.eval_audio/`) | CC BY 4.0; per-clip licences in `manifests/fsd50k_manifest.csv` |
| OpenBEATs-Base-i3 | huggingface.co/shikhar7ssu/OpenBEATs-Base-i3 | CC BY 4.0 |
| EAT Base | huggingface.co/worstchan/EAT-base_epoch30_pretrain | MIT |
| PANNs Cnn14 (16 kHz, 32 kHz) | zenodo.org/records/3987831 | MIT |

ESC-50 is non-commercial, so the results and any fine-tuned weights are for non-commercial use only.

## Licence

Code: MIT ([LICENSE](LICENSE)). Vendored third-party code keeps its own licence: `src/models/vendor/openbeats/` is Apache-2.0 (ESPnet) and `src/models/vendor/eat/` is MIT.
