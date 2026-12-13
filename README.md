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
- B: OpenBEATs, fine-tuned (the reference model that RQ1 and RQ2 compare against)
- C: EAT, fine-tuned
- D: Cnn14 at 16 kHz, fine-tuned
- D32: Cnn14 at 32 kHz, fine-tuned
- E: log-mel statistics with logistic regression, as a lower bound

**Protocol.**
- Five-fold cross-validation on the official ESC-50 folds. In each round, the window length and every learning rate are tuned on that round's validation fold only. The learning-rate grid is extended upwards wherever a model's best value is the largest one tried, so no choice is left at the edge of the grid (protocol v2).
- Each neural model is trained with 5 seeds per round, and E once per round: 130 runs in total.
- Every result is computed from saved per-clip predictions.

**Statistics.** Each comparison is reported with three intervals: a clip bootstrap, a source-recording bootstrap, and a corrected t-interval over the five folds. A model counts as better only if the interval excludes 0 **and** the gap is at least 2 points.

**Final model rule.** Among models that raise an alarm for at least 95% of risk clips, pick the one with the lowest mean false-alarm rate on harmless test clips and on distractors. To check how firm the choice is, the whole rule is re-applied to 10,000 bootstrap samples, with seeds, test clips and distractors resampled. The choice counts as firm only if one model wins in at least 80% of them. This bar was fixed before the final runs, but after a first run on the same test clips had been seen (see the protocol history in [`REPORT.md`](REPORT.md) §4.4).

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
| A · OpenBEATs frozen | 0.870 | [0.843, 0.894] | 93.9% | 10.1% | 69.7% |
| B · OpenBEATs fine-tuned | 0.885 | [0.860, 0.906] | 95.8% | 7.1% | 70.5% |
| C · EAT fine-tuned | **0.926** | [0.904, 0.944] | **97.7%** | **5.1%** | 69.6% |
| D · Cnn14 16 kHz fine-tuned | 0.887 | [0.863, 0.909] | 94.4% | 8.1% | 60.0% |
| **D32 · Cnn14 32 kHz fine-tuned (selected)** | 0.912 | [0.889, 0.932] | 96.5% | 7.8% | 63.4% |
| E · log-mel + logistic regression | 0.549 | [0.508, 0.588] | 82.5% | 36.6% | **55.6%** |

- **RQ1.** With a properly tuned learning rate, the frozen encoder comes within 1.5 points of full fine-tuning (95% CI [−0.3, +3.3] on clips, [−3.4, +6.3] over folds). The two cannot be told apart.
- **RQ2.** OpenBEATs (B) is not the best model. On both bootstraps it is below EAT (C, −4.1 points) and Cnn14 at 32 kHz (D32, −2.7), but the fold interval confirms neither gap. B cannot be told apart from Cnn14 at 16 kHz (D), and it clearly beats the baseline (E).
- **RQ3.** Unseen noise hurts at most slightly more than seen noise: from +0.2 points (C) to +3.3 (D32). The baseline E was never trained with noise, yet it shows the largest gap (+3.5). So the gap cannot be put down to training exposure alone: the unseen noise types are also harder, and the design cannot separate the two.
- **RQ4.** Every model scores 3–7 points lower on FSD50K. The drop clearly exceeds the uncertainty for both OpenBEATs models (A −5.8, B −7.1) and narrowly for D32 (−4.0). EAT stays first and D32 second; D, B and A are too close to order. Counting only alarm vs no alarm (exploratory), every neural model still catches 94–98% of the FSD50K risk clips.
- **Final model: D32, but not firm.** D32 wins in 54% of the bootstrap samples and on 4 of 5 seeds, against 30% for D and 15% for C. Its alarm score is 1.8 points lower than C's, but the 95% CI [−3.7, +0.2] includes 0.

## Discussion

The most accurate model is not the best alarm. EAT classifies the six known classes best, but it raises an alarm for 70% of everyday sounds it never heard, against 63% for Cnn14 at 32 kHz. The difference comes from where unfamiliar sounds end up. The Cnn14 models call fewer of them *footsteps* (17%, against 29–37% for the transformer models) and put more of them into the reject class `other` (8–9%, against 2–4%). A model for an alarm must therefore be chosen on false alarms for unfamiliar sounds, not on macro-F1.

The choice of D32 is not firm. D has the lowest alarm score, but it meets the 95% recall limit in only 42% of the bootstrap samples. Change the limit to 93% and D would win; change it to 97% and EAT would win. The choice is therefore set by how many missed risk sounds a caregiver accepts.

A first run with a narrower learning-rate grid had reported a gain of 11.1 points for full fine-tuning. That gain came from the frozen model being under-tuned. Two models can be compared fairly only when each is tuned to its optimum.

The main open problem is sounds outside the training classes. Every model, including the selected one, still raises an alarm for more than half of the unseen everyday sounds, mostly mistaking them for doors and footsteps.

**Limitations:**
- **Not tested with a real system or under real conditions.** This is the main limitation:
  - The data are short Freesound clips cut to their loudest window, not continuous night-time recordings from a real home.
  - Noise is mixed in digitally, not recorded in real rooms.
  - No alarm was built or deployed, and no caregiver was involved.

  Performance in real use is unknown and likely lower.
- With 400–560 test clips, differences below about 4–6 points cannot be resolved.
- OpenBEATs was pretrained on data that include Freesound, which is also the source of ESC-50.
- The FSD50K clips were screened by one listener, and some labels do not match the ESC-50 mapping: 5 of the 31 background test clips are coughs or sneezes, which ESC-50 counts as `other`.
- The distractor and `other` sets each have only four categories, and false alarms on unfamiliar sounds were measured on ESC-50 only.
- The final model is chosen and reported on the same test predictions. A split-half check puts the optimism at about 1.2 points of risk recall on average (95% range −2.8 to +6.2). That is close to D32's 1.5-point margin above the recall limit.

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
