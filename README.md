# Night-time household sounds for a caregiver alarm

Can a fine-tuned pretrained audio model recognise night-time risk sounds and stay quiet for harmless ones, so that a caregiver alarm rings when it should and only then?

Every generated number, table and figure is in **[`results/RESULTS.md`](results/RESULTS.md)**.

## Introduction

People with dementia often wander at night, and the caregivers who look after them lose sleep. A microphone works in the dark and is less intrusive than a camera, but an audio alarm has two jobs: catch **risk sounds** (footsteps, doors, breaking glass, night-time bathroom activity), and keep quiet for **harmless sounds** (snoring, breathing, a cough, a dog). Too many false alarms and the caregiver stops listening.

| | Question |
|---|---|
| RQ1 | How do pretrained audio models perform at recognising night-time risk sounds when compared on the same data and protocol? (fine-tuned OpenBEATs B against A, C, D, D32 and E) |
| RQ2 | Which model is most suitable for a caregiver alarm when chosen by its false alarms on sounds it has never heard, and how firm is that choice? |
| Supporting | Does noise never seen in training hurt more than the noise used in training? Does accuracy hold on a second dataset (FSD50K)? These do not decide the chosen model. |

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
- B: OpenBEATs, fine-tuned (the reference model that RQ1 compares against)
- C: EAT, fine-tuned
- D: Cnn14 at 16 kHz, fine-tuned
- D32: Cnn14 at 32 kHz, fine-tuned
- E: log-mel statistics with logistic regression, as a lower bound

**Protocol.**
- Five-fold cross-validation on the official ESC-50 folds. In each round, the window length and every learning rate are tuned on that round's validation fold only. The learning-rate grid is extended upwards wherever a model's best value is the largest one tried, so no choice is left at the edge of the grid (protocol v2).
- Each neural model is trained with 5 seeds per round, and E once per round: 130 runs in total.
- Every result is computed from saved per-clip predictions.

**Statistics.** RQ1 is one family of five comparisons (B against every other model), Bonferroni-corrected so each interval uses 99%. Each comparison is reported with three intervals: a clip bootstrap, a source-recording bootstrap, and a corrected t-interval over the five folds. A model counts as better only if the interval excludes 0 **and** the gap is at least 2 points.

**Final model rule.** Among models that raise an alarm for at least 95% of risk clips, pick the one with the lowest mean false-alarm rate on harmless test clips and on distractors. To check how firm the choice is, the whole rule is re-applied to 10,000 bootstrap samples, with seeds, test clips and distractors resampled. The choice counts as firm only if one model wins in at least 80% of them. This bar was fixed before the final runs, but after a first run on the same test clips had been seen (see [Protocol history](#protocol-history)).

The pipeline is one notebook, `pipeline.ipynb`, with stages s1–s9 in `src/stages.py`:

| Stage | What it does |
|---|---|
| s1 get data | Downloads ESC-50 and the pretrained weights, and checks every file against `manifests/checksums.sha256`. |
| s2 FSD50K | Rebuilds the hand-checked FSD50K clips from the stored listening decisions (`manifests/`). |
| s3 prepare | Trims zeros, keeps the loudest W-second window, resamples and equalises loudness. Checks clip counts, leakage between folds, silent samples and the noise SNR. |
| s4 sanity | Checks that the weights load, that the model can memorise 16 clips, that shuffled labels give chance-level scores, and that the same seed gives the same result. |
| s5 tune | Per round, on the validation fold only: the window W and every learning rate. |
| s6 train | Trains every model × round × seed, and saves per-clip probabilities for clean, noisy, FSD50K and distractor clips. |
| s7 evaluate | Computes every metric and interval from the saved predictions, including the RQ1 comparisons. |
| s8 select | Picks the final model (RQ2) and checks how firm the choice is. |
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

- **RQ1.** OpenBEATs (B) is not the best model. At 99%, on both bootstraps it is below EAT (C, −4.1 points) and Cnn14 at 32 kHz (D32, −2.7), but the fold interval confirms neither gap. B cannot be told apart from the frozen encoder (A, +1.5 points; [−0.9, +3.9] on clips, [−6.6, +9.4] over folds) or from Cnn14 at 16 kHz (D), and it clearly beats the baseline (E, +33.6).
- **RQ2. Final model: D32, but not firm.** D32 wins in 54% of the bootstrap samples and on 4 of 5 seeds, against 30% for D and 15% for C. Its alarm score is 1.8 points lower than C's, but the 95% CI [−3.7, +0.2] includes 0.
- **Noise (supporting).** Unseen noise hurts at most slightly more than seen noise: from +0.2 points (C) to +3.3 (D32). The baseline E was never trained with noise, yet it shows the largest gap (+3.5). So the gap cannot be put down to training exposure alone: the unseen noise types are also harder, and the design cannot separate the two.
- **FSD50K (supporting).** Every model scores 3–7 points lower on FSD50K. The drop clearly exceeds the uncertainty for both OpenBEATs models (A −5.8, B −7.1) and narrowly for D32 (−4.0). EAT stays first and D32 second; D, B and A are too close to order. Counting only alarm vs no alarm (exploratory), every neural model still catches 94–98% of the FSD50K risk clips.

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

### Protocol history

The protocol changed during the study, and some changes were made after results had been seen. In order:
1. *Already in the code that produced the v1 runs:* the alarm rule itself (≥ 95% risk recall, then the lowest alarm score), the three intervals and the 2-point minimum difference.
2. *After the v1 test results had been seen* (commit `82e49bd`): the stability bootstrap, the 80% bar for "firm", the 5% bar for candidates, the recall-limit sensitivity (93–97%), and the grid widened to 1e-3. On the v1 predictions, D32 had been reported as the selected model, and the new bootstrap gave it only 44%. The change made the rule stricter, not more favourable to any model, but it was made on the same test clips that v2 then used again.
3. *After a first v2 tuning session, before any v2 test predictions existed* (commit `4c75f41`): the automatic upward extension of the learning-rate grid. It was prompted by validation scores only, because A still chose the largest value tried.
4. *After the v2 results had been seen:* the split-half optimism check, the alarm view on FSD50K, the D32 vs D comparison, the confidence threshold τ and a check of merging the background and other classes. These are exploratory.
5. *After the v2 results had been seen, before the effect was computed:* RQ1 became one family of five comparisons at 99%, replacing B vs A at 95% and the other four at 98.75%. No verdict changed.

No test fold was used to choose any setting. But the test clips are not fresh for the final model choice, since the same clips were seen under v1. Only an independent set, such as real night-time recordings, can confirm the choice.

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
| `RUN_TRAINING = True` | Runs the full pipeline: download, prepare, check, tune, train, evaluate, select. Roughly 6–10 GPU hours (tuning about half, training about half) on an RTX 3050 laptop GPU on mains power or a Kaggle Tesla T4; several times longer on battery. |
| `SMOKE = True` | A tiny end-to-end run (few clips, one epoch), written to `results_smoke/`, to check that everything works. |
| `ENV = "colab"` / `"kaggle"` | Trains on a cloud GPU. Run stages s1–s3 once on the laptop, then copy the repository with `data/prepared/` and `data/weights/` (no raw audio needed). A Kaggle session lasts at most 12 hours; attach the previous version's output and run again to continue. Merge cloud results on the laptop with `stages.merge_results(...)`. |
| `MODELS`, `ROUNDS`, `SEEDS` | Train only part of the runs. Finished runs are skipped, so training can be split over sessions and machines. |

## Repository

```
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
