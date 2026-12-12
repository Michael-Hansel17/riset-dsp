# Night-time household sounds for a caregiver alarm

People with dementia often wander at night, and the caregivers who look after them lose sleep. This project asks whether a fine-tuned pretrained audio model can recognise **risk sounds** (footsteps, doors, breaking glass, night-time bathroom activity) and keep quiet for **harmless sounds**, so that an alarm rings when it should and only then.

The full write-up of the study (introduction, methods, results, discussion) is in **[`REPORT.md`](REPORT.md)**.

## Research questions

| | Question |
|---|---|
| RQ1 | How much does fine-tuning the whole model gain over training only an output layer on a frozen encoder? (OpenBEATs B vs A) |
| RQ2 | Is fine-tuned OpenBEATs (B) better than EAT (C), Cnn14 at 16 kHz (D) or 32 kHz (D32), and a simple log-mel baseline (E)? |
| RQ3 | Does noise never seen in training hurt more than the noise used in training? |
| RQ4 | Does accuracy hold on a second dataset (FSD50K)? |
| Final | Which model should a caregiver alarm use: few missed risk sounds, few false alarms? |

## Results at a glance

Every number, table and figure is in **[`results/RESULTS.md`](results/RESULTS.md)**.

| Model | macro-F1 (ESC-50) ↑ | 95% CI | Risk clips with alarm ↑ | False alarms, harmless clips ↓ | False alarms, unseen everyday sounds ↓ |
|---|---|---|---|---|---|
| A · OpenBEATs frozen | 0.773 | [0.736, 0.807] | 92.5% | 19.8% | 83.0% |
| B · OpenBEATs fine-tuned | 0.885 | [0.860, 0.906] | 95.8% | 7.1% | 70.5% |
| C · EAT fine-tuned | **0.926** | [0.904, 0.944] | **97.7%** | **5.1%** | 69.5% |
| D · Cnn14 16 kHz fine-tuned | 0.861 | [0.833, 0.886] | 94.4% | 9.8% | 56.0% |
| **D32 · Cnn14 32 kHz fine-tuned (selected)** | 0.903 | [0.881, 0.923] | 95.5% | 8.9% | 59.7% |
| E · log-mel + logistic regression | 0.549 | [0.508, 0.588] | 82.5% | 36.6% | **55.6%** |

Window length and learning rates were tuned separately in each cross-validation round, on that round's validation fold only. Each neural model was trained with 5 seeds per round.

- **RQ1.** Fine-tuning beats a frozen encoder by +11.1 points. All three intervals confirm this, including the fold-level interval that also counts variation between training runs.
- **RQ2.** The proposed OpenBEATs (B) is not the best model. EAT (C) beats it by 4.1 points on the clip and source bootstraps, but the fold-level interval cannot confirm the gap. B cannot be told apart from Cnn14 at either sample rate (D, D32), and it clearly beats the log-mel baseline (E).
- **RQ3.** Unseen noise hurts a little more than the noise used in training: up to 3.3 points (D32), and only 0.2 points for EAT (C).
- **RQ4.** On FSD50K most models score within the uncertainty of their ESC-50 scores. The exception is OpenBEATs fine-tuned (B), which drops 7.1 points [-11.9, -2.8].
- **Final model.** Under the alarm rule, Cnn14 at 32 kHz (D32) is chosen over the most accurate model (C). Its alarm score is 3.1 points lower, 95% CI [-5.3, -0.8]. D32 only just meets the 95% recall requirement (95.5%), and D at 16 kHz misses it (94.4%). Every model still raises an alarm for more than half of the unseen everyday sounds.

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

## Method

| Stage | What it does |
|---|---|
| s1 get data | Downloads ESC-50 and the pretrained weights, and checks every file against `manifests/checksums.sha256`. |
| s2 FSD50K | Rebuilds the hand-checked FSD50K clips from the stored listening decisions (`manifests/`). |
| s3 prepare | Trims zeros, keeps the loudest W-second window, resamples and equalises loudness. Checks clip counts, source recordings that appear in two folds (leakage), silent samples and the SNR of the noise mixing. |
| s4 sanity | Checks that the weights load, that the model can memorise 16 clips, that shuffled labels give chance-level scores, and that the same seed gives the same result. |
| s5 tune | In each cross-validation round, chooses the window W and every learning rate on that round's **validation fold only**. |
| s6 train | Trains 6 models × 5 rounds × 5 seeds on the official ESC-50 folds, and saves per-clip probabilities for clean, noisy, FSD50K and distractor clips. |
| s7 evaluate | Computes macro-F1 with clip bootstrap, source-recording bootstrap and a corrected fold t-interval, plus alarm and miss rates, AUROC and calibration. |
| s8 select | Answers RQ1–RQ4 with the decision rule: an interval that excludes 0 **and** a gap of at least 2 points. Then picks the final model: among models with ≥ 95% risk recall, the lowest mean false-alarm rate. |
| s9 report | Writes the figures and `results/RESULTS.md`. |

**Classes:**
- **Risk classes:** footsteps, door (knock, creak), glass breaking, night activity (toilet flush, pouring water).
- **Harmless classes:** background (snoring, clock tick, breathing, water drops), and `other`, everyday sounds that must not raise an alarm (coughing, sneezing, dog, cat).
- **Distractors, never trained on:** mouse click, keyboard typing, clapping, can opening.
- **Noise:** rain and wind are used in training; washing machine and vacuum cleaner appear only in testing.

Every setting lives in [`src/config.py`](src/config.py).

## Repository

```
REPORT.md        the study written up in IMRaD form (introduction, methods, results, discussion)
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

## Limitations

- The data are short clips cut to their loudest window, not continuous night-time recordings.
- With 400–560 test clips, differences below about 4–6 points cannot be resolved.
- Noise is mixed in digitally, not recorded in real rooms.
- OpenBEATs was pretrained on data that include Freesound, which is also the source of ESC-50.
- This is a lab study: nothing was deployed in a home.

## Licence

Code: MIT ([LICENSE](LICENSE)). Vendored third-party code keeps its own licence: `src/models/vendor/openbeats/` is Apache-2.0 (ESPnet) and `src/models/vendor/eat/` is MIT.
