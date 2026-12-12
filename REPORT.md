# Recognising Night-Time Household Risk Sounds for a Caregiver Alarm: Fine-Tuned Pretrained Audio Models Compared Under an Alarm-Oriented Selection Rule

*Michael Hansel · Riset DSP · protocol v1 results (December 2026)*
*Every number below comes from `results/` (protocol v1, 130 runs). The numbers here are written by hand: after new training runs, update them from the regenerated [`results/RESULTS.md`](results/RESULTS.md).*

---

## Abstract

People with dementia often wander at night, and their caregivers lose sleep keeping watch. This study asks whether a pretrained audio model, fine-tuned on a small set of labelled clips, can recognise **risk sounds** (footsteps, doors, glass breaking, night-time bathroom activity) and stay quiet for **harmless sounds**, so that a caregiver alarm rings when it should and only then. Six models were compared on 560 ESC-50 clips in six classes with five-fold cross-validation, 5 seeds per neural model and hyper-parameters tuned per round on a held-out validation fold:
- A: OpenBEATs with a frozen encoder and a linear head
- B: OpenBEATs, fully fine-tuned
- C: EAT, fine-tuned
- D: Cnn14 at 16 kHz, fine-tuned
- D32: Cnn14 at 32 kHz, fine-tuned
- E: a log-mel logistic-regression baseline

The test conditions were clean audio, noise seen in training and noise never seen in training (0–20 dB SNR), a second dataset (155 hand-checked FSD50K clips) and 160 never-seen everyday distractor sounds.

**Accuracy (RQ1, RQ2).** Fine-tuning OpenBEATs beat the frozen encoder by 11.1 macro-F1 points (RQ1). The fine-tuned EAT, not the proposed OpenBEATs, reached the highest macro-F1: 0.926 against 0.885 (RQ2).

**Final model.** The alarm rule required at least 95% of risk clips to raise an alarm, then picked the lowest mean false-alarm rate. Under it, **Cnn14 at 32 kHz (D32)** was selected:
- 95.5% of risk clips raised an alarm.
- 8.9% of harmless test clips raised a false alarm.
- 59.7% of distractors raised a false alarm.
- Its alarm score was 3.1 points lower than EAT's, 95% CI [−5.3, −0.8]. The choice is not firm, though. When the whole rule is re-applied with seeds and test clips resampled, D32 wins only 44% of the time, and D32, EAT and Cnn14 at 16 kHz cannot be separated.

**Main limitation.** Every model raised an alarm for more than half of the everyday sounds it had never seen. Handling sounds from outside the training classes, not separating the known classes, is the main problem left for a real caregiver alarm.

---

## 1. Introduction

### 1.1 Problem

Night-time wandering is common in dementia and is a major source of caregiver strain: a person who gets up, walks through the house, opens the front door or breaks a glass may be at risk, and the caregiver needs to know. Cameras are intrusive in a bedroom or bathroom. Microphones are cheaper, work in the dark and can be run on the device without storing recordings. An audio-based alarm therefore needs to do two things at once:

1. **Catch risk sounds.** A missed footstep or door at 3 a.m. defeats the purpose of the alarm.
2. **Stay quiet for harmless sounds.** Snoring, breathing, a clock, a cough or a dog are not reasons to wake the caregiver. Frequent false alarms make people ignore an alarm or switch it off.

### 1.2 Approach

Large self-supervised and supervised audio models pretrained on AudioSet-scale data (BEATs/OpenBEATs, EAT, PANNs Cnn14) can be fine-tuned with little labelled data. The study tests whether such a model, fine-tuned on a few hundred short clips, is good enough for the task above. It also tests whether the model that scores best on the usual accuracy metric is also the best choice for an alarm.

### 1.3 Research questions

| | Question |
|---|---|
| RQ1 | How much does full fine-tuning gain over a frozen encoder with a trained linear head? (OpenBEATs, B vs A) |
| RQ2 | Is the fine-tuned OpenBEATs (B) better than EAT (C), Cnn14 at 16 kHz (D) or 32 kHz (D32), and a simple log-mel baseline (E)? |
| RQ3 | Does noise never seen in training hurt more than the noise used in training? |
| RQ4 | Does accuracy hold on a second dataset (FSD50K)? |
| Final | Which model should a caregiver alarm use: few missed risk sounds, few false alarms? |

OpenBEATs (B) is the *proposed* model: every comparison is made against it.

### 1.4 Contributions

- **A fully reproducible pipeline.** One notebook (`pipeline.ipynb`) runs nine stages from raw audio to the final model choice, with checksummed data, automatic data and training checks, and saved per-clip predictions. With these predictions, every result rebuilds on a CPU in about two minutes.
- **A careful statistical comparison.** Each comparison is reported with three kinds of interval (clip bootstrap, source-recording bootstrap and a corrected fold t-interval), and an explicit decision rule decides when one model counts as better.
- **An alarm-oriented model selection rule**, separate from macro-F1, together with evidence that the two pick different models.

---

## 2. Methods

### 2.1 Data

**ESC-50** (2,000 five-second clips, 50 classes, 5 official folds, CC BY-NC 3.0). The original folds are kept, so no source recording appears in two folds. The automatic check in s3 confirmed 0 source recordings across folds. Sixteen ESC-50 categories are mapped to six study classes:

| Study class | Role | ESC-50 categories | Clips |
|---|---|---|---|
| footsteps | risk | footsteps | 40 |
| door | risk | door_wood_knock, door_wood_creaks | 80 |
| glass_breaking | risk | glass_breaking | 40 |
| night_activity | risk | toilet_flush, pouring_water | 80 |
| background | harmless | snoring, clock_tick, breathing, water_drops | 160 |
| other | harmless (reject class) | coughing, sneezing, dog, cat | 160 |
| **total** | | | **560** |

Other ESC-50 categories take three further roles. They never appear as training labels.

| Role | Categories | Clips | Use |
|---|---|---|---|
| Seen noise | rain, wind | 80 | training augmentation (training folds only) and noisy test |
| Unseen noise | washing_machine, vacuum_cleaner | 80 | noisy test only |
| Distractors | mouse_click, keyboard_typing, clapping, can_opening | 160 | false-alarm test only; never trained on |

`other` and the distractors are disjoint by design, and a unit test checks this. The model learns that some everyday sounds are harmless, but the distractors measure how it treats harmless sounds it has never heard.

**FSD50K** (evaluation split, CC BY 4.0) is the second dataset. Candidate clips for the five original classes (all except `other`) were screened. Automatic checks flagged silent or low-contrast clips. A person listened to the loudest 1.5 s window of each candidate and accepted or rejected it. All 704 decisions are stored in `manifests/fsd50k_review.csv`, and the 221 accepted clips with their per-clip licences in `manifests/fsd50k_manifest.csv`. For testing, the set is balanced to the smallest class with a fixed random seed, giving **155 clips (31 per class)**.

### 2.2 Preprocessing

All models and datasets go through the same preprocessing (`src/preprocess.py`):

1. Trim leading and trailing zero samples (padding is not sound).
2. Keep the loudest **W-second** window (10 ms hop, using a cumulative energy sum). A clip shorter than W is repeated, never zero-padded.
3. Resample to the model's rate (16 kHz, or 32 kHz for D32) with a polyphase anti-aliasing filter.
4. Scale to −20 dBFS RMS. This comes last because resampling removes energy above Nyquist.

The window length W ∈ {0.5, 0.75, 1.0, 1.5} s is a tuned hyper-parameter (§2.5). Every preprocessed clip is stored once in a *prepared bundle* (`data/prepared/<role>_W<W>_sr<sr>.npz`). A cloud GPU needs only these bundles and the weights, not the raw audio.

### 2.3 Noise

Noise is mixed at a target SNR (`src/noise.py`). Signal power is measured on the **active** part of the clip: the 20 ms frames within 30 dB of the loudest frame. Without this, a short footstep in an otherwise quiet clip would receive far too little noise. The s3 check measures the realised SNR of every mixture, and the largest error was 2.2 × 10⁻⁷ dB.

- **Training:** with probability 0.5, a clip gets seen noise (rain or wind) at 5–20 dB SNR. The noise comes only from the training folds.
- **Testing:** every test clip is mixed with each of the four noise types at 20, 10, 5 and 0 dB. The noise comes from the test fold, so even seen noise types use recordings the model never trained on.

### 2.4 Models

Every neural model is a pretrained backbone with one linear output layer over six classes (`src/models/`). The checkpoints are pretraining checkpoints with no classification head from pretraining, and s4 checks this.

| Code | Model | Backbone input | Embedding | Weights | Params |
|---|---|---|---|---|---|
| A | OpenBEATs-Base-i3, **frozen** + linear head | Kaldi fbank, 128 mel, 25/10 ms | mean over time, 768-d | HF `shikhar7ssu/OpenBEATs-Base-i3` (CC BY 4.0) | 90.3 M |
| B | OpenBEATs-Base-i3, fully fine-tuned | same | same | same | 90.3 M |
| C | EAT Base, fine-tuned | Kaldi fbank 128 mel (htk, hanning), normalised | CLS token | HF `worstchan/EAT-base_epoch30_pretrain` (MIT) | 90.0 M |
| D | PANNs Cnn14 16 kHz, fine-tuned | STFT 512/160 → 64 Slaney mel (50–8000 Hz), log | 2048-d after fc1 | Zenodo 3987831 (MIT) | 80.8 M |
| D32 | PANNs Cnn14 32 kHz, fine-tuned | STFT 1024/320 → 64 mel (50–14000 Hz), log | 2048-d | Zenodo 3987831 (MIT) | 80.8 M |
| E | log-mel statistics + logistic regression | 64-band Kaldi fbank, mean and std → 128 features | — | trained from scratch | 1,030 |

Model E is a deliberately simple lower bound. It uses standardised features and multinomial logistic regression with balanced class weights, and its regularisation C ∈ {0.01, 0.1, 1, 10} is chosen on the validation fold.

### 2.5 Cross-validation and tuning

Five-fold cross-validation follows the official ESC-50 folds (`config.fold_split`). In round *r*:
- **test fold** = *r*
- **validation fold** = *r* mod 5 + 1
- **training folds** = the other three

Every clip is therefore tested exactly once, by a model that never saw it.

In each round, using **only that round's validation fold** (stage s5), the window W and the learning rates are tuned:

1. **Window W.** Model A is trained at a fixed learning rate of 1e-4 for each W in the grid, and the shortest W within 2 points of the best validation macro-F1 is chosen. The chosen W was 1 s in rounds 1, 2 and 4, 0.5 s in round 3 and 1.5 s in round 5.
2. **Learning rate.** For each neural model, the learning rate is chosen from {3e-6, 1e-5, 3e-5, 1e-4} at that W, again by validation macro-F1. In protocol v1 this grid proved too narrow: A, B, D and D32 picked its upper edge (1e-4) in 17 of 20 model-rounds, so their best value may lie above it. Protocol v2 widens the grid to {3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3}. When a model's best learning rate in a round is still the largest one tried, the grid is extended upwards for that model and round only (3e-3, 1e-2, 3e-2, at most three steps) until the best value lies inside it. Stage s5 logs a warning for any choice that is still at the edge.

Test folds are never looked at during tuning. This per-round tuning is what distinguishes **protocol v1** from the earlier v0, which tuned once on round 1 and had no `other` class. Prediction files carry their protocol, and v0 and v1 runs are never mixed.

### 2.6 Training

Training is the same for every neural model (`src/train.py`, `src/augment.py`):

- **Optimiser.** AdamW with weight decay 0.01. The head's learning rate is 10× the encoder's, and in A only the head is trained.
- **Batches.** Batch size 16, at most 30 epochs, and early stopping on validation macro-F1 (patience 5). The best validation weights are restored before testing.
- **Loss.** Class-weighted soft cross-entropy, which is soft because of mixup.
- **Augmentation.** Seen noise (p = 0.5, 5–20 dB), a circular time shift of up to ±20%, mixup (α = 0.2) and SpecAugment (2 frequency masks ≤ 8 bins, 2 time masks ≤ 10 frames).
- **Precision.** The spectrogram front end is computed in float32, because STFT power can overflow float16. The network runs in float16 mixed precision on a GPU. At prediction time, a clip whose float16 output is not finite is recomputed in float32. This fallback was added after seven D32 runs produced NaN, and those runs were retrained. A full rerun of all 25 D32 runs came out bit-identical.
- **Runs.** Each neural model was trained with 5 seeds (0–4) in each of the 5 rounds: 25 runs per model. E is deterministic and was trained once per round. In total there were **130 training runs**, all on a Kaggle Tesla P100.

Each run saves, in one `.npz` file, the class probabilities for:
- the test clips (clean)
- the test clips under the 16 noise conditions
- all 155 FSD50K clips
- all 160 distractor clips

Every metric in §2.8 is computed from these saved files, so a new metric never needs retraining.

### 2.7 Automatic checks

The pipeline stops if any of these checks fails. Results are in `results/checks/`.

| Stage | Check | Result |
|---|---|---|
| s1 | every data and weight file matches `manifests/checksums.sha256` | byte-identical data |
| s2 | ≥ 30 accepted FSD50K clips per class | passed |
| s3 | 560 class clips with the expected per-class counts | passed |
| s3 | source recordings appearing in two folds (leakage) | 0 |
| s3 | share of near-zero samples < 2% | ≤ 0.5% in every bundle |
| s3 | realised SNR error < 0.1 dB | 2.2 × 10⁻⁷ dB |
| s4 | OpenBEATs checkpoint is pure pretraining (no head keys) | yes, 0 head keys |
| s4 | Cnn14 mel filters match the documented Slaney filters | max. relative difference 8.6 × 10⁻⁸ (16 kHz), 0 (32 kHz) |
| s4 | model can memorise 16 clips (the code can learn) | 100% accuracy |
| s4 | shuffled labels give near-chance macro-F1 (nothing leaks) | 0.158 (chance ≈ 0.167) |
| s4 | same seed twice gives the same score (reproducible) | 0.7703 and 0.7703 |

The repository also has 40 pytest unit tests (`tests/test_core.py`). They cover the metrics against scikit-learn, the bootstrap, the decision rule, fold disjointness, preprocessing, SNR mixing, prediction-file round trips, protocol separation, merging of cloud results, NaN refusal, the float16 fallback, the selection rule and its stability bootstrap, and the upward extension of the learning-rate grid with its edge warning.

### 2.8 Metrics

All metrics are pooled over the five test folds, so every one of the 560 clips is scored once, and averaged over seeds (`src/evaluate.py`, `src/metrics.py`).

- **macro-F1.** F1 averaged over the classes, so every class counts equally. This is the main accuracy metric for RQ1–RQ4.
- **Alarm.** A clip raises an alarm when its predicted class (argmax) is a risk class.
  - **Risk recall** is the share of risk clips that raise an alarm, and the **miss rate** is 1 − risk recall.
  - **False-alarm rate (test)** is the share of harmless test clips (`background`, `other`) that raise an alarm.
  - **Distractor alarm rate** is the share of distractor clips that raise an alarm, scored by all five round models.
- **Threshold-free metrics.** AUROC uses risk score = 1 − P(harmless), for risk vs harmless clips and for risk vs distractor clips. mAP is also reported.
- **Calibration.** Expected calibration error (ECE) of the top-class confidence, with 15 bins.
- **Noise (RQ3).** macro-F1 at each SNR, and the mean over 4 SNRs × 2 noise types for seen vs unseen noise.
- **FSD50K (RQ4).** macro-F1 on the 155 clips, and its difference from the ESC-50 score.
- **Exploratory threshold.** An alarm is raised only when the top-class confidence is at least τ. τ is chosen by cross-fitting on the other folds, without using distractors, as the largest τ that loses at most 2 points of risk detection. This analysis was designed after the distractor result was seen and is labelled exploratory.
- **Cost.** Parameter count, model size, and CPU and GPU latency per clip, measured on the laptop RTX 3050.

### 2.9 Statistics and decision rule

Uncertainty is reported in three ways, side by side (`src/stats.py`):

1. **Clip bootstrap.** The test clips are resampled 10,000 times, with seeds averaged inside each sample. Both models use the same resampled clips in a paired difference.
2. **Source bootstrap.** Whole source recordings are resampled, because ESC-50 cuts several clips from one recording.
3. **Fold t-interval.** Paired per-fold differences with the Nadeau–Bengio correction. This is the only interval that also counts variation between training runs, and it has only 4 degrees of freedom.

**Decision rule.** A model counts as **better** only if the interval excludes 0 **and** the difference is at least **2 points**. Otherwise the two models are "not distinguishable". RQ1 uses a 95% level. RQ2 makes four comparisons (B vs C, D, D32, E) and uses a Bonferroni-corrected level of 98.75%.

### 2.10 Final model selection rule

The model for the caregiver alarm is chosen by an alarm criterion, not by macro-F1 (`src/selection.py`):

1. **Eligibility.** Risk recall must be at least **95%**.
2. **Score.** Among eligible models, the lowest **alarm score** wins. The alarm score is the mean of the false-alarm rate on harmless test clips and the false-alarm rate on distractors.
3. **Tie-break.** A tie goes to the model with the lower CPU latency.

**How firm the choice is.** The point estimates hide two sources of chance: which test clips were drawn, and which seeds the models were trained with. Both can move a model across the recall limit. The whole rule (eligibility and score) is therefore re-applied to 10,000 bootstrap samples. Each sample resamples:
- the seeds of every model, independently per model;
- the ESC-50 test clips, by source recording, shared by all models;
- the distractor clips.

The choice is called **firm** only if one model wins in at least 80% of the samples. Otherwise the models that win in at least 5% are reported as candidates that cannot be separated. The same frequencies are reported for recall limits of 93–97% and for each seed alone. These thresholds were fixed before the protocol v2 runs (`config.SELECTION_FIRM_SHARE`, `SELECTION_CANDIDATE_SHARE`). The clip bootstrap of the score difference to the runner-up is still reported, but only as secondary information, because it holds the eligible set and the trained models fixed.

### 2.11 Implementation

The study is one Python codebase of about 2,300 lines plus vendored model code. Its single entry point is `pipeline.ipynb`, and every setting lives in `src/config.py`.

| Stage | Function (`src/stages.py`) | Does | Runs on |
|---|---|---|---|
| s1 | `s1_get_data` | downloads ESC-50 and four checkpoints, verifies SHA-256 | laptop |
| s2 | `s2_fsd50k` | re-cuts the accepted FSD50K windows from the stored listening decisions | laptop (needs FSD50K audio) |
| s3 | `s3_prepare` | builds prepared bundles for every W and sample rate, plus data checks | laptop |
| s4 | `s4_sanity` | weight and training-code checks | GPU |
| s5 | `s5_tune` | per-round W and learning-rate tuning, resumable (`results/tuning.json`) | GPU |
| s6 | `s6_train` | all model × round × seed runs, skipping finished ones; saves per-clip predictions | GPU |
| s7 | `s7_evaluate` | every metric and interval → `evaluation.json`, `curves.json`, `cost.json` | CPU |
| s8 | `s8_select` | RQ answers and the final model → `selection.json` | CPU |
| s9 | `s9_report` | 7 figures and `results/RESULTS.md` | CPU |

Notebook settings:
- `RUN_TRAINING = False` (the default) skips s1–s6 and rebuilds everything from `results/predictions/` in about 2 minutes on a CPU.
- `ENV = "kaggle"` or `"colab"` trains on a cloud GPU using only `data/prepared/` and `data/weights/`. Training can be split across sessions, because finished runs are skipped. `stages.merge_results` merges cloud folders back on the laptop: it never copies NaN predictions and never mixes protocols.
- `SMOKE = True` runs a tiny end-to-end test.

Module map:

| File | Responsibility |
|---|---|
| `config.py` | paths per environment, classes, noise and distractor lists, grids, training and statistics settings |
| `data.py` | ESC-50 metadata, class mapping, building and loading prepared bundles, fold split |
| `preprocess.py` | trim, loudest window, resample, RMS normalisation |
| `noise.py` | active-power SNR mixing |
| `augment.py` | noise, shift and mixup augmentation on waveforms, and SpecAugment on spectrograms |
| `models/` | `Classifier` (backbone + linear head); OpenBEATs, EAT, Cnn14 and log-mel-LR wrappers; `vendor/` holds ESPnet (Apache-2.0) and EAT (MIT) code |
| `train.py` | seeded training loop, early stopping, mixed precision, safe `predict` |
| `predictions.py` | saving and loading per-run prediction files, protocol tagging, NaN detection |
| `metrics.py` | macro-F1 (also batched for the bootstrap), alarm and miss rates, risk score, ECE |
| `stats.py` | clip and source bootstraps, Nadeau–Bengio fold interval, Bonferroni, decision rule |
| `evaluate.py` | all per-model metrics and the pairwise comparisons, latency measurement |
| `selection.py` | alarm table, eligibility, choice, stability bootstrap of the whole rule, bootstrap of the score difference |
| `report.py` | figures and `RESULTS.md` |
| `stages.py` | the nine stages, run logging, automatic checks, cloud-result merging |

---

## 3. Results

All numbers are from `results/RESULTS.md` (protocol v1, 130 runs). Re-running the notebook from the saved predictions reproduces them exactly.

### 3.1 Settings chosen by tuning

| Model | Learning rate per round (1 … 5) |
|---|---|
| A | 1e-4 in every round |
| B | 3e-5, 1e-4, 1e-4, 1e-5, 1e-4 |
| C | 1e-5, 1e-5, 1e-5, 3e-5, 1e-5 |
| D | 1e-4, 1e-4, 1e-4, 3e-5, 1e-4 |
| D32 | 1e-4 in every round |
| E (regularisation C) | 1, 10, 0.1, 0.1, 1 |

The window W, chosen with model A, was 1, 1, 0.5, 1 and 1.5 s in rounds 1–5.

### 3.2 Accuracy on clean ESC-50 (RQ1, RQ2)

| Model | macro-F1 | 95% CI | seed range | ECE ↓ | AUROC risk vs harmless |
|---|---|---|---|---|---|
| C · EAT fine-tuned | **0.926** | [0.904, 0.944] | 0.920–0.936 | 0.071 | **0.995** |
| D32 · Cnn14 32 kHz | 0.903 | [0.881, 0.923] | 0.882–0.928 | 0.124 | 0.982 |
| B · OpenBEATs fine-tuned | 0.885 | [0.860, 0.906] | 0.876–0.897 | **0.063** | 0.986 |
| D · Cnn14 16 kHz | 0.861 | [0.833, 0.886] | 0.842–0.877 | 0.188 | 0.972 |
| A · OpenBEATs frozen | 0.773 | [0.736, 0.807] | 0.763–0.778 | 0.373 | 0.923 |
| E · log-mel + LR | 0.549 | [0.508, 0.588] | 0.549 | 0.104 | 0.786 |

Recall per class (share of each class predicted correctly):

| Model | footsteps | door | glass | night act. | background | other |
|---|---|---|---|---|---|---|
| A | 0.895 | 0.667 | 0.855 | 0.988 | 0.459 | 0.970 |
| B | 0.795 | 0.865 | 0.920 | 0.958 | 0.835 | 0.969 |
| C | 0.855 | 0.915 | 0.970 | 0.983 | 0.891 | 0.980 |
| D | 0.810 | 0.797 | 0.905 | 0.973 | 0.802 | 0.940 |
| D32 | **0.910** | 0.882 | 0.940 | 0.963 | 0.814 | 0.969 |
| E | 0.350 | 0.412 | 0.850 | 0.750 | 0.438 | 0.681 |

Comparisons against the proposed model B. Each cell gives the interval and the verdict under the decision rule.

| Pair | RQ | Difference (points) | Level | Clip bootstrap | Source bootstrap | Fold t-interval |
|---|---|---|---|---|---|---|
| B − A | RQ1 | **+11.1** | 95% | [+8.0, +14.4] better | [+7.7, +14.7] better | [+1.3, +21.1] better |
| B − C | RQ2 | −4.1 | 98.75% | [−6.2, −2.2] worse | [−6.3, −2.2] worse | [−10.4, +2.1] not dist. |
| B − D | RQ2 | +2.4 | 98.75% | [−0.5, +5.3] not dist. | [−0.5, +5.4] not dist. | [−12.2, +16.7] not dist. |
| B − D32 | RQ2 | −1.9 | 98.75% | [−4.6, +0.7] not dist. | [−4.7, +0.6] not dist. | [−5.4, +1.4] not dist. |
| B − E | RQ2 | +33.6 | 98.75% | [+28.0, +39.1] better | [+27.0, +39.8] better | [+15.7, +51.4] better |

**RQ1:** full fine-tuning is better than a frozen encoder, and all three intervals agree.
**RQ2:** B is worse than EAT on both bootstraps, but the fold interval cannot confirm this. B cannot be told apart from either Cnn14, and it is clearly better than the log-mel baseline.

### 3.3 Noise (RQ3)

Mean macro-F1 over 4 SNRs × 2 noise types:

| Model | seen noise | unseen noise | seen − unseen (points) | 95% CI | F1 at 0 dB, seen / unseen |
|---|---|---|---|---|---|
| A | 0.598 | 0.621 | −2.2 | [−4.0, −0.4] | 0.464 / 0.447 |
| B | 0.812 | 0.799 | +1.4 | [+0.3, +2.6] | 0.739 / 0.700 |
| C | **0.870** | **0.868** | +0.2 | [−0.7, +1.0] | **0.811 / 0.800** |
| D | 0.783 | 0.767 | +1.6 | [+0.4, +2.9] | 0.688 / 0.632 |
| D32 | 0.819 | 0.785 | +3.3 | [+1.9, +4.8] | 0.733 / 0.638 |
| E | 0.318 | 0.283 | +3.5 | [+1.9, +5.1] | 0.219 / 0.192 |

**RQ3:** for the fine-tuned models, unseen noise hurts slightly more than seen noise. Under the 2-point decision rule the gap is meaningful only for D32 (+3.3) and E (+3.5). EAT is essentially unaffected (+0.2). Every model loses most at 0 dB. D32, for example, falls from 0.903 clean to 0.733 with seen noise and 0.638 with unseen noise.

### 3.4 Second dataset (RQ4)

| Model | ESC-50 | FSD50K | FSD50K − ESC-50 (points) | 95% CI |
|---|---|---|---|---|
| A | 0.773 | 0.751 | −2.3 | [−8.6, +4.0] |
| B | 0.885 | 0.814 | **−7.1** | [−11.9, −2.8] |
| C | 0.926 | **0.892** | −3.4 | [−7.4, +0.2] |
| D | 0.861 | 0.845 | −1.6 | [−6.3, +2.8] |
| D32 | 0.903 | 0.865 | −3.8 | [−8.1, +0.0] |
| E | 0.549 | 0.517 | −3.2 | [−10.0, +3.1] |

**RQ4:** most models stay within the uncertainty of their ESC-50 score, and the ranking is preserved (C > D32 > D > B > A > E). The fine-tuned OpenBEATs (B) is the exception: it drops 7.1 points, and its interval excludes 0. D32's interval just reaches 0.

### 3.5 Everyday distractor sounds

Share of never-seen everyday sounds that raise an alarm:

| Model | all | mouse click | keyboard | clapping | can opening | AUROC risk vs distractors |
|---|---|---|---|---|---|---|
| A | 83.0% | 66.7% | 97.5% | 94.6% | 73.3% | 0.637 |
| B | 70.5% | 58.1% | 93.4% | 89.3% | 41.2% | 0.779 |
| C | 69.5% | 51.9% | 89.6% | 94.0% | 42.7% | 0.861 |
| D | 56.0% | 45.1% | 64.0% | 64.7% | 50.4% | 0.871 |
| D32 | 59.7% | 48.1% | 81.0% | 63.8% | 45.9% | **0.878** |
| E | **55.6%** | 45.0% | 42.0% | 81.0% | 54.5% | 0.679 |

For D32, the distractors that raised an alarm were mostly predicted as *door* (53%), then *footsteps* (27%), *glass breaking* (11%) and *night activity* (9%). Short percussive everyday sounds are mistaken for knocks and steps.

**Exploratory confidence threshold.** τ was chosen on the other folds without using distractors:

| Model | τ range | risk detection 0 → τ | distractor alarms 0 → τ | drop (points) [95% CI] |
|---|---|---|---|---|
| A | 0.20–0.25 | 92.5% → 88.8% | 83.0% → 70.4% | 12.7 [10.9, 14.5] |
| B | 0.45–0.59 | 95.8% → 93.6% | 70.5% → 59.8% | 10.7 [9.3, 12.2] |
| C | 0.47–0.61 | 97.7% → 95.8% | 69.5% → 47.8% | 21.8 [18.8, 24.9] |
| D | 0.21–0.30 | 94.4% → 91.8% | 56.0% → 46.2% | 9.8 [8.5, 11.3] |
| D32 | 0.28–0.43 | 95.5% → 93.0% | 59.7% → 47.5% | 12.2 [10.4, 14.0] |
| E | 0.28–0.32 | 82.5% → 79.6% | 55.6% → 53.9% | 1.7 [0.9, 2.8] |

### 3.6 Final model selection

| Model | Risk clips with alarm ↑ | False alarms, harmless test ↓ | False alarms, distractors ↓ | Alarm score ↓ | macro-F1 | Eligible (≥ 95%) |
|---|---|---|---|---|---|---|
| D | 94.4% | 9.8% | 56.0% | 32.9% | 0.861 | no |
| **D32** | **95.5%** | 8.9% | 59.7% | **34.3%** | 0.903 | **yes** |
| C | 97.7% | 5.1% | 69.5% | 37.3% | 0.926 | yes |
| B | 95.8% | 7.1% | 70.5% | 38.8% | 0.885 | yes |
| E | 82.5% | 36.6% | 55.6% | 46.1% | 0.549 | no |
| A | 92.5% | 19.8% | 83.0% | 51.4% | 0.773 | no |

**Selected: D32 (Cnn14 at 32 kHz, fine-tuned).** Its alarm score is 3.1 points lower than the runner-up's (C), 95% CI [−5.3, −0.8], but that interval holds the eligible models and the seeds fixed. When the whole rule is re-applied with seeds and clips resampled, D32 wins in only 44% of the samples, C in 27% and D in 26%, so **the choice is not firm**: D32, C and D cannot be separated. Applied to each seed alone, the rule picks D32, B, D32, D and C. D has a lower alarm score still, but it misses the recall requirement (94.4%) and is therefore not eligible. Its seed- and clip-aware recall interval [91.1%, 97.3%] contains 95%, and so does D32's [91.7%, 98.2%]. The model with the highest macro-F1 (C) is not the model selected for the alarm.

### 3.7 Cost

Measured on an RTX 3050 laptop GPU:

| Model | Parameters | Size | CPU ms / clip | GPU ms / clip |
|---|---|---|---|---|
| A / B | 90.3 M | 345 MB | 105 / 104 | 33 |
| C | 90.0 M | 343 MB | 89 | 15 |
| D | 80.8 M | 308 MB | 109 | 9 |
| D32 | 80.8 M | 308 MB | 122 | 9 |
| E | 1,030 | – | – | – |

Every neural model runs well under real time for one-second clips, even on a laptop CPU.

---

## 4. Discussion

### 4.1 Main findings

1. **Fine-tuning matters (RQ1).** Training only a linear head on a frozen OpenBEATs encoder leaves 11 points of macro-F1 unused, and the frozen model is badly calibrated (ECE 0.37). It also confuses `background` with risk classes: background recall is only 0.46, which produces 20% false alarms on harmless clips.
2. **The proposed model did not win (RQ2).** The fine-tuned EAT beat OpenBEATs by 4 points on both bootstraps, and Cnn14 at 32 kHz matched it. The fold interval with only 5 folds is too wide to confirm the EAT gap. This is an honest negative result for the proposed model: the newer self-supervised encoder offers no advantage here over a 2020 supervised CNN.
3. **Robustness ranks the same way as accuracy (RQ3, RQ4).** EAT is the most robust to noise and holds best on FSD50K. OpenBEATs fine-tuned loses the most across datasets (−7.1 points), which suggests it fits ESC-50 more closely. D32 gains the most from its higher sample rate on clean data (+4.2 points over D), but it also loses the most to unseen noise of all the fine-tuned models (+3.3 points seen − unseen). This study does not explain why.
4. **Accuracy and alarm quality are different goals.** C has the best macro-F1, the best risk recall and the fewest false alarms on harmless *test* clips. It still loses the alarm ranking because it raises an alarm for 69.5% of never-seen distractors, against 59.7% for D32. Classifying the six known classes well is not the same as staying quiet for everything else, and an alarm system has to be selected on the second.

### 4.2 Why D32, and how firm the choice is

D32 combines the second-best accuracy with the second-lowest distractor alarm rate among the fine-tuned models, and its AUROC against distractors is the highest of all (0.878). The clip-bootstrap interval for its lead over EAT excludes 0, but once seeds and eligibility are resampled as well, D32 is selected in only 44% of the samples (§3.6). The choice is therefore not firm. Two caveats explain why:

- **The recall constraint is close.** D32 passes the 95% requirement by 0.5 points, and D fails it by 0.6 points. With a 94% threshold, D would be chosen. The rule is set in `config.MIN_RISK_RECALL`, and its value is a clinical choice, not a statistical one.
- **The threshold trade-off.** With the exploratory confidence threshold, D32's distractor alarms fall to 47.5%, but risk detection falls to 93.0%, below the 95% requirement. EAT benefits most from a threshold (−21.8 points of distractor alarms) and keeps 95.8% risk detection. A threshold-based variant of the selection rule could therefore pick EAT. Because this analysis was designed after the distractor result was seen, it is a hypothesis for a confirmatory study, not a result.

### 4.3 The open problem: sounds from outside the training classes

Even the selected model raises an alarm for about six in ten never-seen everyday sounds, mostly as *door* or *footsteps*. Keyboard typing (81%) and clapping (64%) are the worst cases. A closed-set classifier must assign every input to one of its six classes, and short percussive sounds are acoustically close to knocks and steps. The `other` class helps only for the sounds it contains. Directions:
- a much broader reject class
- open-set or out-of-distribution detection on the embedding
- calibrated rejection (EAT is the best-calibrated fine-tuned model)
- temporal context: a real wandering event is a sequence of steps and a door, not one 1-second clip

### 4.4 Methodological notes

- **Three intervals, and they disagree.** Both bootstraps treat the trained models as fixed, so they are narrow. The fold interval counts variation between training runs, but with 4 degrees of freedom it is wide. Reporting all three shows which conclusions hold under each kind of variation. RQ1 and B vs E hold under all three. B vs C holds only under the bootstraps.
- **The 2-point minimum difference** stops tiny but "significant" gaps from counting as wins. With 400–560 test clips, differences below roughly 4–6 points cannot be resolved by the fold interval anyway.
- **Per-round tuning (protocol v1).** In v0, W and the learning rates were tuned once on round 1. That leaks round-1 information into other rounds' test folds and favours models that like the round-1 settings. Under v1 the final choice moved from D to D32, which shows how much such protocol details matter.
- **Reproducibility.** The data are checksummed and the seeds are fixed. Same-seed runs gave identical scores, the full 25-run D32 rerun came out bit-identical, and the whole results folder regenerates exactly from saved predictions. The float16 overflow found in D32 would silently have produced NaN probabilities. It is now caught, recomputed in float32 and covered by a unit test.

### 4.5 Limitations

- The data are short clips cut to their loudest window, not continuous night-time recordings. Real deployment needs event detection over a stream.
- With 560 ESC-50 clips (40–160 per class) and 155 FSD50K clips, statistical power is limited. Differences below about 4–6 points cannot be resolved.
- Noise is mixed in digitally, not recorded in real rooms with real reverberation and real microphones.
- OpenBEATs was pretrained on data that include Freesound, which is also the source of ESC-50 and FSD50K. This possible overlap would favour B, which nevertheless did not win.
- The distractor set has only four categories, and the `other` class has four. Both are small samples of "everything else".
- This is a lab study. Nothing was deployed in a home, and no person with dementia or caregiver was involved.
- ESC-50 is licensed for non-commercial use only, so the results and any fine-tuned weights are non-commercial.

### 4.6 Conclusion

A pretrained audio model, fully fine-tuned on a few hundred labelled clips, can recognise night-time risk sounds well: macro-F1 of up to 0.93, up to 98% of risk clips caught, and a few percent false alarms on known harmless sounds. Fine-tuning clearly beats a frozen encoder. Among the fine-tuned models, EAT is the most accurate and the most robust, but Cnn14 at 32 kHz is the better choice for a caregiver alarm because it raises fewer alarms for unfamiliar sounds. The gap between the two rankings is the main lesson of the study. A model for an alarm must be selected on its false alarms for sounds it has never heard, and on that measure all current models are still far from usable: about 60% of such sounds still raise an alarm. The next study should target that open-set problem directly.

---

## Appendix A. Reproducing the results

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest tests
```

- **Rebuild every result (CPU, about 2 minutes).** Open `pipeline.ipynb`, keep `RUN_TRAINING = False` and run all cells.
- **Full study (GPU, roughly 6–10 hours on a P100 or RTX 3050).** Set `RUN_TRAINING = True`. To train in the cloud, run s1–s3 on the laptop, upload the repository with `data/prepared/` and `data/weights/`, set `ENV = "kaggle"` and run "Save & Run All". Then merge the downloaded `results/` on the laptop with `stages.merge_results(...)`.

## Appendix B. Data and weight sources

| What | Source | Licence |
|---|---|---|
| ESC-50 | github.com/karolpiczak/ESC-50 | CC BY-NC 3.0 |
| FSD50K eval audio | zenodo.org/records/4060432 | CC BY 4.0 (per-clip licences in the manifest) |
| OpenBEATs-Base-i3 | huggingface.co/shikhar7ssu/OpenBEATs-Base-i3 | CC BY 4.0 |
| EAT Base | huggingface.co/worstchan/EAT-base_epoch30_pretrain | MIT |
| PANNs Cnn14 (16 kHz, 32 kHz) | zenodo.org/records/3987831 | MIT |

## Appendix C. Result files

| File | Content |
|---|---|
| `results/predictions/<model>_r<round>_s<seed>.npz` | per-clip probabilities of every run (130 files) |
| `results/tuning.json` | validation scores of every W and learning rate, per round |
| `results/evaluation.json` | every metric and interval |
| `results/selection.json` | alarm table, selected model, selection stability (share per model, per-seed winners, recall-limit sensitivity), score difference to the runner-up |
| `results/cost.json` | parameters, size and latency |
| `results/curves.json` | reliability and threshold curves |
| `results/checks/*.json` | automatic data and training checks |
| `results/RESULTS.md`, `results/figures/` | the generated report and its 7 figures |
