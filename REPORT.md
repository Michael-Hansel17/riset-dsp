# Recognising Night-Time Household Risk Sounds for a Caregiver Alarm: Fine-Tuned Pretrained Audio Models Compared Under an Alarm-Oriented Selection Rule

*Michael Hansel · Riset DSP · protocol v2 results (December 2026)*
*Every number below comes from `results/` (protocol v2, 130 runs). The numbers here are written by hand: after new training runs, update them from the regenerated [`results/RESULTS.md`](results/RESULTS.md).*

---

## Abstract

People with dementia often wander at night, and their caregivers lose sleep keeping watch. This study asks whether a pretrained audio model, trained further on a small set of labelled clips, can recognise **risk sounds** (footsteps, doors, glass breaking, night-time bathroom activity) and stay quiet for **harmless sounds**, so that a caregiver alarm rings when it should and only then. Six models were compared on 560 ESC-50 clips in six classes, using five-fold cross-validation, 5 seeds per neural model, and hyper-parameters tuned per round on a held-out validation fold:
- A: OpenBEATs with a frozen encoder and a linear head
- B: OpenBEATs, fully fine-tuned
- C: EAT, fine-tuned
- D: Cnn14 at 16 kHz, fine-tuned
- D32: Cnn14 at 32 kHz, fine-tuned
- E: a log-mel logistic-regression baseline

The test conditions were:
- clean audio;
- noise seen in training and noise never seen in training, at 0–20 dB SNR;
- a second dataset of 155 hand-checked FSD50K clips;
- 160 everyday distractor sounds never seen in training.

**Accuracy (RQ1, RQ2).** Each learning rate was tuned on a grid wide enough for every model. With that tuning, training only a linear head on the frozen OpenBEATs encoder came within 1.5 macro-F1 points of full fine-tuning, a difference the data cannot resolve (RQ1). The fine-tuned EAT reached the highest macro-F1: 0.926, against 0.885 for fine-tuned OpenBEATs. Fine-tuned OpenBEATs also scored below Cnn14 at 32 kHz on both bootstraps (RQ2).

**Final model.** The alarm rule required at least 95% of risk clips to raise an alarm, then picked the lowest mean false-alarm rate. Under it, **Cnn14 at 32 kHz (D32)** was selected:
- 96.5% of risk clips raised an alarm.
- 7.8% of harmless test clips raised a false alarm.
- 63.4% of distractors raised a false alarm.

The choice is not firm. The whole rule was re-applied with seeds and clips resampled. D32 won in 54% of the samples and on 4 of the 5 seeds, against 30% for Cnn14 at 16 kHz and 15% for EAT. That is below 80%, the bar for a firm choice that was set before the final (v2) runs, though after the v1 results had been seen (§4.4).

**Main limitation.** Every model raised an alarm for 55–71% of the everyday sounds it had never heard. Handling sounds from outside the training classes, rather than separating the known classes, is the main problem left for a real caregiver alarm.

**Methodological lesson.** An earlier run with a narrower learning-rate grid had reported a gain of 11.1 points for full fine-tuning. That gain came from the frozen model being under-tuned.

---

## 1. Introduction

### 1.1 Problem

Night-time wandering is common in dementia and is a major source of caregiver strain [1]: a person who gets up, walks through the house, opens the front door or breaks a glass may be at risk, and the caregiver needs to know. Cameras are intrusive in a bedroom or bathroom. Microphones are cheaper, work in the dark and can be run on the device without storing recordings. An audio-based alarm therefore needs to do two things at once:

1. **Catch risk sounds.** A missed footstep or door at 3 a.m. defeats the purpose of the alarm.
2. **Stay quiet for harmless sounds.** Snoring, breathing, a clock, a cough or a dog are not reasons to wake the caregiver. Frequent false alarms make people ignore an alarm or switch it off.

### 1.2 Approach

Large self-supervised and supervised audio models pretrained on AudioSet-scale data (BEATs/OpenBEATs [17], [19], EAT [18], PANNs Cnn14 [15]) can be fine-tuned with little labelled data. The study tests whether such a model, fine-tuned on a few hundred short clips, is good enough for the task above. It also tests whether the model that scores best on the usual accuracy metric is also the best choice for an alarm.

### 1.3 Related work

**Night-time wandering and home monitoring.** Ault et al. [1] ran a 12-week pilot with five caregiver and person-with-dementia pairs. Motion sensors, door contacts, a bed pressure mat, smart lights and a speaker were installed, and the caregiver was texted only when an exit door opened. Mean caregiver depression and anxiety scores fell. The system had no acoustic sensing. Park et al. [2] measured daily activities with an IoT platform that includes entrance access detection. Stavropoulos et al. [3] reviewed IoT and wearable studies for elderly care from 2010 to 2019. Most of the reviews covered wearables, and security, privacy and ethics remained open concerns.

**Household sound recognition.** Despotovic et al. [4] reviewed audio for assisted living. Traditional models such as SVM and random forests still dominate, and without benchmark datasets a fair comparison between studies is impossible.
- *Hand-crafted features.* Maunder et al. [5] classified eight daily-life sounds under four realistic noise conditions, and gained most from sound activity detection. Wu et al. [6] grouped sounds into persistent background noise, long non-impulsive sounds and impulsive sounds. Alsina-Pagès et al. [7] detected 14 indoor events from 154 Freesound samples with 82% accuracy. Chin et al. [8] chose target sounds together with older residents (sudden bangs, footsteps, taps, kettles, toilet flushes), and the residents named cost and privacy as their main concerns.
- *Deep models.* Lee et al. [9] built an edge system on log-mel input with a ResNet. They merged events that sound alike, and added data from the target room because domain shift lowers performance. Liang and Thomaz [10] trained on frozen VGGish embeddings for 15 activities and reached 64.2% top-1 accuracy in the homes of 14 participants. The NULL class of non-target sounds remained difficult. Potamitis [11] paired low-cost audio nodes with an AudioSet-trained transformer, in a case study of two people.

**Falls and impact sounds.** Jiao et al. [12] fused audio and video for fall detection, and noted that abrupt stomping or stumbling can be mistaken for a fall. Lian et al. [13] detected falls from the Doppler shift of an inaudible tone. Their scores fell to about 60% when an obstacle blocked the line of sight. Casilari et al. [14] found that a fall detector tuned on one accelerometer dataset is hard to transfer to other datasets.

**Pretrained audio encoders.** PANNs [15] trained Cnn14 on AudioSet at 16 and 32 kHz. On ESC-50, fine-tuning it reached 0.947 accuracy, against 0.833 when trained from scratch. The Audio Spectrogram Transformer [16] reached 95.6% on ESC-50 without convolutions. BEATs [17] reported 98.1% on ESC-50, and EAT [18] 96.0% with much faster pretraining. OpenBEATs [19] extends BEATs with 20k hours of multi-domain pretraining data that include Freesound, and its Base model reached 93.9–95.0% on ESC-50. Öztürk et al. [20] classified 11 bathroom events, where a BEATs model reached a macro-F1 of 0.92. ESC-50 [21] and FSD50K [22] are the two public datasets used in this study.

**Gap.** Three gaps follow from this work:
- Night-time monitoring for dementia relies on non-acoustic sensors [1]–[3].
- Home-audio studies use small data, a single home or a case study, and rarely separate footsteps, doors and impacts [5]–[11].
- Pretrained encoders are compared on general accuracy benchmarks [15]–[19]. Studies that examine robustness report losses under noise, a blocked line of sight or new datasets [5], [9], [13], [14], and confusions with non-target sounds [10], [12]. None of the studies reviewed here chooses a model by its false alarms on sounds it has never heard.

This study compares the encoders under one protocol on the relevant classes, measures noise and dataset shift, and chooses the model for the alarm by its false alarms on never-heard sounds.

### 1.4 Research questions

| | Question |
|---|---|
| RQ1 | How much does full fine-tuning gain over a frozen encoder with a trained linear head? (OpenBEATs, B vs A) |
| RQ2 | Is the fine-tuned OpenBEATs (B) better than EAT (C), Cnn14 at 16 kHz (D) or 32 kHz (D32), and a simple log-mel baseline (E)? |
| RQ3 | Does noise never seen in training hurt more than the noise used in training? |
| RQ4 | Does accuracy hold on a second dataset (FSD50K)? |
| Final | Which model should a caregiver alarm use: few missed risk sounds, few false alarms? |

OpenBEATs (B) was chosen in advance as the **reference model**, so RQ1 and RQ2 compare the other models against it. The study does not propose a new model. Its contribution is in how the models are evaluated and selected for an alarm.

### 1.5 Contributions

- **An alarm-oriented evaluation of pretrained audio models.** Besides accuracy on the known classes, it measures false alarms on harmless sounds the models never heard (distractors), the effect of seen and unseen noise, and transfer to a second dataset. It shows that the most accurate model is not the best alarm, and where the difference comes from (§3.5).
- **A model selection rule with a stability check fixed before the final runs.** The whole rule is re-applied over resampled seeds and clips, so the report states how firm the choice is, not only which model wins.
- **Evidence that the tuning range can reverse a conclusion.** A learning-rate grid that was too narrow inflated the gain of full fine-tuning from +1.5 to +11.1 points (§4.4).
- **A fully reproducible pipeline with careful statistics.** One notebook (`pipeline.ipynb`) runs nine stages from raw audio to the final model, with checksummed data, automatic checks and saved per-clip predictions, so every result rebuilds on a CPU in about two minutes. Each comparison is reported with three kinds of interval and an explicit decision rule.

---

## 2. Methods

### 2.1 Data

**ESC-50** [21] (2,000 five-second clips, 50 classes, 5 official folds, CC BY-NC 3.0). The original folds are kept, so no source recording appears in two folds. The automatic check in s3 confirmed 0 source recordings across folds. Sixteen ESC-50 categories are mapped to six study classes:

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

**FSD50K** [22] (evaluation split, CC BY 4.0) is the second dataset. Candidate clips for the five original classes (all except `other`) were screened. Automatic checks flagged silent or low-contrast clips. A person listened to the loudest 1.5 s window of each candidate and accepted or rejected it. All 704 decisions are stored in `manifests/fsd50k_review.csv`, and the 221 accepted clips with their per-clip licences in `manifests/fsd50k_manifest.csv`. For testing, the set is balanced to the smallest class with a fixed random seed, giving **155 clips (31 per class)**.

### 2.2 Preprocessing

All models and datasets go through the same preprocessing (`src/preprocess.py`):

1. Trim leading and trailing zero samples (padding is not sound).
2. Keep the loudest **W-second** window (10 ms hop, using a cumulative energy sum). A clip shorter than W is repeated, never zero-padded.
3. Resample to the model's rate (16 kHz, or 32 kHz for D32) with a polyphase anti-aliasing filter.
4. Scale to −20 dBFS RMS. This comes last because resampling removes energy above Nyquist. The scaling fixes the RMS, not the peak, so impulsive clips can peak above full scale (up to about +16 dBFS). The pipeline works in float32, so nothing clips. A fixed-point implementation would need a limiter.

The window length W ∈ {0.5, 0.75, 1.0, 1.5} s is a tuned hyper-parameter (§2.5). Every preprocessed clip is stored once in a *prepared bundle* (`data/prepared/<role>_W<W>_sr<sr>.npz`). A cloud GPU needs only these bundles and the weights, not the raw audio.

### 2.3 Noise

Noise is mixed at a target SNR (`src/noise.py`). Signal power is measured on the **active** part of the clip: the 20 ms frames within 30 dB of the loudest frame. Without this, a short footstep in an otherwise quiet clip would receive far too little noise. The s3 check measures the realised SNR of every mixture, and the largest error was 2.2 × 10⁻⁷ dB. The check uses the same active-power definition as the mixing, so it confirms the implementation, not the definition. Measured over the whole clip instead, the SNR at a 0 dB target has a median of −0.2 dB, and 10% of clips fall below −3.8 dB (minimum −10 dB).

- **Training:** with probability 0.5, a clip gets seen noise (rain or wind) at 5–20 dB SNR. The noise comes only from the training folds.
- **Testing:** every test clip is mixed with each of the four noise types at 20, 10, 5 and 0 dB. The noise comes from the test fold, so even seen noise types use recordings the model never trained on.

### 2.4 Models

Every neural model is a pretrained backbone with one linear output layer over six classes (`src/models/`): OpenBEATs [19], EAT [18] and PANNs Cnn14 [15]. The checkpoints are pretraining checkpoints with no classification head from pretraining, and s4 checks this.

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

Test folds are never looked at during tuning. Per-round tuning was introduced in **protocol v1**; the earlier v0 tuned once on round 1 and had no `other` class. **Protocol v2**, reported here, keeps per-round tuning and widens the learning-rate grid as described above. Prediction files carry their protocol, and runs from different protocols are never mixed.

### 2.6 Training

Training is the same for every neural model (`src/train.py`, `src/augment.py`):

- **Optimiser.** AdamW with weight decay 0.01. The head's learning rate is 10× the encoder's, and in A only the head is trained.
- **Batches.** Batch size 16, at most 30 epochs, and early stopping on validation macro-F1 (patience 5). The best validation weights are restored before testing.
- **Loss.** Class-weighted soft cross-entropy, which is soft because of mixup.
- **Augmentation.** Seen noise (p = 0.5, 5–20 dB), a circular time shift of up to ±20%, mixup (α = 0.2) and SpecAugment (2 frequency masks ≤ 8 bins, 2 time masks ≤ 10 frames).
- **Precision.** The spectrogram front end is computed in float32, because STFT power can overflow float16. The network runs in float16 mixed precision on a GPU. At prediction time, a clip whose float16 output is not finite is recomputed in float32. This fallback was added after seven D32 runs produced NaN, and those runs were retrained. A full rerun of all 25 D32 runs came out bit-identical.
- **Runs.** Each neural model was trained with 5 seeds (0–4) in each of the 5 rounds: 25 runs per model. E is deterministic and was trained once per round. In total there were **130 training runs**, all on a Kaggle Tesla T4.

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

An optional reproducibility check (`stages.reproduce_check`, `REPRODUCE_CHECK` in the notebook) retrains one saved run from scratch with s6 and the stored tuning, then compares every probability with the saved prediction file. It was run once on a Kaggle Tesla T4 for EAT (model C), round 1, seed 0. The output was bit-identical in all 19 probability arrays: clean test clips, 16 noise conditions, FSD50K and distractors. The maximum difference was 0.0, training stopped at the same epoch (20) and the validation macro-F1 was the same. The result is in `results/checks/s6_reproduce.json`.

The repository also has 44 pytest unit tests (`tests/test_core.py`). They cover the metrics against scikit-learn, the bootstrap, the decision rule, fold disjointness, preprocessing, SNR mixing, prediction-file round trips, protocol separation, merging of cloud results, NaN refusal, the float16 fallback, the selection rule with its stability bootstrap and split-half optimism check, and the upward extension of the learning-rate grid with its edge warning, protocol ordering, and the absence of shared Freesound recordings between ESC-50 and FSD50K.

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

The choice is called **firm** only if one model wins in at least 80% of the samples. Otherwise the models that win in at least 5% are reported as candidates that cannot be separated. The same frequencies are reported for recall limits of 93–97% and for each seed alone. These thresholds were fixed before the protocol v2 runs (`config.SELECTION_FIRM_SHARE`, `SELECTION_CANDIDATE_SHARE`), but after the protocol v1 results on the same test clips had been seen (§4.4). The clip bootstrap of the score difference to the runner-up is still reported, but only as secondary information, because it holds the eligible set and the trained models fixed. A split-half check measures how much choosing and reporting on the same clips flatters the chosen model: the model is chosen on a random half of the clips and measured on the other half, 2,000 times.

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

All numbers come from `results/RESULTS.md` (protocol v2, 130 runs). Re-running the notebook from the saved predictions reproduces them exactly. The evaluation rerun on the laptop agrees with the Kaggle output to within 10⁻⁹.

### 3.1 Settings chosen by tuning

| Model | Learning rate per round (1 … 5) |
|---|---|
| A | 1e-3, 1e-2, 3e-3, 3e-3, 1e-2 |
| B | 3e-5, 1e-4, 1e-4, 1e-5, 1e-4 |
| C | 1e-5, 1e-5, 1e-5, 3e-5, 1e-5 |
| D | 1e-3, 1e-4, 3e-4, 3e-4, 1e-4 |
| D32 | 3e-4, 3e-4, 1e-4, 1e-4, 1e-4 |
| E (regularisation C) | 1, 10, 0.1, 0.1, 1 |

The window W, chosen with model A, was 1, 1, 0.5, 1 and 1.5 s in rounds 1–5.

No choice is at the edge of the grid. The upward extension was needed only for A (every round, up to 1e-2) and for D in round 1. B and C collapse at 1e-3 (validation macro-F1 0.074, a constant prediction), so their optimum lies inside the original grid. Their chosen learning rates are the same as in protocol v1, and their results are identical to v1.

### 3.2 Accuracy on clean ESC-50 (RQ1, RQ2)

| Model | macro-F1 | 95% CI | seed range | ECE ↓ | AUROC risk vs harmless |
|---|---|---|---|---|---|
| C · EAT fine-tuned | **0.926** | [0.904, 0.944] | 0.920–0.936 | 0.071 | **0.995** |
| D32 · Cnn14 32 kHz | 0.912 | [0.889, 0.932] | 0.895–0.933 | 0.088 | 0.987 |
| D · Cnn14 16 kHz | 0.887 | [0.863, 0.909] | 0.870–0.904 | 0.087 | 0.975 |
| B · OpenBEATs fine-tuned | 0.885 | [0.860, 0.906] | 0.876–0.897 | 0.063 | 0.986 |
| A · OpenBEATs frozen | 0.870 | [0.843, 0.894] | 0.842–0.882 | **0.050** | 0.972 |
| E · log-mel + LR | 0.549 | [0.508, 0.588] | 0.549 | 0.104 | 0.786 |

![Macro-F1 per model on ESC-50](results/figures/fig1_macro_f1.png)

*Figure 1. Macro-F1 on the clean ESC-50 test clips, all five folds pooled. The marker is the mean over seeds, the black bar the 95% clip-bootstrap interval, and the grey dots the score of each fold. The fold dots show how much the score varies between rounds.*

Recall per class (share of each class predicted correctly):

| Model | footsteps | door | glass | night act. | background | other |
|---|---|---|---|---|---|---|
| A | 0.875 | 0.807 | 0.915 | 0.950 | 0.785 | 0.949 |
| B | 0.795 | 0.865 | 0.920 | 0.958 | 0.835 | 0.969 |
| C | 0.855 | 0.915 | **0.970** | **0.983** | **0.891** | **0.980** |
| D | 0.860 | 0.802 | 0.960 | 0.980 | 0.836 | 0.951 |
| D32 | **0.905** | 0.912 | 0.935 | 0.960 | 0.853 | 0.964 |
| E | 0.350 | 0.412 | 0.850 | 0.750 | 0.438 | 0.681 |

![Confusion matrices of D32 and C](results/figures/fig3_confusion.png)

*Figure 2. Confusion matrices for the selected model (D32, left) and the model with the highest macro-F1 (C, right), as a percentage of each true class, pooled over seeds and folds. The largest confusions are footsteps called door (6% and 10%) and background called door or night activity.*

![Reliability diagrams per model](results/figures/fig7_calibration.png)

*Figure 3. Reliability diagrams of the top-class confidence (15 bins; empty bins are not drawn). The dashed line is perfect calibration. Bars above the line mean the model is more accurate than its confidence suggests. The ECE differences between models were not tested.*

Comparisons against the reference model B. Each cell gives the interval and the verdict under the decision rule.

| Pair | RQ | Difference (points) | Level | Clip bootstrap | Source bootstrap | Fold t-interval |
|---|---|---|---|---|---|---|
| B − A | RQ1 | +1.5 | 95% | [−0.3, +3.3] not dist. | [−0.6, +3.6] not dist. | [−3.4, +6.3] not dist. |
| B − C | RQ2 | −4.1 | 98.75% | [−6.2, −2.2] worse | [−6.3, −2.2] worse | [−10.4, +2.1] not dist. |
| B − D | RQ2 | −0.3 | 98.75% | [−3.0, +2.3] not dist. | [−3.4, +2.5] not dist. | [−10.0, +9.2] not dist. |
| B − D32 | RQ2 | −2.7 | 98.75% | [−5.2, −0.3] worse | [−5.4, −0.3] worse | [−7.5, +1.8] not dist. |
| B − E | RQ2 | +33.6 | 98.75% | [+28.0, +39.1] better | [+27.0, +39.8] better | [+15.7, +51.4] better |

**RQ1:** full fine-tuning and a tuned linear head on the frozen encoder cannot be told apart under any of the three intervals. Protocol v1 had capped A's learning rate at 1e-4, and there the same comparison gave +11.1 [+8.0, +14.4] (§4.4).

**RQ2:**
- B is worse than EAT (−4.1) and worse than Cnn14 at 32 kHz (−2.7) on both bootstraps. The fold interval confirms neither gap.
- B cannot be told apart from Cnn14 at 16 kHz.
- B is clearly better than the log-mel baseline.

### 3.3 Noise (RQ3)

Mean macro-F1 over 4 SNRs × 2 noise types:

| Model | seen noise | unseen noise | seen − unseen (points) | 95% CI | F1 at 0 dB, seen / unseen |
|---|---|---|---|---|---|
| A | 0.750 | 0.739 | +1.2 | [−0.6, +3.0] | 0.656 / 0.616 |
| B | 0.812 | 0.799 | +1.4 | [+0.3, +2.6] | 0.739 / 0.700 |
| C | **0.870** | **0.868** | +0.2 | [−0.7, +1.0] | **0.811 / 0.800** |
| D | 0.804 | 0.786 | +1.7 | [+0.5, +3.0] | 0.706 / 0.646 |
| D32 | 0.830 | 0.797 | +3.3 | [+1.8, +4.9] | 0.746 / 0.648 |
| E | 0.318 | 0.283 | +3.5 | [+1.9, +5.1] | 0.219 / 0.192 |

![Macro-F1 against SNR for seen and unseen noise](results/figures/fig2_noise.png)

*Figure 4. Macro-F1 against signal-to-noise ratio, for (a) noise types used in training augmentation and (b) noise types never seen in training. Each point is the mean over seeds.*

**RQ3:** unseen noise hurts at most slightly more than seen noise.
- The gap is positive for every model, but the 2-point rule is met only by D32 (+3.3) and E (+3.5). EAT is essentially unaffected (+0.2).
- **The gap cannot be attributed to training exposure.** Model E is trained on clean features without any noise augmentation, yet it shows the largest gap. Washing machine and vacuum cleaner are therefore harder than rain and wind at the same SNR, whether or not a model heard rain and wind in training. The design mixes this difficulty effect with the exposure effect, and cannot separate them.
- Every model loses most at 0 dB. D32, for example, falls from 0.912 on clean clips to 0.746 with seen noise and 0.648 with unseen noise.

### 3.4 Second dataset (RQ4)

| Model | ESC-50 | FSD50K | FSD50K − ESC-50 (points) | 95% CI |
|---|---|---|---|---|
| A | 0.870 | 0.812 | −5.8 | [−10.9, −0.9] |
| B | 0.885 | 0.814 | **−7.1** | [−11.9, −2.8] |
| C | **0.926** | **0.892** | −3.4 | [−7.4, +0.2] |
| D | 0.887 | 0.857 | −3.1 | [−7.5, +0.9] |
| D32 | 0.912 | 0.872 | −4.0 | [−8.4, −0.1] |
| E | 0.549 | 0.517 | −3.2 | [−10.0, +3.1] |

**RQ4:** every model scores lower on FSD50K, by 3 to 7 points.
- The drop clearly exceeds the uncertainty for both OpenBEATs models (A −5.8, B −7.1) and, narrowly, for D32 (−4.0, interval up to −0.1).
- For C, D and E the drop lies within the uncertainty.
- C stays first and D32 second on both datasets. The order of the rest (D, B, A) is not reliable: D and B differ by only 0.2 points on ESC-50, and B and A are tied on FSD50K (0.814 and 0.812).

**Alarm view on FSD50K (exploratory, added after the results were seen).** Macro-F1 also penalises confusions between two risk classes, and a background clip called `other`, which does not matter for an alarm. Counting only risk vs not-risk:

| Model | Risk clips with alarm (124 clips) | 95% CI | Background clips with alarm (31 clips) | 95% CI |
|---|---|---|---|---|
| A | 94.2% | [91.1%, 96.8%] | 28.5% | [16.8%, 40.8%] |
| B | 96.3% | [94.7%, 97.7%] | 22.1% | [12.1%, 33.4%] |
| C | 97.9% | [96.4%, 99.1%] | 16.5% | [7.4%, 27.2%] |
| D | 97.5% | [96.4%, 98.5%] | 18.5% | [9.4%, 29.0%] |
| D32 | 98.3% | [97.3%, 99.1%] | 20.1% | [10.5%, 31.3%] |
| E | 81.9% | [76.8%, 86.6%] | 48.4% | [36.8%, 60.6%] |

- Every neural model still catches 94–98% of the FSD50K risk clips, as many as on ESC-50 or more. The lower macro-F1 on FSD50K therefore comes mostly from confusions that do not change the alarm decision.
- False alarms on background clips are higher than on ESC-50 (17–29%, against 5–10% on all harmless ESC-50 clips). With only 31 background clips the intervals are wide, and 5 of these 31 clips are coughs or sneezes (§4.5).

### 3.5 Everyday distractor sounds

Share of never-seen everyday sounds that raise an alarm:

| Model | all | mouse click | keyboard | clapping | can opening | AUROC risk vs distractors |
|---|---|---|---|---|---|---|
| A | 69.7% | 45.2% | 86.5% | 92.8% | 54.1% | 0.782 |
| B | 70.5% | 58.1% | 93.4% | 89.3% | 41.2% | 0.779 |
| C | 69.6% | 51.9% | 89.6% | 94.0% | 42.7% | 0.861 |
| D | 60.0% | 45.1% | 72.1% | 69.7% | 53.0% | 0.873 |
| D32 | 63.4% | 48.4% | 87.1% | 72.8% | 45.1% | **0.894** |
| E | **55.6%** | 45.0% | 42.0% | 81.0% | 54.5% | 0.679 |

Where the distractors go (share of all distractor predictions, pooled over seeds and round models):

| Model | footsteps | door | glass | night act. | background | other |
|---|---|---|---|---|---|---|
| A | 32.7% | 29.2% | 7.2% | 0.6% | 27.1% | 3.3% |
| B | 36.9% | 24.4% | 7.1% | 2.1% | 25.4% | 4.1% |
| C | 28.9% | 26.7% | 8.6% | 5.3% | 28.8% | 1.7% |
| D | 17.2% | 23.4% | 12.7% | 6.6% | 31.1% | 8.9% |
| D32 | 17.4% | 33.6% | 6.9% | 5.5% | 28.6% | 8.0% |
| E | 14.5% | 4.4% | 18.0% | 18.8% | 34.6% | 9.8% |

The two Cnn14 models raise fewer distractor alarms than the three transformer models, for two reasons:
- They send fewer distractors to *footsteps*: 17%, against 29–37%.
- They send more to the reject class `other`: 8–9%, against 2–4%.

Clapping shows the difference most clearly: 70–73% of clapping clips raise an alarm with D and D32, against 89–94% with A, B and C. EAT almost never uses `other` for an unfamiliar sound (1.7%). These tables describe where the difference comes from, but they do not explain why the encoders behave differently.

**Exploratory confidence threshold.** τ was chosen on the other folds without using distractors:

| Model | τ range | risk detection 0 → τ | distractor alarms 0 → τ | drop (points) [95% CI] |
|---|---|---|---|---|
| A | 0.35–0.53 | 93.9% → 91.3% | 69.7% → 57.1% | 12.6 [10.8, 14.4] |
| B | 0.45–0.59 | 95.8% → 93.6% | 70.5% → 59.8% | 10.7 [9.3, 12.2] |
| C | 0.47–0.61 | 97.7% → 95.8% | 69.6% → 47.8% | 21.8 [18.8, 24.9] |
| D | 0.31–0.45 | 94.4% → 92.1% | 60.0% → 43.3% | 16.6 [14.8, 18.6] |
| D32 | 0.29–0.46 | 96.5% → 94.3% | 63.4% → 50.9% | 12.5 [10.7, 14.4] |
| E | 0.28–0.32 | 82.5% → 79.6% | 55.6% → 53.9% | 1.7 [0.9, 2.8] |

![Risk recall against distractor alarms](results/figures/fig4_distractors.png)

*Figure 5. Trade-off between catching risk clips (x) and raising alarms for never-seen distractors (y) as the confidence threshold τ rises, pooled over seeds and rounds. Open markers: no threshold (τ = 0), the operating point of the main analysis. Filled markers: the exploratory cross-fitted threshold (§2.8). Lower and further right is better.*

### 3.6 Final model selection

| Model | Risk clips with alarm ↑ | False alarms, harmless test ↓ | False alarms, distractors ↓ | Alarm score ↓ | macro-F1 | Eligible (≥ 95%) |
|---|---|---|---|---|---|---|
| D | 94.4% | 8.1% | 60.0% | 34.1% | 0.887 | no |
| **D32** | **96.5%** | 7.8% | 63.4% | **35.6%** | 0.912 | **yes** |
| C | 97.7% | 5.1% | 69.6% | 37.3% | 0.926 | yes |
| B | 95.8% | 7.1% | 70.5% | 38.8% | 0.885 | yes |
| A | 93.9% | 10.1% | 69.7% | 39.9% | 0.870 | no |
| E | 82.5% | 36.6% | 55.6% | 46.1% | 0.549 | no |

**Selected: D32 (Cnn14 at 32 kHz, fine-tuned). The choice is not firm.** The stability bootstrap re-applies the whole rule to 10,000 samples, with each model's seeds, the test clips (by source recording) and the distractors resampled:

| Model | Risk recall [95% CI] | Alarm score [95% CI] | Meets 95% limit | Selected at 93% | 94% | **95%** | 96% | 97% |
|---|---|---|---|---|---|---|---|---|
| D32 | [94.3%, 98.4%] | [32.5%, 38.7%] | 92% | 35% | 46% | **54%** | 50% | 29% |
| D | [90.4%, 97.7%] | [30.3%, 38.2%] | 42% | 58% | 44% | **30%** | 15% | 6% |
| C | [95.6%, 99.3%] | [33.8%, 40.9%] | 99% | 6% | 9% | **15%** | 33% | 62% |
| B | [93.2%, 97.9%] | [35.6%, 41.8%] | 75% | 0% | 0% | **1%** | 1% | 1% |
| A | [88.5%, 97.8%] | [36.4%, 43.2%] | 38% | 0% | 0% | **0%** | 1% | 2% |
| E | [77.4%, 87.4%] | [42.0%, 50.2%] | 0% | 0% | 0% | **0%** | 0% | 0% |

![Risk recall against alarm score](results/figures/fig5_alarm_selection.png)

*Figure 6. The two quantities of the selection rule: risk recall (x, higher is better) and alarm score, the mean of the two false-alarm rates (y, lower is better). Bars are 95% intervals from the stability bootstrap, which resamples seeds, clips by source recording and distractors. The dashed line is the 95% recall limit. Only models to its right are eligible. The bars of D, D32 and C overlap, which is why the choice is not firm.*

- D32 wins in 54% of the samples, below the 80% bar for a firm choice set before the v2 runs. The candidates that cannot be separated are D32, D and C.
- Applied to each seed alone, the rule picks D32, D32, D32, D32 and C.
- The ordinary clip bootstrap of D32's lead over the runner-up C (alarm score −1.8 points, 95% CI [−3.7, +0.2]) already includes 0, even with the models held fixed.
- **Selection optimism.** The same clips both choose the model and report its figures, which could make the chosen model look better than it is. A split-half check measured this. Over 2,000 random halves, the model was chosen on one half and its figures were compared with those on the other half. On average they were better on the choosing half by 1.2 points of risk recall and 0.1 point of alarm score. The spread is wide, though: across the 2,000 halves, the 95% range of the risk-recall optimism runs from −2.8 to +6.2 points. That matters here because D32's risk recall (96.5%) is only 1.5 points above the 95% limit. On fresh clips it could fall below the limit, which is consistent with D32 meeting the limit in 92%, not 100%, of the stability samples. The alarm score itself is hardly flattered.
- The model with the highest macro-F1 (C) is not the model selected for the alarm.

### 3.7 Cost

Measured on an RTX 3050 laptop GPU:

| Model | Parameters | Size | CPU ms / clip | GPU ms / clip |
|---|---|---|---|---|
| A / B | 90.3 M | 345 MB | 105 / 104 | 33 |
| C | 90.0 M | 343 MB | 89 | 15 |
| D | 80.8 M | 308 MB | 109 | 9 |
| D32 | 80.8 M | 308 MB | 122 | 9 |
| E | 1,030 | – | – | – |

![Accuracy against CPU latency](results/figures/fig6_cost.png)

*Figure 7. Macro-F1 against CPU latency per one-second clip, measured on the laptop. Labels give CPU and GPU latency and model size. E is not drawn.*

Every neural model runs well under real time for one-second clips, even on a laptop CPU.

---

## 4. Discussion

### 4.1 Main findings

1. **Full fine-tuning adds little once the frozen model is tuned properly (RQ1).**
   - A linear head on the frozen OpenBEATs encoder needs a learning rate of 1e-3 to 1e-2, 10 to 1000 times higher than fine-tuned OpenBEATs (B).
   - With that learning rate it reaches 0.870 macro-F1. That is 1.5 points below full fine-tuning, a gap that cannot be resolved.
   - It also has the lowest calibration error (ECE 0.050, against 0.063 for B). Calibration differences were not tested, so this is descriptive only.
   - The 11-point gap reported under protocol v1 was an artefact of tuning (§4.4). For this task, the benefit of full fine-tuning is at most small.
2. **OpenBEATs is not the best encoder here (RQ2).** On both bootstraps, fine-tuned OpenBEATs scores below EAT (−4.1) and below Cnn14 at 32 kHz (−2.7). The fold interval, with only 5 folds, confirms neither gap. EAT is itself a self-supervised encoder and is the most accurate model. The result is therefore about this particular encoder, not about self-supervised pretraining in general.
3. **Robustness does not follow one ranking (RQ3, RQ4).**
   - EAT keeps the highest scores under noise and on FSD50K.
   - The two OpenBEATs models lose the most on FSD50K (−5.8 and −7.1 points).
   - D32 is the most accurate Cnn14, yet it is the only fine-tuned model whose unseen-noise gap meets the 2-point rule (+3.3 points seen − unseen). Its interval [+1.8, +4.9] overlaps that of D [+0.5, +3.0], and no paired test between the models was run. As §3.3 shows, that gap cannot be attributed to the noise heard in training.
   - The study does not test why the models differ in robustness.
4. **The sample-rate effect is a hypothesis, not a finding.**
   - D32 beats D by +2.4 macro-F1 points: 95% CI [+0.5, +4.4] on a clip bootstrap, which is not one of the planned comparisons.
   - It is tempting to credit the 32 kHz input. But D and D32 are separately pretrained checkpoints, and they also differ in the upper mel limit (8 vs 14 kHz), the FFT size and the hop.
   - A test of the sample rate would need one checkpoint run at both rates.
5. **Accuracy and alarm quality are different goals.**
   - EAT has the best macro-F1, the best risk recall and the fewest false alarms on harmless *test* clips.
   - It still loses the alarm ranking, because it raises an alarm for 69.6% of never-seen distractors, against 63.4% for D32.
   - The distractor tables (§3.5) show the mechanism: the transformer models rarely put unfamiliar sounds into the reject class and often call them footsteps.
   - An alarm has to be selected on how it treats sounds it has never heard, not on how well it separates the known classes.

### 4.2 Why D32, and how firm the choice is

D32 has the second-best accuracy and the highest AUROC against distractors (0.894). Under the pre-set rule it is the single best choice: it wins in 54% of the stability samples and on 4 of 5 seeds. That is not enough to call the choice firm, for three reasons:

- **The recall limit decides between D32 and D.** D has the lowest alarm score of all (34.1%), but it meets the 95% recall limit in only 42% of the samples, while D32 meets it in 92%. At a 93% limit D would win in 58% of the samples, and at 97% EAT would win in 62%. The choice among D, D32 and C is therefore set by how many missed risk sounds a caregiver accepts. That value is a clinical choice, not a statistical one (`config.MIN_RISK_RECALL`).
- **D32 and EAT are close on the alarm score.** The difference is −1.8 points, CI [−3.7, +0.2], so the interval includes 0 even when the trained models are held fixed.
- **The threshold trade-off.** The exploratory confidence threshold changes the two models differently:
  - D32: distractor alarms fall from 63.4% to 50.9%, but risk detection falls to 94.3%, below the 95% requirement.
  - EAT: distractor alarms fall from 69.6% to 47.8%, and risk detection stays at 95.8%.

  A threshold-based version of the rule would therefore pick EAT. This analysis was designed after the distractor result was seen, so it is a hypothesis for a confirmatory study, not a result.

What the data support is narrower than a single winner. For this alarm, a fine-tuned Cnn14 or EAT model is preferable to OpenBEATs, and D32 is the best choice under the selection rule, but not by a resolvable margin.

### 4.3 The open problem: sounds from outside the training classes

Even the selected model raises an alarm for 63% of never-seen everyday sounds, mostly as *door* or *footsteps*. Keyboard typing (87%) and clapping (73%) are the worst cases.
- A closed-set classifier must assign every input to one of its six classes.
- Short percussive sounds are acoustically close to knocks and steps.
- The `other` class helps only for sounds like the ones it contains, and the transformer models hardly use it for anything new (§3.5).

Directions for the next study:
- a much broader reject class;
- open-set or out-of-distribution detection on the embedding;
- calibrated rejection, since the confidence threshold cuts distractor alarms by 11–22 points;
- temporal context: a real wandering event is a sequence of steps and a door, not one 1-second clip.

### 4.4 Methodological notes

- **The tuning range changed a conclusion.**
  - Protocol v1 searched learning rates up to 1e-4. The chosen value sat at that upper edge in 17 of 20 model-rounds for A, B, D and D32.
  - Protocol v2 widened the grid to 1e-3 and extended it further wherever the best value was still the largest one tried. Afterwards, no choice is at the edge.
  - With this tuning, A rose from 0.773 to 0.870, D from 0.861 to 0.887 and D32 from 0.903 to 0.912. RQ1 changed from "+11.1, confirmed by all three intervals" to "+1.5, not distinguishable".
  - B and C kept their learning rates and reproduced their v1 results exactly.
  - Two models can be compared fairly only when each is tuned to its optimum, and a choice at the edge of a grid means the optimum has not been found. Stage s5 now checks for this automatically.
- **Protocol history: what was decided when.** The protocol changed during the study, and some changes were made after results had been seen. In order:
  1. *Already in the code that produced the v1 runs:* the alarm rule itself (≥ 95% risk recall, then the lowest alarm score), the three intervals and the 2-point minimum difference.
  2. *After the v1 test results had been seen* (commit `82e49bd`): the stability bootstrap, the 80% bar for "firm", the 5% bar for candidates, the recall-limit sensitivity (93–97%), and the grid widened to 1e-3. On the v1 predictions, D32 had been reported as the selected model, and the new bootstrap gave it only 44%. The change made the rule stricter, not more favourable to any model, but it was made on the same test clips that v2 then used again.
  3. *After a first v2 tuning session, before any v2 test predictions existed* (commit `4c75f41`): the automatic upward extension of the learning-rate grid. It was prompted by validation scores only, because A still chose the largest value tried.
  4. *After the v2 results had been seen:* the split-half optimism check (§3.6), the alarm view on FSD50K (§3.4), the D32 vs D comparison and the confidence threshold τ (§4.2). These are exploratory.

  No test fold was used to choose any setting. But the test clips are not fresh for the final model choice, since the same clips were seen under v1. Only an independent set, such as real night-time recordings, can confirm the choice.
- **Three intervals, and they disagree.** Both bootstraps treat the trained models as fixed, so they are narrow. The fold interval counts variation between training runs, but with 4 degrees of freedom it is wide. B vs E holds under all three intervals. B vs C and B vs D32 hold only under the bootstraps, and RQ1 holds under none.
- **The 2-point minimum difference** stops tiny but "significant" gaps from counting as wins. With 400–560 test clips, the fold interval cannot resolve differences below roughly 4–6 points anyway.
- **Per-round tuning.** Protocol v0 tuned W and the learning rates once, on round 1. That leaks round-1 information into the other rounds' test folds and favours models that suit the round-1 settings. Since protocol v1, every round is tuned on its own validation fold.
- **Reproducibility.**
  - The data are checksummed and the seeds are fixed. Two same-seed runs of model A gave identical scores. A full rerun of all 25 D32 runs came out bit-identical (§2.6). A fine-tuned EAT run (C, round 1, seed 0), retrained from scratch on a Kaggle Tesla T4 in float16 mixed precision, reproduced the saved probabilities bit for bit (§2.7, `results/checks/s6_reproduce.json`). The saved prediction files predate the recording of the environment, so the match on the same GPU type is also the main evidence that the saved runs were trained on a T4.
  - The training logs of the v2 runs are in `results/logs/`. The exact Kaggle library versions were not recorded. New runs now store the library versions, the GPU and a hash of the code in every prediction file. The laptop environment of the evaluation is pinned in `requirements-lock.txt`.
  - An automatic check confirms that no Freesound recording is in both ESC-50 and the FSD50K candidates.
  - The whole results folder regenerates from the saved predictions.
  - The v2 evaluation rerun on the laptop matches the Kaggle output.
  - The float16 overflow found in D32 would silently have produced NaN probabilities. It is now caught, recomputed in float32, and covered by a unit test.

### 4.5 Limitations

- **Not tested with a real system or under real conditions (the main limitation).** Everything here is a lab evaluation on curated recordings:
  - The data are short clips from Freesound, each cut to its loudest window. They are not continuous night-time recordings from a real home, and a real deployment needs event detection over a stream.
  - Noise is mixed in digitally, not recorded in real rooms with their reverberation and microphones.
  - No alarm system was built or run, nothing was deployed in a home, and no person with dementia or caregiver was involved.

  How well the alarm works in real use is therefore unknown, and it is likely lower than reported here. The next step is to record real night-time audio in homes and test the selected models on it. Such data would also serve as an independent set for confirming the model choice.
- **Statistical power.** With 560 ESC-50 clips (40–160 per class) and 155 FSD50K clips, power is limited. Differences below about 4–6 points cannot be resolved.
- **Selection on the test predictions.** The final model is chosen and reported on the same test predictions, which were also seen under protocol v1. A split-half check (§3.6) puts the optimism at about 1.2 points of risk recall on average (95% range −2.8 to +6.2) and 0.1 point of alarm score. That is small for the alarm score, but not small against D32's 1.5-point margin above the recall limit.
- **FSD50K labels.** The FSD50K clips were screened by one listener, with no second rater, and most manual rejections have no recorded reason. The accepted labels do not always match the ESC-50 class mapping:
  - Coughs and sneezes were accepted as `background`, although ESC-50 maps them to `other`. Five of the 31 background test clips are coughs or sneezes, and one is a thunder crack.
  - The door class contains almost only knocks, not creaking doors.

  This adds label noise to the FSD50K macro-F1 (RQ4). The alarm view in §3.4 is less affected, because `background` and `other` are both harmless.
- **Scope of the false-alarm measurement.** False alarms on unfamiliar sounds were measured on ESC-50 only. The FSD50K set has no `other` class and no distractors.
- **Distractor coverage.** The distractor set has only four categories, and so does the `other` class. Both are small samples of "everything else".
- **Window length.** W was tuned with the frozen model A only, on one seed, at a fixed learning rate of 1e-4 (`config.W_SELECTION_LR`), then reused for every model. Tuning later showed that A's best learning rate is 1e-3 to 1e-2, so W was chosen while A was under-trained, and the chosen W varies between rounds (0.5 to 1.5 s). Another W could suit the other models better.
- **Noise types.** The seen and unseen noise types also differ in difficulty (§3.3), so RQ3 cannot isolate the effect of training exposure.
- **Alarm decision.** An alarm is a per-clip argmax decision. The main analysis applies no confidence threshold and no smoothing over time.
- **Pretraining overlap.** OpenBEATs was pretrained on data that include Freesound [19], which is also the source of ESC-50 and FSD50K. This possible overlap would favour A and B, which nevertheless did not come out ahead.
- **Licence.** ESC-50 is licensed for non-commercial use only, so the results and any fine-tuned weights are non-commercial.

### 4.6 Conclusion

A pretrained audio model trained on a few hundred labelled clips can recognise night-time risk sounds well:
- macro-F1 of up to 0.93;
- up to 98% of risk clips caught;
- a few percent false alarms on known harmless sounds.

Once every model is tuned over a wide enough range:
- A linear head on a frozen OpenBEATs encoder comes within 1.5 points of full fine-tuning.
- EAT is the most accurate model, and it keeps the highest scores under noise and on FSD50K. Whether it also loses the least was not tested between models.
- Cnn14 at 32 kHz is the best choice for a caregiver alarm under the selection rule, because it raises fewer alarms for unfamiliar sounds. That choice cannot be separated from Cnn14 at 16 kHz or from EAT, and it depends on how many missed risk sounds are acceptable.

The gap between the accuracy ranking and the alarm ranking is the main lesson of the study. A model for an alarm must be selected on its false alarms for sounds it has never heard. On that measure all current models are still far from usable, since 55–71% of such sounds raise an alarm. All of these results come from curated lab clips. The next study should record real night-time audio in homes, test the alarm there, and target the open-set problem directly.

---

## References

[1] L. Ault, R. Goubran, B. Wallace, H. Lowden, and F. Knoefel, "Smart home technology solution for night-time wandering in persons with dementia," *J. Rehabil. Assist. Technol. Eng.*, vol. 7, pp. 1–8, 2020, doi: 10.1177/2055668320938591.

[2] Y. J. Park, S. Y. Jung, T. Y. Son, and S. J. Kang, "Self-organizing IoT device-based smart diagnosing assistance system for activities of daily living," *Sensors*, vol. 21, no. 3, Art. 785, 2021, doi: 10.3390/s21030785.

[3] T. G. Stavropoulos, A. Papastergiou, L. Mpaltadoros, S. Nikolopoulos, and I. Kompatsiaris, "IoT wearable sensors and devices in elderly care: A literature review," *Sensors*, vol. 20, no. 10, Art. 2826, 2020, doi: 10.3390/s20102826.

[4] V. Despotovic, P. Pocta, and A. Zgank, "Audio-based active and assisted living: A review of selected applications and future trends," *Comput. Biol. Med.*, vol. 149, Art. 106027, 2022, doi: 10.1016/j.compbiomed.2022.106027.

[5] D. Maunder, J. Epps, E. Ambikairajah, and B. Celler, "Robust sounds of activities of daily living classification in two-channel audio-based telemonitoring," *Int. J. Telemed. Appl.*, vol. 2013, Art. 696813, 2013, doi: 10.1155/2013/696813.

[6] J. Wu, Y. Feng, and C. K. Chang, "Sound of daily living identification based on hierarchical situation audition," *Sensors*, vol. 23, no. 7, Art. 3726, 2023, doi: 10.3390/s23073726.

[7] R. M. Alsina-Pagès, J. Navarro, F. Alías, and M. Hervás, "homeSound: Real-time audio event detection based on high performance computing for behaviour and surveillance remote monitoring," *Sensors*, vol. 17, no. 4, Art. 854, 2017, doi: 10.3390/s17040854.

[8] J. Chin, A. Tisan, V. Callaghan, and D. Chik, "Smart-object-based reasoning system for indoor acoustic profiling of elderly inhabitants," *Electronics*, vol. 10, no. 12, Art. 1433, 2021, doi: 10.3390/electronics10121433.

[9] C. Lee, A. H. Yuh, and S. J. Kang, "Real-time prediction of resident ADL using edge-based time-series ambient sound recognition," *Sensors*, vol. 24, no. 19, Art. 6435, 2024, doi: 10.3390/s24196435.

[10] D. Liang and E. Thomaz, "Audio-based activities of daily living (ADL) recognition with large-scale acoustic embeddings from online videos," *Proc. ACM Interact. Mob. Wearable Ubiquitous Technol.*, vol. 3, no. 1, Art. 17, 2019, doi: 10.1145/3314404.

[11] I. Potamitis, "Affordable audio hardware and artificial intelligence can transform the dementia care pipeline," *Algorithms*, vol. 18, no. 12, Art. 787, 2025, doi: 10.3390/a18120787.

[12] S. Jiao, G. Li, G. Zhang, J. Zhou, and J. Li, "Multimodal fall detection for solitary individuals based on audio-video decision fusion processing," *Heliyon*, vol. 10, no. 8, Art. e29596, 2024, doi: 10.1016/j.heliyon.2024.e29596.

[13] J. Lian, X. Yuan, M. Li, and N.-F. Tzeng, "Fall detection via inaudible acoustic sensing," *Proc. ACM Interact. Mob. Wearable Ubiquitous Technol.*, vol. 5, no. 3, Art. 114, 2021, doi: 10.1145/3478094.

[14] E. Casilari, R. Lora-Rivera, and F. García-Lagos, "A study on the application of convolutional neural networks to fall detection evaluated with multiple public datasets," *Sensors*, vol. 20, no. 5, Art. 1466, 2020, doi: 10.3390/s20051466.

[15] Q. Kong, Y. Cao, T. Iqbal, Y. Wang, W. Wang, and M. D. Plumbley, "PANNs: Large-scale pretrained audio neural networks for audio pattern recognition," arXiv:1912.10211v5, 2020.

[16] Y. Gong, Y.-A. Chung, and J. Glass, "AST: Audio spectrogram transformer," in *Proc. Interspeech*, 2021, pp. 571–575, doi: 10.21437/Interspeech.2021-698.

[17] S. Chen, Y. Wu, C. Wang, S. Liu, D. Tompkins, Z. Chen, W. Che, X. Yu, and F. Wei, "BEATs: Audio pre-training with acoustic tokenizers," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 202, 2023, pp. 5178–5193.

[18] W. Chen, Y. Liang, Z. Ma, Z. Zheng, and X. Chen, "EAT: Self-supervised pre-training with efficient audio transformer," in *Proc. 33rd Int. Joint Conf. Artif. Intell. (IJCAI)*, 2024, pp. 3807–3815, doi: 10.24963/ijcai.2024/421.

[19] S. Bharadwaj, S. Cornell, K. Choi, S. Fukayama, H. Shim, S. Deshmukh, and S. Watanabe, "OpenBEATs: A fully open-source general-purpose audio encoder," arXiv:2507.14129v2, 2026.

[20] A. E. Öztürk, E. Kiymik, and K. M. Özkök, "Novel dataset and model for restroom sound event classification," *Sci. Rep.*, vol. 15, Art. 32212, 2025, doi: 10.1038/s41598-025-18154-z.

[21] K. J. Piczak, "ESC: Dataset for environmental sound classification," in *Proc. ACM Int. Conf. Multimedia (MM '15)*, Brisbane, Australia, Oct. 2015, doi: 10.1145/2733373.2806390.

[22] E. Fonseca, X. Favory, J. Pons, F. Font, and X. Serra, "FSD50K: An open dataset of human-labeled sound events," arXiv:2010.00475v1, 2020.


---

## Appendix A. Reproducing the results

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest tests
```

- **Rebuild every result (CPU, about 2 minutes).** Open `pipeline.ipynb`, keep `RUN_TRAINING = False` and run all cells.
- **Full study (GPU, roughly 6–10 hours on a Kaggle T4 or RTX 3050).** Set `RUN_TRAINING = True`. To train in the cloud, run s1–s3 on the laptop, upload the repository with `data/prepared/` and `data/weights/`, set `ENV = "kaggle"` and run "Save & Run All". Then merge the downloaded `results/` on the laptop with `stages.merge_results(...)`.
- **Check that training reproduces (GPU, a few minutes).** Set `REPRODUCE_CHECK = True` and run on a Kaggle Tesla T4. One saved run is retrained and compared bit for bit; the result goes to `results_repro/reproduce_check.json`. A different GPU is expected to give slightly different numbers.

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
