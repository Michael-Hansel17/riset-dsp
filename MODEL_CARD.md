# Model card: EAT Base fine-tuned for household night-time sounds (model C)

Model C had the highest accuracy in this study. This card describes the trained configuration. Fine-tuned weights are not distributed. Every number below comes from `hasil/L10/laporan.json` and `hasil/L11/ringkasan.json`.

## Model details

- **Backbone:** EAT Base (`worstchan/EAT-base_epoch30_pretrain`, MIT), self-supervised pretraining on AudioSet, about 90 M parameters, all of them fine-tuned.
- **Input:** one 1-second mono window at 16 kHz (the loudest window of a clip, RMS-normalised to −20 dBFS), 128-bin Kaldi fbank.
- **Output:** softmax over 5 classes: `langkah_kaki` (footsteps), `pintu` (door knock/creak), `kaca_pecah` (glass breaking), `aktivitas_malam` (toilet flush, pouring water), `latar` (background: snoring, clock tick, breathing, water drops).
- **Training:** AdamW with learning rate 3e-5 (head 10×), weight decay 0.01, batch 16, at most 30 epochs with early stopping on validation macro-F1, class-weighted cross-entropy, SpecAugment, time shift, mixup and rain/wind noise at 5–20 dB SNR. 5 folds × 5 seeds.
- **Developed by:** Michael Hansel, 2026, as part of a pre-registered comparison of five models (see [README](README.md)).

## Intended use

Research and teaching on small-data audio classification, robustness and open-set behaviour. It can serve as a baseline for household sound-event recognition on short, pre-segmented clips.

## Out-of-scope use

- **Do not use it as a security or safety alarm.** It raises false alarms on 70% of everyday distractor sounds it has never heard.
- Continuous audio streams, outdoor audio, or sound classes outside the five above.
- Any commercial use: the training data (ESC-50) are CC BY-NC 3.0.
- Monitoring people without their consent.

## Performance (ESC-50, 5-fold, 400 test clips, mean of 5 seeds)

| Metric | Value |
|---|---|
| Macro-F1 | 0.925 (95% CI 0.901–0.946) |
| Recall: footsteps / door / glass / night activity / background | 88% / 91% / 98% / 98% / 92% |
| AUROC, risky vs background | 0.993 |
| Missed risky sounds (predicted as background) | 1.6% |
| False alarms on background | 7.9% |
| Expected calibration error | 0.074 |
| Macro-F1 at 0 dB SNR, unseen noise (washing machine, vacuum) | 0.792 |
| Macro-F1 on FSD50K (cross-dataset, 155 hand-curated clips, no retraining) | 0.902 |
| **False alarms on unseen distractors** (clapping, typing, mouse click, can opening) | **70%** (55% with an exploratory confidence threshold) |
| AUROC, risky vs distractors | 0.820 |
| Latency per 1-s clip (RTX 3050 Laptop GPU / CPU) | 30 ms / 111 ms |

## Known failure modes

- **Open-set false alarms.** Sharp, percussive sounds such as clapping (96%) and keyboard typing (95%) are classified as footsteps or a door, because the background class only contains calm sounds.
- **Confusions between footsteps and door,** which are both short impulsive sounds.
- **Short clips only.** Training and testing used the loudest 1-second window, which favours clear events over faint or overlapping ones.

## Data

ESC-50 (CC BY-NC 3.0): 400 clips in 5 classes, plus 160 noise clips and 160 distractor clips from other ESC-50 categories. For cross-dataset testing, FSD50K eval (CC BY 4.0, per-clip licences in `kurasi/e4_manifest.csv`), with clips whose Freesound recording also appears in ESC-50 removed. Sources and checksums are in [`docs/data_dan_bobot.md`](docs/data_dan_bobot.md).

## Ethical considerations

Household audio is sensitive. Any deployment would need consent from everyone in the home, processing on the device, and no storage of raw audio. Given the false-alarm rate above, the model should not trigger any automatic action.
