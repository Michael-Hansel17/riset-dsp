"""Every setting of the experiment in one place.

Change a value here, never inside a stage. Paths depend on where the pipeline runs (laptop, Colab,
Kaggle) and are built by `Paths.for_env`.
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# ---- where things live ------------------------------------------------------------------------
@dataclass
class Paths:
    root: Path          # repository folder (code, manifests)
    data: Path          # raw audio: ESC-50, FSD50K
    weights: Path       # pretrained checkpoints
    prepared: Path      # preprocessed waveforms (.npz); the only data a cloud GPU needs
    results: Path       # predictions, evaluation, figures, RESULTS.md

    @classmethod
    def for_env(cls, env="local", root=None, data=None, results=None):
        """local / colab: everything under the repository folder (on Colab, keep the folder on Google
        Drive so a disconnect loses nothing). kaggle: the repository is a read-only input dataset, so
        results go to /kaggle/working/results."""
        root = Path(root) if root else ROOT
        data = Path(data) if data else root / "data"
        if results:
            results = Path(results)
        elif env == "kaggle":
            results = Path("/kaggle/working/results")
        else:
            results = root / "results"
        return cls(root=root, data=data, weights=data / "weights", prepared=data / "prepared", results=results)

    @property
    def esc50(self):
        return self.data / "esc50" / "ESC-50-master"

    @property
    def fsd50k_audio(self):
        return self.data / "fsd50k" / "FSD50K.eval_audio"

    @property
    def fsd50k_curated(self):
        return self.data / "fsd50k" / "curated"

    @property
    def manifests(self):
        return self.root / "manifests"

    @property
    def predictions(self):
        return self.results / "predictions"


# ---- classes ------------------------------------------------------------------------------------
# A "risk" sound should raise an alarm for a caregiver; "background" and "other" should not.
CLASSES = ["footsteps", "door", "glass_breaking", "night_activity", "background", "other"]
RISK_CLASSES = ["footsteps", "door", "glass_breaking", "night_activity"]
BACKGROUND = "background"
ESC50_TO_CLASS = {
    "footsteps": "footsteps",
    "door_wood_knock": "door", "door_wood_creaks": "door",
    "glass_breaking": "glass_breaking",
    "toilet_flush": "night_activity", "pouring_water": "night_activity",
    "snoring": "background", "clock_tick": "background", "breathing": "background", "water_drops": "background",
    # everyday indoor sounds that must NOT raise an alarm (reject class); disjoint from DISTRACTORS
    "coughing": "other", "sneezing": "other", "dog": "other", "cat": "other",
}

# ---- noise and distractors -------------------------------------------------------------------
NOISE_SEEN = ["rain", "wind"]                           # used in training augmentation and in testing
NOISE_UNSEEN = ["washing_machine", "vacuum_cleaner"]    # test only
NOISE = NOISE_SEEN + NOISE_UNSEEN
DISTRACTORS = ["mouse_click", "keyboard_typing", "clapping", "can_opening"]   # never trained on
TEST_SNR_DB = [20, 10, 5, 0]
AUGMENT_SNR_DB = (5.0, 20.0)
NOISE_P = 0.5                   # probability that a training clip gets noise
ACTIVE_FRAME_S = 0.02           # SNR is measured on active 20 ms frames ...
ACTIVE_THRESHOLD_DB = 30.0      # ... within 30 dB of the loudest frame

# ---- preprocessing ------------------------------------------------------------------------------
SR = 16000
RMS_TARGET_DB = -20.0
FSD50K_WINDOW_S = 1.5           # length of the listened-to FSD50K windows; every W must be <= this

# ---- cross-validation ---------------------------------------------------------------------------
FOLDS = [1, 2, 3, 4, 5]


def fold_split(round_):
    """Round r: test fold = r, validation fold = the next one (cyclic), training = the other three."""
    test = round_
    val = round_ % 5 + 1
    train = [f for f in FOLDS if f not in (test, val)]
    return train, val, test


# ---- models -------------------------------------------------------------------------------------
MODELS = {
    "A": dict(name="OpenBEATs frozen + linear head", backbone="openbeats", frozen=True, sr=16000),
    "B": dict(name="OpenBEATs fine-tuned", backbone="openbeats", frozen=False, sr=16000),
    "C": dict(name="EAT fine-tuned", backbone="eat", frozen=False, sr=16000),
    "D": dict(name="Cnn14 16 kHz fine-tuned", backbone="cnn14", frozen=False, sr=16000),
    "D32": dict(name="Cnn14 32 kHz fine-tuned", backbone="cnn14", frozen=False, sr=32000),
    "E": dict(name="log-mel statistics + logistic regression", backbone="logmel", frozen=False, sr=16000),
}
NEURAL_MODELS = [m for m, v in MODELS.items() if v["backbone"] != "logmel"]
PROPOSED_MODEL = "B"            # the model every other model is compared against (RQ1)

# ---- tuning (stage s5): chosen per round on that round's validation fold only ---------------------
W_GRID = [0.5, 0.75, 1.0, 1.5]          # seconds
W_SELECTION_MODEL = "A"
W_SELECTION_LR = 1e-4                   # fixed learning rate while W is chosen
LR_GRID = [3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]   # v1 stopped at 1e-4, where A, B, D and D32 peaked
LR_MAX_EXTENSIONS = 3           # if the best lr is the largest tried, try 3e-3, 1e-2, 3e-2 (per model and round)
E_C_GRID = [0.01, 0.1, 1.0, 10.0]       # regularisation for model E (chosen inside every fit)

# ---- training (stage s6) --------------------------------------------------------------------------
SEEDS = [0, 1, 2, 3, 4]
MAX_EPOCHS = 30
PATIENCE = 5                    # early stopping on validation macro-F1
BATCH_SIZE = 16
HEAD_LR_FACTOR = 10
WEIGHT_DECAY = 0.01
MIXUP_ALPHA = 0.2
MAX_SHIFT = 0.2                 # circular time shift, fraction of clip length
SPECAUGMENT = dict(freq_masks=2, freq_width=8, time_masks=2, time_width=10)

# ---- automatic checks (stages s3, s4) ----------------------------------------------------------------
MAX_ZERO_SHARE = 0.02
MAX_SNR_ERROR_DB = 0.1
SHUFFLED_LABEL_F1_RANGE = (0.5, 1.75)   # multiples of chance level (1 / number of classes)
MAX_REPEAT_DIFF = 0.005                 # same seed twice: macro-F1 may differ by at most 0.5 points
MIN_FSD50K_CLIPS_PER_CLASS = 30

# ---- statistics -------------------------------------------------------------------------------------
N_BOOTSTRAP = 10_000
MIN_DIFFERENCE = 0.02           # a model is "better" only if the CI excludes 0 AND the gap is >= 2 points
CI_LEVEL = 0.95                 # family level; RQ1 splits it over its 5 comparisons (Bonferroni, 99% each)
ECE_BINS = 15
THRESHOLD_GRID_STEP = 0.01      # exploratory rejection threshold
THRESHOLD_MAX_DETECTION_DROP = 0.02

# ---- final model selection (stage s8) ----------------------------------------------------------------
# A caregiver alarm must rarely miss a risk sound and rarely ring for harmless sounds.
MIN_RISK_RECALL = 0.95          # constraint: share of risk clips that raise an alarm
# How firm the choice is (fixed before the v2 runs): the whole rule is re-applied to bootstrap samples that
# resample the seeds of every model, the ESC-50 test clips by source recording and the distractor clips.
SELECTION_FIRM_SHARE = 0.80     # "firm" only if one model wins in at least this share of the samples
SELECTION_CANDIDATE_SHARE = 0.05    # models that win in at least this share are reported as candidates
RECALL_SENSITIVITY = [0.93, 0.94, 0.95, 0.96, 0.97]     # the rule is also reported at these recall limits
# score to minimise: mean of (false-alarm rate on background/other test clips,
#                             false-alarm rate on the unseen distractor clips)
