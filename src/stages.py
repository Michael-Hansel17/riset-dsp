"""The nine pipeline stages. pipeline.ipynb calls them in order; each one can be re-run on its own and
skips work whose output already exists.

  s1 get_data      download ESC-50 and the pretrained weights; verify SHA-256 checksums
  s2 fsd50k        rebuild the curated FSD50K clips from the stored listening decisions
  s3 prepare       preprocess every clip once (portable bundle for cloud GPUs) + data checks
  s4 sanity        weights load correctly; training code can learn, cannot cheat, is reproducible
  s5 tune          per round, on that round's validation fold only: window W and learning rates
  s6 train         every model x round x seed; saves per-clip predictions
  s7 evaluate      every metric and interval, from saved predictions only
  s8 select        answers to the research questions + the final model for the caregiver alarm
  s9 report        figures and results/RESULTS.md
"""
import hashlib
import json
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config as C


# ---- run settings and helpers ----------------------------------------------------------------------
@dataclass
class Run:
    paths: C.Paths
    models: list = field(default_factory=lambda: list(C.MODELS))
    rounds: list = field(default_factory=lambda: list(C.FOLDS))
    seeds: list = field(default_factory=lambda: list(C.SEEDS))
    smoke: bool = False          # tiny end-to-end test: few clips, 1 epoch, 1 seed, separate results folder

    def __post_init__(self):
        if self.smoke:
            self.paths = C.Paths(**{**self.paths.__dict__, "results": self.paths.results.parent / "results_smoke"})
            self.seeds = self.seeds[:1]
        self.paths.results.mkdir(parents=True, exist_ok=True)

    @property
    def max_epochs(self):
        return 1 if self.smoke else C.MAX_EPOCHS

    @property
    def w_grid(self):
        return [1.0] if self.smoke else C.W_GRID

    @property
    def lr_grid(self):
        return [1e-4] if self.smoke else C.LR_GRID

    def subset(self, X, y, n=48):
        """In smoke mode, keep a few training clips of every class."""
        if not self.smoke:
            return X, y
        idx = np.concatenate([np.flatnonzero(y == k)[:max(2, n // len(C.CLASSES))] for k in np.unique(y)])
        return X[idx], y[idx]

    def log(self, stage):
        d = self.paths.results / "logs"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{stage}.log"

        def write(*a):
            s = " ".join(str(x) for x in a)
            print(s, flush=True)
            with open(f, "a", encoding="utf-8") as h:
                h.write(s + "\n")
        write(f"===== {stage} {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
        return write


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def fail_if(problems, stage):
    if problems:
        raise AssertionError(f"{stage} check failed:\n  - " + "\n  - ".join(problems))


# ---- s1: data and weights ----------------------------------------------------------------------------
DOWNLOADS = {
    "esc50": ("https://github.com/karolpiczak/ESC-50/archive/master.zip", "esc50/ESC-50-master.zip"),
    "openbeats_config": ("https://huggingface.co/shikhar7ssu/OpenBEATs-Base-i3/resolve/main/work/nvme/bbjs/"
                         "sbharadwaj/7Msounds/exp/beats_iter2_base2.tune_lr5e-4_warmup40000_bins1600000_"
                         "totalsteps400000/config.yaml", "weights/openbeats_base_i3/config.yaml"),
    "openbeats_weights": ("https://huggingface.co/shikhar7ssu/OpenBEATs-Base-i3/resolve/main/work/nvme/bbjs/"
                          "sbharadwaj/7Msounds/exp/beats_iter2_base2.tune_lr5e-4_warmup40000_bins1600000_"
                          "totalsteps400000/epoch_latest.pt", "weights/openbeats_base_i3/epoch_latest.pt"),
    "eat_config": ("https://huggingface.co/worstchan/EAT-base_epoch30_pretrain/resolve/main/config.json",
                   "weights/eat_base/config.json"),
    "eat_weights": ("https://huggingface.co/worstchan/EAT-base_epoch30_pretrain/resolve/main/model.safetensors",
                    "weights/eat_base/model.safetensors"),
    "cnn14_16k": ("https://zenodo.org/records/3987831/files/Cnn14_16k_mAP%3D0.438.pth?download=1",
                  "weights/cnn14_16k/Cnn14_16k_mAP=0.438.pth"),
    "cnn14_32k": ("https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1",
                  "weights/cnn14_32k/Cnn14_mAP=0.431.pth"),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def s1_get_data(run, verify=True):
    """Downloads what is missing (ESC-50 about 600 MB, four checkpoints about 1.4 GB). The FSD50K audio
    (about 11 GB) is only needed to rebuild the curated clips in s2 and is not downloaded automatically:
    get FSD50K.eval_audio.zip + .z01 from zenodo.org/records/4060432, extract with 7-Zip into
    data/fsd50k/FSD50K.eval_audio/."""
    log = run.log("s1_get_data")
    P = run.paths
    for key, (url, rel) in DOWNLOADS.items():
        if key == "esc50":
            # a cloud copy with data/prepared/ needs no raw audio (and its input folder is read-only)
            if (P.esc50 / "meta" / "esc50.csv").exists() or any(P.prepared.glob("classes_*.npz")):
                continue
        elif (P.data / rel).exists():
            continue
        dst = P.data / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        log(f"downloading {key} ...")
        urllib.request.urlretrieve(url, dst)
        if key == "esc50":
            with zipfile.ZipFile(dst) as z:
                z.extractall(dst.parent)
            dst.unlink()
    summary = dict(esc50=(P.esc50 / "meta" / "esc50.csv").exists(),
                   weights=sorted(str(p.relative_to(P.weights)) for p in P.weights.rglob("*") if p.is_file()),
                   fsd50k_audio=P.fsd50k_audio.exists(), fsd50k_curated=P.fsd50k_curated.exists())
    if verify:
        ok, missing, different = 0, [], []
        for line in (P.manifests / "checksums.sha256").read_text(encoding="utf-8").splitlines():
            h, rel = line.split("  ", 1)
            p = P.data / rel
            if not p.exists():
                missing.append(rel)
            elif sha256(p) != h:
                different.append(rel)
            else:
                ok += 1
        summary["checksums"] = dict(match=ok, missing=len(missing), different=different)
        log(f"checksums: {ok} match, {len(missing)} missing, {len(different)} different")
        if missing:
            log("missing (first 5): " + ", ".join(missing[:5]))
        fail_if([f"{len(different)} files differ from the recorded checksums"] if different else [], "s1")
    write_json(P.results / "checks" / "s1_get_data.json", summary)
    return summary


# ---- s2: curated FSD50K clips -----------------------------------------------------------------------------
def fsd50k_window(x, sr, W=C.FSD50K_WINDOW_S, hop_s=0.05):
    """The loudest W-second window (50 ms hop) after trimming zeros, as used for the listening test."""
    nz = np.flatnonzero(x)
    y = x[nz[0]:nz[-1] + 1] if len(nz) else x
    n = int(W * sr)
    if len(y) <= n:
        return y
    c = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    starts = np.arange(0, len(y) - n + 1, int(hop_s * sr))
    s = int(starts[np.argmax(c[starts + n] - c[starts])])
    return y[s:s + n]


def s2_fsd50k(run):
    """Every clip in manifests/fsd50k_manifest.csv was listened to and accepted by a person (decisions
    in manifests/fsd50k_review.csv). This stage only re-cuts the accepted windows from the FSD50K audio."""
    import pandas as pd
    import soundfile as sf
    from .preprocess import read_mono
    log = run.log("s2_fsd50k")
    P = run.paths
    man = pd.read_csv(P.manifests / "fsd50k_manifest.csv", dtype=str)
    target = {r.fname: P.fsd50k_curated / r["class"] / f"{r.fname}.wav" for _, r in man.iterrows()}
    todo = {f: p for f, p in target.items() if not p.exists()}
    if todo:
        if not P.fsd50k_audio.exists():
            if any(P.prepared.glob("fsd50k_*.npz")):
                log("no FSD50K audio, but the prepared FSD50K bundles exist (cloud run): nothing to do")
                return dict(skipped="prepared bundles present")
            raise FileNotFoundError(f"{len(todo)} curated clips missing and no FSD50K audio in {P.fsd50k_audio}; "
                                    "see s1_get_data for the download.")
        for f, p in todo.items():
            x, sr = read_mono(P.fsd50k_audio / f"{f}.wav")
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(p, fsd50k_window(x, sr), sr, subtype="PCM_16")
        log(f"cut {len(todo)} clips")
    counts = man.groupby("class").size().to_dict()
    log(f"accepted clips per class: {counts}")
    fail_if([f"{c}: only {n} clips (< {C.MIN_FSD50K_CLIPS_PER_CLASS})" for c, n in counts.items()
             if n < C.MIN_FSD50K_CLIPS_PER_CLASS], "s2")
    summary = dict(clips_per_class=counts, used_per_class=int(min(counts.values())))
    write_json(P.results / "checks" / "s2_fsd50k.json", summary)
    return summary


# ---- s3: prepared bundle and data checks ----------------------------------------------------------------
def sample_rates(models):
    return sorted({C.MODELS[m]["sr"] for m in models})


def freesound_overlap(P):
    """Freesound IDs shared by ESC-50 (all 2,000 clips) and the FSD50K candidates (all reviewed clips). Both
    datasets come from Freesound, so a shared ID would put the same recording in training and in the second
    test set. Returns None when the ESC-50 metadata is not on this machine."""
    import pandas as pd
    meta = P.esc50 / "meta" / "esc50.csv"
    if not meta.exists():
        return None
    esc = set(pd.read_csv(meta, dtype=str)["src_file"])
    fsd = set(pd.read_csv(P.manifests / "fsd50k_review.csv", dtype=str)["fname"])
    return sorted(esc & fsd)


def s3_prepare(run):
    from .data import load
    from .noise import measured_snr, mix
    from .preprocess import zero_share
    log = run.log("s3_prepare")
    P = run.paths
    problems, per_w = [], {}
    for sr in sample_rates(run.models):
        for W in run.w_grid:
            for role in ("classes", "noise", "distractors", "fsd50k"):
                d = load(P, role, W, sr)
                z = np.array([zero_share(x) for x in d["X"]])
                per_w[f"{role}_W{W:g}_sr{sr}"] = dict(n=len(z), zero_share=float(z.mean()))
                if role in ("classes", "noise") and z.mean() >= C.MAX_ZERO_SHARE:
                    problems.append(f"{role} W={W} sr={sr}: zero share {z.mean():.2%}")
            log(f"prepared W={W:g} s at {sr} Hz")
    W0, sr0 = run.w_grid[0], sample_rates(run.models)[0]
    d, noise = load(P, "classes", W0, sr0), load(P, "noise", W0, sr0)
    n_expected = 40 * len(C.ESC50_TO_CLASS)
    counts = {c: int(np.sum(d["y"] == k)) for k, c in enumerate(C.CLASSES)}
    cross_fold = sum(len(set(d["fold"][d["src_file"] == s])) > 1 for s in np.unique(d["src_file"]))
    if len(d["y"]) != n_expected:
        problems.append(f"{len(d['y'])} class clips, expected {n_expected}")
    if cross_fold:
        problems.append(f"{cross_fold} source recordings appear in more than one fold (leakage)")
    rng, err = np.random.RandomState(0), 0.0
    for cat in C.NOISE:
        bank = noise["X"][noise["category"] == cat]
        for snr in C.TEST_SNR_DB:
            for x in d["X"][:: 10 if run.smoke else 1]:
                mixed, _ = mix(x, bank[rng.randint(len(bank))], snr, sr0, rng)
                err = max(err, abs(measured_snr(x, mixed.astype(np.float64) - x.astype(np.float64), sr0) - snr))
    if err >= C.MAX_SNR_ERROR_DB:
        problems.append(f"noise mixing misses the target SNR by {err:.3f} dB")
    shared = freesound_overlap(P)
    if shared:
        problems.append(f"{len(shared)} Freesound recordings are in both ESC-50 and FSD50K: {shared[:5]}")
    summary = dict(clips_per_class=counts, source_recordings_across_folds=int(cross_fold),
                   max_snr_error_db=float(err),
                   freesound_ids_in_esc50_and_fsd50k=None if shared is None else len(shared),
                   bundles=per_w, passed=not problems)
    log(f"clips per class {counts}; source recordings across folds {cross_fold}; max SNR error {err:.2e} dB")
    write_json(P.results / "checks" / "s3_prepare.json", summary)
    fail_if(problems, "s3")
    return summary


# ---- s4: sanity checks ---------------------------------------------------------------------------------
def s4_sanity(run):
    import torch
    from .data import load, split
    from .metrics import macro_f1
    from .models.cnn14 import SETTINGS, slaney_mel
    from .models.openbeats import encoder_state, read_config
    from .train import predict, release_gpu_memory, train_one
    log = run.log("s4_sanity")
    P = run.paths
    problems, out = [], {}

    # weights: right checkpoints, fully loaded, no classification head from pretraining
    sd, _ = encoder_state(P.weights)
    cfg = read_config(P.weights)
    head_keys = [k for k in sd if any(s in k for s in ("predictor", "classifier", "fc_audioset", "head"))]
    out["openbeats"] = dict(is_pretraining=bool(cfg["encoder_conf"].get("is_pretraining")), head_keys=len(head_keys))
    if not out["openbeats"]["is_pretraining"] or head_keys:
        problems.append("OpenBEATs checkpoint is not a pure pretraining checkpoint")
    for sr, s in SETTINGS.items():
        ck = torch.load(P.weights / s["file"], map_location="cpu", weights_only=False)
        melW = ck.get("model", ck)["logmel_extractor.melW"].numpy()
        ref = slaney_mel(sr, s["window_size"], s["mel_bins"], s["fmin"], s["fmax"])
        diff = float(np.abs(melW - ref).max() / np.abs(ref).max())
        out[f"cnn14_{sr}_mel_difference"] = diff
        if diff >= 1e-3:
            problems.append(f"Cnn14 {sr} Hz mel filter bank does not match the documented settings")
    log(f"weights: {out}")

    # training code (model A, round 1)
    d, noise = load(P, "classes", 1.0), load(P, "noise", 1.0)
    train_folds, (Xt, yt), (Xv, yv), (Xu, yu) = split(d, 1)
    n_cls = len(C.CLASSES)
    chance = 1 / len(np.unique(yu))
    q = lambda *a: None
    idx = np.concatenate([np.flatnonzero(yt == k)[:3] for k in np.unique(yt)])[:16]
    m, hist = train_one("A", P.weights, Xt[idx], yt[idx], Xt[idx], yt[idx], None, train_folds, seed=0,
                        lr=C.W_SELECTION_LR, n_classes=n_cls, max_epochs=200, patience=200, augment=False, log=q)
    out["overfit_16_clips_accuracy"] = float(np.mean(predict(m, Xt[idx]).argmax(1) == yt[idx]))
    del m; release_gpu_memory()
    if out["overfit_16_clips_accuracy"] < 1.0:
        problems.append("model cannot memorise 16 clips")
    if not run.smoke:
        Xs, ys = Xt, np.random.RandomState(123).permutation(yt)
        m, _ = train_one("A", P.weights, Xs, ys, Xv, yv, noise, train_folds, 0, C.W_SELECTION_LR, n_cls, log=q)
        out["shuffled_label_f1"] = macro_f1(yu, predict(m, Xu).argmax(1))
        del m; release_gpu_memory()
        lo, hi = (r * chance for r in C.SHUFFLED_LABEL_F1_RANGE)
        if not lo <= out["shuffled_label_f1"] <= hi:
            problems.append(f"shuffled labels still give macro-F1 {out['shuffled_label_f1']:.3f} (leak?)")
        f = []
        for _ in range(2):
            m, _ = train_one("A", P.weights, Xt, yt, Xv, yv, noise, train_folds, 7, C.W_SELECTION_LR, n_cls, log=q)
            f.append(macro_f1(yu, predict(m, Xu).argmax(1)))
            del m; release_gpu_memory()
        out["same_seed_twice_f1"] = f
        if abs(f[0] - f[1]) > C.MAX_REPEAT_DIFF:
            problems.append(f"same seed twice differs by {abs(f[0] - f[1]) * 100:.2f} points")
    out["passed"] = not problems
    log(f"training checks: {out}")
    write_json(P.results / "checks" / "s4_sanity.json", out)
    fail_if(problems, "s4")
    return out


# ---- s5: tuning ------------------------------------------------------------------------------------------
def _val_f1(run, code, W, lr, round_):
    from .data import load, split
    from .train import release_gpu_memory, train_one
    sr = C.MODELS[code]["sr"]
    d, noise = load(run.paths, "classes", W, sr), load(run.paths, "noise", W, sr)
    train_folds, (Xt, yt), (Xv, yv), _ = split(d, round_)
    Xt, yt = run.subset(Xt, yt)
    m, hist = train_one(code, run.paths.weights, Xt, yt, Xv, yv, noise, train_folds, seed=0, lr=lr,
                        n_classes=len(C.CLASSES), max_epochs=run.max_epochs, log=lambda *a: None)
    del m; release_gpu_memory()
    return max(h["val_f1"] for h in hist)


def next_lr(x):
    """Next step up on the 1-3-10 learning-rate ladder: 1e-3 -> 3e-3 -> 1e-2."""
    k = np.floor(np.log10(x) + 1e-9)
    return float(f"{(3 if x / 10 ** k < 2 else 10) * 10 ** k:.0e}")


def s5_tune(run):
    """Per round, using only that round's validation fold: first W (model A at a fixed learning rate;
    smallest W within 2 points of the best), then the learning rate of every neural model at that W.
    If a model's best learning rate is the largest one tried, the grid is extended upwards for that model
    and round (at most LR_MAX_EXTENSIONS steps), so no choice is left at the edge of the grid.
    Test folds are never looked at. Results are saved after every step, so the stage can be resumed."""
    log = run.log("s5_tune")
    path = run.paths.results / "tuning.json"
    tuning = read_json(path) or {}
    for r in run.rounds:
        t = tuning.setdefault(f"round{r}", {})
        w = t.setdefault("W", {"grid": {}})
        for W in run.w_grid:
            if f"{W:g}" not in w["grid"]:
                w["grid"][f"{W:g}"] = _val_f1(run, C.W_SELECTION_MODEL, W, C.W_SELECTION_LR, r)
                log(f"round {r} W={W:g}: val F1 {w['grid'][f'{W:g}']:.3f}")
                write_json(path, tuning)
        best = max(w["grid"].values())
        w["chosen"] = min(float(k) for k, v in w["grid"].items() if v >= best - C.MIN_DIFFERENCE)
        for code in [m for m in run.models if m in C.NEURAL_MODELS]:
            lr = t.setdefault("lr", {}).setdefault(code, {"grid": {}})

            def tune(x):
                if f"{x:g}" not in lr["grid"]:
                    lr["grid"][f"{x:g}"] = _val_f1(run, code, w["chosen"], x, r)
                    log(f"round {r} {code} lr={x:g}: val F1 {lr['grid'][f'{x:g}']:.3f}")
                    write_json(path, tuning)

            for x in run.lr_grid:
                tune(x)
            best = lambda: float(max(lr["grid"], key=lr["grid"].get))
            # best value at the top of the grid: keep going up (1e-3 -> 3e-3 -> 1e-2 ...) until it is not
            for _ in range(0 if len(run.lr_grid) < 2 else C.LR_MAX_EXTENSIONS):
                top = max(float(k) for k in lr["grid"])
                if best() != top:
                    break
                tune(next_lr(top))
            lr["chosen"] = best()
            tried = [float(k) for k in lr["grid"]]
            edge = lr["chosen"] in (min(tried), max(tried)) and len(tried) > 1
            lr["at_grid_edge"] = bool(edge)
            if edge:    # still at the edge after the extensions: the best value may lie outside the grid
                log(f"WARNING round {r} {code}: chosen lr={lr['chosen']:g} is at the edge of the grid")
        log(f"round {r}: W={w['chosen']:g}, lr " + ", ".join(f"{k}={v['chosen']:g}" for k, v in t.get("lr", {}).items()))
        write_json(path, tuning)
    return tuning


def merge_results(src, dst):
    """Bring finished work from another results folder (an earlier Kaggle/Colab session, or a cloud
    results folder downloaded to the laptop) into dst. A prediction file is copied when dst has no
    file for that run under the same protocol; per round, the W choice and each model's learning-rate
    grid are taken from whichever folder has tried more grid values."""
    import shutil
    from . import predictions as PR
    src, dst = Path(src), Path(dst)
    (dst / "predictions").mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in sorted((src / "predictions").glob("*.npz")):
        target = dst / "predictions" / f.name
        mine_p, theirs_p = PR.protocol_of(target), PR.protocol_of(f)
        if not PR.is_finite(f):                                 # holds NaN: never spread it
            continue
        if mine_p is None or mine_p < theirs_p or (mine_p == theirs_p and not PR.is_finite(target)):
            shutil.copy2(f, target)
            copied += 1
    mine, theirs = read_json(dst / "tuning.json") or {}, read_json(src / "tuning.json") or {}
    n_grid = lambda e: len((e or {}).get("grid", {}))
    for rnd, t in theirs.items():
        m = mine.setdefault(rnd, {})
        if n_grid(t.get("W")) > n_grid(m.get("W")):
            m["W"] = t["W"]
        for code, e in t.get("lr", {}).items():
            if n_grid(e) > n_grid(m.get("lr", {}).get(code)):
                m.setdefault("lr", {})[code] = e
    if mine:
        write_json(dst / "tuning.json", mine)
    return copied


# ---- s6: training ----------------------------------------------------------------------------------------
PROTOCOL = "v2: per-round tuning on the validation fold, six classes incl. other, learning rates up to 1e-3"


def noisy_test_sets(X_test, noise, test_fold, sr):
    """{(noise category, snr): X}; noise clips come from the TEST fold, so they were never trained on."""
    from .noise import mix
    out = {}
    for cat in C.NOISE:
        bank = noise["X"][(noise["category"] == cat) & (noise["fold"] == test_fold)]
        for snr in C.TEST_SNR_DB:
            rng = np.random.RandomState(snr + C.NOISE.index(cat) * 100)
            out[(cat, snr)] = np.stack([mix(x, bank[rng.randint(len(bank))], snr, sr, rng)[0] for x in X_test])
    return out


def environment():
    """What produced a run: library versions, GPU and a hash of the code in src/, stored in every new
    prediction file so a result can be traced to its code even where there is no git (Kaggle, Colab)."""
    import platform
    import torch
    src = Path(__file__).parent
    code = hashlib.sha256(b"".join(f.read_bytes() for f in sorted(src.rglob("*.py")))).hexdigest()[:16]
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, code_sha256=code)


def s6_train(run):
    from . import predictions as PR
    from .data import load, split
    from .metrics import macro_f1
    from .models.logmel_lr import fit_E, logmel_features
    from .train import predict, release_gpu_memory, train_one
    log = run.log("s6_train")
    P = run.paths
    tuning = read_json(P.results / "tuning.json")
    if not tuning:
        raise FileNotFoundError("results/tuning.json is missing: run s5_tune first")
    # say up front how much work there is, so a stale code copy (old PROTOCOL) shows at once, not hours later
    runs = [(m, r, s) for m in run.models for r in run.rounds for s in (run.seeds[:1] if m == "E" else run.seeds)]
    todo = sum(not PR.is_done(PR.path(P, m, r, s), PROTOCOL) for m, r, s in runs)
    env = environment()
    log(f"protocol {PROTOCOL!r} (code in {Path(__file__).parent}): {todo} of {len(runs)} runs to train, "
        f"{len(runs) - todo} already done under this protocol")
    log(f"environment: {env}")
    for code in run.models:
        sr = C.MODELS[code]["sr"]
        for r in run.rounds:
            t = tuning[f"round{r}"]
            W = t["W"]["chosen"]
            lr = None if code == "E" else t["lr"][code]["chosen"]
            seeds = run.seeds[:1] if code == "E" else run.seeds     # E is deterministic
            todo = [s for s in seeds if not PR.is_done(PR.path(P, code, r, s), PROTOCOL)]
            if not todo:
                continue
            d, noise = load(P, "classes", W, sr), load(P, "noise", W, sr)
            dis, fsd = load(P, "distractors", W, sr), load(P, "fsd50k", W, sr)
            train_folds, (Xt, yt), (Xv, yv), (Xu, yu) = split(d, r)
            Xt, yt = run.subset(Xt, yt)
            noisy = noisy_test_sets(Xu, noise, r, sr)
            for seed in todo:
                t0 = time.time()
                if code == "E":
                    model, info = fit_E(logmel_features(Xt), yt, logmel_features(Xv), yv, seed)
                    prob = lambda X: model.predict_proba(logmel_features(X))
                    info["W"] = W
                else:
                    model, hist = train_one(code, P.weights, Xt, yt, Xv, yv, noise, train_folds, seed, lr,
                                            len(C.CLASSES), max_epochs=run.max_epochs, log=log)
                    prob = lambda X: predict(model, X)
                    info = dict(W=W, lr=lr, epochs=len(hist), val_f1=max(h["val_f1"] for h in hist))
                info["environment"] = env
                p_test = prob(Xu)
                PR.save(PR.path(P, code, r, seed), classes=C.CLASSES, protocol=PROTOCOL, info=info,
                        test_y=yu, test_file=d["filename"][d["fold"] == r], test_prob=p_test,
                        noise_prob={k: prob(X) for k, X in noisy.items()},
                        fsd50k_y=fsd["y"], fsd50k_file=fsd["filename"], fsd50k_prob=prob(fsd["X"]),
                        distractor_file=dis["filename"], distractor_category=dis["category"],
                        distractor_prob=prob(dis["X"]))
                log(f"{code} round {r} seed {seed}: test macro-F1 {macro_f1(yu, p_test.argmax(1)):.3f} "
                    f"({time.time() - t0:.0f} s)")
                del model
                release_gpu_memory()


def reproduce_check(paths, code="C", round_=1, seed=0):
    """Retrains one saved run from scratch, with s6 itself and the W and learning rate from the repository's
    results/tuning.json, and compares every probability with the saved prediction file. Bit-identical
    output shows that training, not only the evaluation, reproduces. Needs the prepared bundles and weights
    and a GPU (a few minutes for one run). Writes to a separate folder; results/ is never touched."""
    import shutil
    from . import predictions as PR
    ref = paths.root / "results" / "predictions" / f"{code}_r{round_}_s{seed}.npz"
    if not ref.exists():
        raise FileNotFoundError(f"{ref} is missing")
    work = paths.results.parent / "results_repro"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    shutil.copy(paths.root / "results" / "tuning.json", work / "tuning.json")
    run = Run(paths=C.Paths(**{**paths.__dict__, "results": work}), models=[code], rounds=[round_], seeds=[seed])
    s6_train(run)
    new = PR.path(run.paths, code, round_, seed)
    with np.load(ref, allow_pickle=True) as a, np.load(new, allow_pickle=True) as b:
        keys = [k for k in a.files if "_prob" in k]
        diff = {k: float(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max()) for k in keys}
        same_class = {k: float(np.mean(a[k].argmax(-1) == b[k].argmax(-1))) for k in keys}
        info_a, info_b = json.loads(str(a["info"])), json.loads(str(b["info"]))
        out = dict(run=f"{code}_r{round_}_s{seed}", bit_identical=all(np.array_equal(a[k], b[k]) for k in keys),
                   max_abs_difference=max(diff.values()), same_predicted_class=min(same_class.values()),
                   epochs_saved=info_a.get("epochs"), epochs_now=info_b.get("epochs"),
                   val_f1_saved=info_a.get("val_f1"), val_f1_now=info_b.get("val_f1"),
                   environment_saved=info_a.get("environment"), environment_now=info_b.get("environment"),
                   per_array_max_abs_difference=diff)
    write_json(work / "reproduce_check.json", out)
    print(f"{out['run']}: bit-identical {out['bit_identical']}, largest probability difference "
          f"{out['max_abs_difference']:.2e}, same predicted class for {out['same_predicted_class']:.1%} of clips, "
          f"epochs {out['epochs_saved']} -> {out['epochs_now']}")
    return out


# ---- s7: evaluation ---------------------------------------------------------------------------------------
def s7_evaluate(run, measure_cost=False):
    from . import predictions as PR
    from .evaluate import evaluate_all
    from .evaluate import measure_cost as measure
    log = run.log("s7_evaluate")
    P = run.paths
    preds = PR.load_all(P, run.models)
    if not preds:
        raise FileNotFoundError(f"no complete prediction sets in {P.predictions}")
    log("models with predictions: " + ", ".join(f"{m} ({len(p.seeds)} seeds)" for m, p in preds.items()))
    evaluation, curves = evaluate_all(preds, log=log)
    write_json(P.results / "evaluation.json", evaluation)
    write_json(P.results / "curves.json", curves)
    if measure_cost or not (P.results / "cost.json").exists():
        if P.weights.exists():
            Ws = [v["W"] for p in preds.values() for v in p.info.values() if "W" in v]
            W = max(set(Ws), key=Ws.count) if Ws else 1.0
            write_json(P.results / "cost.json", measure(P, W, list(preds), len(C.CLASSES)))
        else:
            log("no weights found: cost not measured")
    return evaluation


# ---- s8: selection ------------------------------------------------------------------------------------------
def s8_select(run):
    from . import predictions as PR
    from .selection import select
    log = run.log("s8_select")
    P = run.paths
    evaluation = read_json(P.results / "evaluation.json")
    sel = select(evaluation, PR.load_all(P, run.models), read_json(P.results / "cost.json"))
    write_json(P.results / "selection.json", sel)
    log(f"selected model: {sel['selected']} (highest macro-F1: {sel['best_macro_f1']})")
    if "stability" in sel:
        st = sel["stability"]
        log(f"selection share over {st['n_samples']} bootstrap samples: "
            + ", ".join(f"{m} {v:.0%}" for m, v in st["selection_share"].items())
            + f"; firm: {sel['firm']}; winner per seed: {', '.join(st['winner_per_seed'])}")
    return sel


# ---- s9: report ------------------------------------------------------------------------------------------------
def s9_report(run):
    from .report import build
    log = run.log("s9_report")
    P = run.paths
    figs = build(read_json(P.results / "evaluation.json"), read_json(P.results / "curves.json"),
                 read_json(P.results / "selection.json"), read_json(P.results / "cost.json"),
                 read_json(P.results / "tuning.json"), P.results)
    log(f"wrote {P.results / 'RESULTS.md'} and {len([f for f in figs.values() if f])} figures")
    return P.results / "RESULTS.md"
