"""Load ESC-50 and the curated FSD50K clips, preprocess them once, and store them as a "prepared" bundle.

Roles:
  classes      ESC-50 clips of the six classes (train / validation / test, by official fold)
  noise        ESC-50 noise clips used for augmentation (seen) and noisy tests (seen + unseen)
  distractors  ESC-50 everyday sounds never used in training (false-alarm test)
  fsd50k       curated FSD50K clips of the five original classes (cross-dataset test)

A prepared file (data/prepared/<role>_W<W>_sr<sr>.npz) holds waveforms plus labels, so training on a
cloud GPU needs only these files and the pretrained weights, not the raw audio.
"""
import numpy as np
import pandas as pd

from . import config as C
from .preprocess import preprocess, read_mono


def esc50_meta(paths):
    m = pd.read_csv(paths.esc50 / "meta" / "esc50.csv")
    m["label"] = m.category.map(C.ESC50_TO_CLASS)
    return m


def select(meta, role):
    if role == "classes":
        return meta[meta.label.notna()].reset_index(drop=True)
    if role == "noise":
        return meta[meta.category.isin(C.NOISE)].reset_index(drop=True)
    if role == "distractors":
        return meta[meta.category.isin(C.DISTRACTORS)].reset_index(drop=True)
    raise ValueError(role)


def prepared_path(paths, role, W, sr=C.SR):
    return paths.prepared / f"{role}_W{W:g}_sr{sr}.npz"


def fsd50k_manifest(paths):
    """Curated FSD50K windows of the risk/background classes, balanced to the smallest class."""
    man = pd.read_csv(paths.manifests / "fsd50k_manifest.csv", dtype=str)
    man = man[man["class"].isin(C.CLASSES)].sort_values(["class", "fname"])
    n = man.groupby("class").size().min()
    rng = np.random.RandomState(0)
    return pd.concat([g.iloc[rng.permutation(len(g))[:n]] for _, g in man.groupby("class")]).reset_index(drop=True)


def build_prepared(paths, role, W, sr=C.SR, overwrite=False):
    p = prepared_path(paths, role, W, sr)
    if p.exists() and not overwrite:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    if role == "fsd50k":
        d = fsd50k_manifest(paths)
        files = [paths.fsd50k_curated / r["class"] / f"{r.fname}.wav" for _, r in d.iterrows()]
        X = np.stack([preprocess(*read_mono(f), W, sr) for f in files])
        y = d["class"].map(C.CLASSES.index).values
        np.savez_compressed(p, X=X, y=y, filename=np.array([f.name for f in files]),
                            category=d["class"].values, fold=np.zeros(len(d), int),
                            src_file=d.fname.values)
        return p
    d = select(esc50_meta(paths), role)
    X = np.stack([preprocess(*read_mono(paths.esc50 / "audio" / f), W, sr) for f in d.filename])
    y = d.label.map(lambda c: C.CLASSES.index(c) if isinstance(c, str) else -1).astype(int).values
    np.savez_compressed(p, X=X, y=y, fold=d.fold.values, filename=d.filename.values,
                        category=d.category.values, src_file=d.src_file.astype(str).values)
    return p


def load(paths, role, W, sr=C.SR):
    """Load a prepared bundle; builds it from raw audio if it does not exist yet."""
    p = prepared_path(paths, role, W, sr)
    if not p.exists():
        build_prepared(paths, role, W, sr)
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def split(d, round_):
    """(train folds, (X, y) train, (X, y) validation, (X, y) test) for one cross-validation round."""
    train, val, test = C.fold_split(round_)
    mt, mv, mu = np.isin(d["fold"], train), d["fold"] == val, d["fold"] == test
    return train, (d["X"][mt], d["y"][mt]), (d["X"][mv], d["y"][mv]), (d["X"][mu], d["y"][mu])
