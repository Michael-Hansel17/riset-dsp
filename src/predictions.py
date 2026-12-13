"""Per-clip predictions: one file per training run, results/predictions/<model>_r<round>_s<seed>.npz.

Every file stores class probabilities for all test conditions at once, so every metric can be computed
later without retraining:
  test_prob               ESC-50 test fold of that round (clean)
  noise_prob__<noise>__<snr>   the same clips with noise mixed in
  fsd50k_prob             all curated FSD50K clips
  distractor_prob         all distractor clips
plus the labels, file names, the class list, the settings used (info) and a protocol tag.
"""
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import config as C

NAME = re.compile(r"^(?P<model>[A-Z0-9]+)_r(?P<round>\d)_s(?P<seed>\d)$")


def path(paths, model, round_, seed):
    return paths.predictions / f"{model}_r{round_}_s{seed}.npz"


def protocol_of(file):
    """Protocol tag stored in a prediction file, or None if the file does not exist."""
    if not file.exists():
        return None
    with np.load(file, allow_pickle=True) as z:
        return str(z["protocol"])


def protocol_version(protocol):
    """Numeric version of a protocol tag such as 'v2: ...' (so v10 sorts after v2); -1 if it has none."""
    m = re.match(r"v(\d+)", str(protocol))
    return int(m.group(1)) if m else -1


def is_finite(file):
    """True if every probability in the file is finite. Files written before predict() had its float32
    fallback can hold a NaN row, which argmax would silently turn into class 0 (a risk class)."""
    with np.load(file, allow_pickle=True) as z:
        return all(np.isfinite(z[k]).all() for k in z.files if "_prob" in k)


def is_done(file, protocol):
    """A run counts as finished only if its file was written under the current protocol and holds only
    finite probabilities, so files from an older protocol or with NaN are retrained (and overwritten)."""
    return protocol_of(file) == protocol and is_finite(file)


def save(file, *, classes, protocol, info, test_y, test_file, test_prob, noise_prob, fsd50k_y, fsd50k_file,
         fsd50k_prob, distractor_file, distractor_category, distractor_prob):
    out = dict(classes=np.array(classes), protocol=np.array(protocol), info=np.array(json.dumps(info)),
               test_y=test_y, test_file=test_file, test_prob=test_prob.astype(np.float32),
               fsd50k_y=fsd50k_y, fsd50k_file=fsd50k_file, fsd50k_prob=fsd50k_prob.astype(np.float32),
               distractor_file=distractor_file, distractor_category=distractor_category,
               distractor_prob=distractor_prob.astype(np.float32))
    for (cat, snr), p in noise_prob.items():
        out[f"noise_prob__{cat}__{snr}"] = p.astype(np.float32)
    bad = [k for k, v in out.items() if "_prob" in k and not np.isfinite(v).all()]
    if bad:     # a NaN row would silently count as class 0 (a risk class) under argmax
        raise FloatingPointError(f"non-finite probabilities in {', '.join(bad)}: {file.name} not saved")
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, **out)


@dataclass
class ModelPredictions:
    """All rounds of one model, test clips in round order 1..5. Probabilities are float64.
    test: (seeds, n, classes); noise[(cat, snr)]: (seeds, n, classes)
    fsd50k: (seeds, rounds, m, classes); distractor: (seeds, rounds, d, classes)"""
    model: str
    classes: list
    seeds: list
    protocol: str
    y: np.ndarray
    fold: np.ndarray
    file: np.ndarray
    test: np.ndarray
    noise: dict
    fsd50k_y: np.ndarray
    fsd50k: np.ndarray
    distractor_category: np.ndarray
    distractor: np.ndarray
    info: dict = field(default_factory=dict)

    def pred(self, prob):
        return prob.argmax(-1)


def load_all(paths, models=None):
    """{model: ModelPredictions}, using only seeds that are complete in every round under one protocol."""
    files = defaultdict(dict)                          # (model, protocol, seed) -> {round: file}
    for f in sorted(paths.predictions.glob("*.npz")):
        m = NAME.match(f.stem)
        if m and (not models or m["model"] in models):
            files[(m["model"], protocol_of(f), int(m["seed"]))][int(m["round"])] = f
    out = {}
    for model in sorted({k[0] for k in files}):
        complete = {(p, s) for (mm, p, s), per in files.items() if mm == model and sorted(per) == C.FOLDS}
        if not complete:
            continue
        # never mix protocols: use the newest protocol that has at least one complete seed
        protocol = max((p for p, _ in complete), key=protocol_version)
        seeds = sorted(s for p, s in complete if p == protocol)
        files_of = {s: files[(model, protocol, s)] for s in seeds}
        runs = {s: [np.load(files_of[s][r], allow_pickle=True) for r in C.FOLDS] for s in seeds}
        broken = [files_of[s][r].name for s in seeds for r in C.FOLDS if not is_finite(files_of[s][r])]
        if broken:  # a NaN row would silently count as class 0 (a risk class) under argmax
            raise FloatingPointError("non-finite probabilities in " + ", ".join(broken)
                                     + ": delete these files and train those runs again")
        z0 = runs[seeds[0]]
        noise_keys = sorted(k for k in z0[0].files if k.startswith("noise_prob__"))
        cat = lambda key: np.stack([np.concatenate([z[key] for z in runs[s]]).astype(np.float64) for s in seeds])
        noise = {}
        for k in noise_keys:
            _, c, snr = k.split("__")
            noise[(c, int(snr))] = cat(k)
        out[model] = ModelPredictions(
            model=model, classes=[str(c) for c in z0[0]["classes"]], seeds=seeds,
            protocol=str(z0[0]["protocol"]),
            y=np.concatenate([z["test_y"] for z in z0]).astype(int),
            fold=np.concatenate([np.full(len(z["test_y"]), r) for r, z in zip(C.FOLDS, z0)]),
            file=np.concatenate([z["test_file"] for z in z0]).astype(str),
            test=cat("test_prob"), noise=noise,
            fsd50k_y=z0[0]["fsd50k_y"].astype(int),
            fsd50k=np.stack([np.stack([z["fsd50k_prob"] for z in runs[s]]) for s in seeds]).astype(np.float64),
            distractor_category=z0[0]["distractor_category"].astype(str),
            distractor=np.stack([np.stack([z["distractor_prob"] for z in runs[s]]) for s in seeds]).astype(np.float64),
            info={(r, s): json.loads(str(runs[s][i]["info"])) for s in seeds for i, r in enumerate(C.FOLDS)})
    return out
