"""Training one neural model for one round and one seed, and predicting with it.

AdamW (head learning rate 10x the encoder's), at most 30 epochs, early stopping on validation macro-F1
(patience 5), class-weighted soft cross-entropy (soft because of mixup), augmentation from augment.py.
The weights with the best validation macro-F1 are restored before testing.
Works on any CUDA GPU (mixed precision) or, slowly, on CPU.
"""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .augment import augment_waveforms, specaugment, training_noise_bank
from .metrics import macro_f1
from .models import Classifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def class_weights(y, n_classes):
    c = np.bincount(y, minlength=n_classes).astype(np.float32)
    return torch.tensor(len(y) / (n_classes * np.maximum(c, 1)), device=DEVICE)


@torch.no_grad()
def predict(model, X, batch=32):
    """Class probabilities (n, n_classes) for waveforms X (n, samples).
    Runs in float16 on a GPU; a clip whose float16 output is not finite (an overflow, seen once with
    Cnn14 at 32 kHz) is recomputed in float32, so the other clips keep exactly the same numbers."""
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        w = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).to(DEVICE)
        spec = model.features(w.float())
        with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            p = torch.softmax(model(spec).float(), dim=-1)
        bad = ~torch.isfinite(p).all(-1)
        if bad.any():
            p[bad] = torch.softmax(model(spec[bad].float()).float(), dim=-1)
        out.append(p.cpu().numpy())
    out = np.concatenate(out)
    if not np.isfinite(out).all():
        raise FloatingPointError(f"{int((~np.isfinite(out).all(-1)).sum())} clips give non-finite "
                                 "probabilities even in float32")
    return out


def train_one(code, weights_dir, X_train, y_train, X_val, y_val, noise, train_folds, seed, lr, n_classes,
              max_epochs=C.MAX_EPOCHS, patience=C.PATIENCE, augment=True, log=print):
    """Returns (model with the best validation weights, history)."""
    set_seed(seed)
    rng = np.random.RandomState(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Classifier(code, weights_dir, n_classes).to(DEVICE)
    groups = [{"params": list(model.head.parameters()), "lr": lr * C.HEAD_LR_FACTOR}]
    encoder = [p for p in model.backbone.parameters() if p.requires_grad]
    if encoder:
        groups.append({"params": encoder, "lr": lr})
    opt = torch.optim.AdamW(groups, weight_decay=C.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    w_class = class_weights(y_train, n_classes)
    bank = training_noise_bank(noise, train_folds) if (augment and noise is not None) else np.zeros((0, 1))
    best, best_state, history, stale = -1.0, None, [], 0
    for ep in range(max_epochs):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(X_train))
        losses = []
        for i in range(0, len(order), C.BATCH_SIZE):
            b = order[i:i + C.BATCH_SIZE]
            if augment:
                xb, tb = augment_waveforms(X_train[b], y_train[b], bank, rng, n_classes, model.sr)
            else:
                xb, tb = X_train[b], np.eye(n_classes, dtype=np.float32)[y_train[b]]
            w = torch.from_numpy(xb).to(DEVICE)
            t = torch.from_numpy(tb).to(DEVICE)
            with torch.no_grad():
                spec = model.features(w)             # fp32: STFT power can overflow fp16
            if augment:
                spec = specaugment(spec, gen)
            with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                logit = model(spec).float()
            loss = -(t * F.log_softmax(logit, -1) * w_class).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            losses.append(loss.item())
        f1v = macro_f1(y_val, predict(model, X_val).argmax(1))
        history.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), val_f1=f1v, seconds=time.time() - t0))
        log(f"  [{code} seed={seed} lr={lr:g}] epoch {ep + 1:2d} loss {np.mean(losses):.3f} "
            f"val F1 {f1v:.3f} ({time.time() - t0:.0f} s)")
        if f1v > best:
            best, stale = f1v, 0
            src = model.head if model.frozen else model
            best_state = {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    (model.head if model.frozen else model).load_state_dict(best_state)
    return model, history


def release_gpu_memory():
    """Call after `del model`."""
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
