"""Every metric of the study, computed from saved predictions only (no training, CPU, about a minute).

Per model:
  clean        macro-F1 with clip-bootstrap 95% CI, per-fold scores, per-class recall, confusion matrix,
               false-alarm rate (non-risk clips that raise an alarm) and miss rate (risk clips that do not)
  noise        macro-F1 per SNR for seen (rain, wind) and unseen (washing machine, vacuum) noise; RQ3
  fsd50k       macro-F1 on the second dataset and its difference from ESC-50; RQ4
  distractors  share of never-seen everyday sounds that raise an alarm
  auroc, map   threshold-free metrics; calibration (ECE)
  threshold    EXPLORATORY: alarm only if confidence >= tau, tau chosen by cross-fitting on other folds
Between models: the proposed model against every other model (RQ1, RQ2), with three kinds of interval.
"""
import io
import time

import numpy as np
from sklearn.metrics import average_precision_score

from . import config as C
from . import stats as S
from .metrics import (class_labels, confusion, ece, f1_batch, false_alarm_and_miss, is_alarm, macro_f1,
                      recall_per_class, risk_score)


def _chunks(y, P, idx, labels):
    return np.concatenate([f1_batch(y, P, idx[i:i + 500], labels) for i in range(0, len(idx), 500)])


# ---- clean ESC-50 ------------------------------------------------------------------------------
def clean(mp):
    y, fold = mp.y, mp.fold
    P = mp.test.argmax(-1)
    per_fold = [float(np.mean([macro_f1(y[fold == r], p[fold == r]) for p in P])) for r in C.FOLDS]
    point, lo, hi = S.bootstrap_f1(y, P, C.CI_LEVEL)
    ys, ps = np.tile(y, len(P)), P.reshape(-1)
    fa, miss = false_alarm_and_miss(ys, ps, mp.classes)
    seed_f1 = [macro_f1(y, p) for p in P]
    return dict(macro_f1=point, ci95=[lo, hi], per_fold=per_fold, seed_range=[min(seed_f1), max(seed_f1)],
                recall=recall_per_class(ys, ps, mp.classes),
                confusion=confusion(ys, ps, len(mp.classes)).tolist(),
                false_alarm_rate=fa, miss_rate=miss, risk_recall=1 - miss)


# ---- noise (RQ3) ---------------------------------------------------------------------------------
def noise(mp, clean_f1):
    out = {}
    for group, cats in [("seen", C.NOISE_SEEN), ("unseen", C.NOISE_UNSEEN)]:
        out[group] = {}
        for snr in C.TEST_SNR_DB:
            f = np.mean([macro_f1(mp.y, p) for c in cats for p in mp.noise[(c, snr)].argmax(-1)])
            out[group][str(snr)] = dict(macro_f1=float(f), drop=float(clean_f1 - f))
    return out


def rq3_seen_vs_unseen(mp, seed=0):
    """F1(seen) - F1(unseen), averaged over 4 SNRs x 2 noise types per group; paired clip bootstrap."""
    y = mp.y
    labels = class_labels(y)
    idx = np.random.RandomState(seed).randint(0, len(y), (C.N_BOOTSTRAP, len(y)))

    def mean_f1(cats, idx=None):
        vals = []
        for c in cats:
            for snr in C.TEST_SNR_DB:
                P = mp.noise[(c, snr)].argmax(-1)
                vals.append(np.mean([macro_f1(y, p) for p in P]) if idx is None else _chunks(y, P, idx, labels))
        return np.mean(vals, axis=0)

    a, b = mean_f1(C.NOISE_SEEN), mean_f1(C.NOISE_UNSEEN)
    v = mean_f1(C.NOISE_SEEN, idx) - mean_f1(C.NOISE_UNSEEN, idx)
    return dict(seen=float(a), unseen=float(b), seen_minus_unseen=float(a - b), ci95=S.interval(v, C.CI_LEVEL))


# ---- FSD50K (RQ4) ----------------------------------------------------------------------------------
def fsd50k(mp, clean_f1, seed=0):
    """One prediction per (seed, round model) for every FSD50K clip. Two different clip sets, so the
    two bootstraps are independent."""
    yf = mp.fsd50k_y
    Pe = mp.test.argmax(-1)
    Pf = mp.fsd50k.argmax(-1).reshape(-1, len(yf))
    f1 = float(np.mean([macro_f1(yf, p) for p in Pf]))
    rng = np.random.RandomState(seed)
    ie = rng.randint(0, len(mp.y), (C.N_BOOTSTRAP, len(mp.y)))
    i_f = rng.randint(0, len(yf), (C.N_BOOTSTRAP, len(yf)))
    ve = _chunks(mp.y, Pe, ie, class_labels(mp.y))
    vf = _chunks(yf, Pf, i_f, class_labels(yf))
    # alarm view: only risk vs not-risk matters, so a harmless clip called `other` instead of `background`
    # is not an error here (FSD50K has no `other` class, and some accepted background clips are coughs)
    risk = is_alarm(yf, mp.classes)
    a = is_alarm(Pf, mp.classes).mean(0)                 # per clip: share of runs that raise an alarm
    rec_b = (a[i_f] * risk[i_f]).sum(1) / np.maximum(risk[i_f].sum(1), 1)
    fa_b = (a[i_f] * ~risk[i_f]).sum(1) / np.maximum((~risk[i_f]).sum(1), 1)
    alarm = dict(risk_recall=float(a[risk].mean()), risk_recall_ci95=S.interval(rec_b, C.CI_LEVEL),
                 false_alarm=float(a[~risk].mean()), false_alarm_ci95=S.interval(fa_b, C.CI_LEVEL),
                 n_risk=int(risk.sum()), n_harmless=int((~risk).sum()))
    return dict(macro_f1=f1, alarm=alarm, ci95=S.interval(vf, C.CI_LEVEL), n_clips=int(len(yf)),
                recall=recall_per_class(np.tile(yf, len(Pf)), Pf.reshape(-1), mp.classes),
                confusion=confusion(np.tile(yf, len(Pf)), Pf.reshape(-1), len(mp.classes)).tolist(),
                minus_esc50=f1 - clean_f1, minus_esc50_ci95=S.interval(vf - ve, C.CI_LEVEL))


# ---- distractors ------------------------------------------------------------------------------------
def distractors(mp):
    pa = mp.distractor.argmax(-1)                      # (seeds, rounds, clips)
    alarm = is_alarm(pa, mp.classes)
    cat = mp.distractor_category
    raised = pa[alarm]
    return dict(alarm_rate=float(alarm.mean()),
                per_category={c: float(alarm[:, :, cat == c].mean()) for c in C.DISTRACTORS if np.any(cat == c)},
                predicted_as={c: float(np.mean(raised == mp.classes.index(c))) for c in C.RISK_CLASSES
                              if c in mp.classes})


# ---- threshold-free metrics and calibration -------------------------------------------------------
def _pairs(s_pos, s_neg):
    """G[i, j] = 1 if positive i scores higher than negative j, 0.5 if tied."""
    return (s_pos[:, None] > s_neg[None, :]) + 0.5 * (s_pos[:, None] == s_neg[None, :])


def _bootstrap_weights(rng, n, B):
    return np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(B)]).astype(np.float64)


def auroc(mp, seed=0):
    """Risk score = 1 - P(non-risk). (a) risk vs background/other clips of ESC-50; (b) risk clips vs
    distractor clips (each distractor is scored by all five round models; all five count as negatives)."""
    y = mp.y
    risk = is_alarm(y, mp.classes)
    pos, neg = np.flatnonzero(risk), np.flatnonzero(~risk)
    Ga, Gb = [], []
    for s in range(len(mp.seeds)):
        r = risk_score(mp.test[s], mp.classes)
        Ga.append(_pairs(r[pos], r[neg]))
        ra = risk_score(mp.distractor[s], mp.classes)              # (rounds, clips)
        Gb.append(_pairs(r[pos], ra.T.reshape(-1)))
    Ga, Gb = np.mean(Ga, 0), np.mean(Gb, 0)
    n_d = mp.distractor.shape[2]
    rng = np.random.RandomState(seed)
    wp = _bootstrap_weights(rng, len(pos), C.N_BOOTSTRAP)
    wn = _bootstrap_weights(rng, len(neg), C.N_BOOTSTRAP)
    wa = np.repeat(_bootstrap_weights(rng, n_d, C.N_BOOTSTRAP), len(C.FOLDS), axis=1)
    va = np.einsum("bi,ij,bj->b", wp, Ga, wn) / (wp.sum(1) * wn.sum(1))
    vb = np.einsum("bi,ij,bj->b", wp, Gb, wa) / (wp.sum(1) * wa.sum(1))
    return dict(risk_vs_nonrisk=dict(auroc=float(Ga.mean()), ci95=S.interval(va, C.CI_LEVEL)),
                risk_vs_distractors=dict(auroc=float(Gb.mean()), ci95=S.interval(vb, C.CI_LEVEL)))


def mean_ap(mp):
    per_seed = np.array([[average_precision_score(mp.y == k, p[:, k]) for k in class_labels(mp.y)]
                         for p in mp.test])
    return dict(mAP=float(per_seed.mean()),
                per_class={mp.classes[k]: float(per_seed[:, j].mean()) for j, k in enumerate(class_labels(mp.y))})


def calibration(mp):
    per_seed = [ece(p, mp.y)[0] for p in mp.test]
    _, bins = ece(mp.test.reshape(-1, mp.test.shape[-1]), np.tile(mp.y, len(mp.test)))
    return dict(ece=float(np.mean(per_seed)), ece_seed_range=[min(per_seed), max(per_seed)], bins=bins)


# ---- exploratory rejection threshold ---------------------------------------------------------------
def _alarm_at(p, taus, classes):
    """Alarm for every tau: predicted class is a risk class AND its probability >= tau."""
    return is_alarm(p.argmax(-1), classes)[..., None] & (p.max(-1)[..., None] >= taus)


def threshold(mp, seed=0):
    """Designed after seeing the distractor result, so it is reported as exploratory. tau for test fold r
    is the largest tau whose risk detection on the OTHER folds drops at most 2 points; distractor clips are
    never used to choose tau."""
    taus = np.round(np.arange(0.0, 1.0001, C.THRESHOLD_GRID_STEP), 2)
    y, fold, cl = mp.y, mp.fold, mp.classes
    risk = is_alarm(y, cl)
    bg = cl.index(C.BACKGROUND)
    n_d = mp.distractor.shape[2]
    rows, d0, dt = [], np.zeros((len(mp.seeds), n_d)), np.zeros((len(mp.seeds), n_d))
    curve_det, curve_dis, curve_nonrisk = [], [], []
    for si in range(len(mp.seeds)):
        p, pa = mp.test[si], mp.distractor[si]
        A = _alarm_at(p, taus, cl)
        curve_det.append(A[risk].mean(0)); curve_nonrisk.append(A[~risk].mean(0))
        curve_dis.append(_alarm_at(pa, taus, cl).mean((0, 1)))
        for ri, r in enumerate(C.FOLDS):
            det = A[(fold != r) & risk].mean(0)
            tau = float(taus[np.flatnonzero(det >= det[0] - C.THRESHOLD_MAX_DETECTION_DROP).max()])
            here = fold == r
            a0 = _alarm_at(p[here], np.array([0.0]), cl)[:, 0]
            at = _alarm_at(p[here], np.array([tau]), cl)[:, 0]
            pred_tau = np.where(at, p[here].argmax(1), bg)          # rejected -> treated as background
            e0 = _alarm_at(pa[ri], np.array([0.0]), cl)[:, 0]
            et = _alarm_at(pa[ri], np.array([tau]), cl)[:, 0]
            d0[si] += e0 / len(C.FOLDS); dt[si] += et / len(C.FOLDS)
            rows.append(dict(seed=mp.seeds[si], round=r, tau=tau,
                             detection_0=float(a0[risk[here]].mean()), detection_tau=float(at[risk[here]].mean()),
                             false_alarm_0=float(a0[~risk[here]].mean()), false_alarm_tau=float(at[~risk[here]].mean()),
                             f1_0=macro_f1(y[here], p[here].argmax(1)), f1_tau=macro_f1(y[here], pred_tau),
                             distractor_0=float(e0.mean()), distractor_tau=float(et.mean())))
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("seed", "round")}
    idx = np.random.RandomState(seed).randint(0, n_d, (C.N_BOOTSTRAP, n_d))
    a, b = d0.mean(0), dt.mean(0)
    return dict(mean=mean, tau_range=[min(r["tau"] for r in rows), max(r["tau"] for r in rows)],
                distractor_drop=float(a.mean() - b.mean()),
                distractor_drop_ci95=S.interval(a[idx].mean(1) - b[idx].mean(1), C.CI_LEVEL)), \
        dict(tau=taus.tolist(), detection=np.mean(curve_det, 0).tolist(),
             false_alarm=np.mean(curve_nonrisk, 0).tolist(), distractor=np.mean(curve_dis, 0).tolist())


# ---- comparisons (RQ1, RQ2) ------------------------------------------------------------------------
def comparisons(preds, per_model):
    """The proposed model against every other model. RQ1 (vs frozen A) at 95%; RQ2 (vs the other
    backbones and the baseline) at a Bonferroni-corrected level."""
    ref = C.PROPOSED_MODEL
    if ref not in preds:
        return {}
    others = [m for m in preds if m != ref]
    rq2 = [m for m in others if m != "A"]
    mr = preds[ref]
    y, fold = mr.y, mr.fold
    Pr = mr.test.argmax(-1)
    sources = np.array([f.split("-")[1] for f in mr.file])
    Wt, n_sources = S.source_bootstrap_weights(sources)
    f1_ref_src = S.weighted_f1(y, Pr, Wt)
    n_test = np.mean([np.sum(fold == r) for r in C.FOLDS])
    ratio = n_test / (len(y) - 2 * n_test)          # 1 test fold, 1 validation fold, 3 training folds
    out = {}
    for X in others:
        mx = preds[X]
        assert (mx.file == mr.file).all(), "test clips are in a different order"
        level = C.CI_LEVEL if X == "A" else S.bonferroni(len(rq2))
        Px = mx.test.argmax(-1)
        diff, lo, hi = S.bootstrap_diff(y, Pr, Px, level)
        v_src = f1_ref_src - S.weighted_f1(y, Px, Wt)
        src_ci = S.interval(v_src, level)
        per_fold = [per_model[ref]["clean"]["per_fold"][i] - per_model[X]["clean"]["per_fold"][i]
                    for i in range(len(C.FOLDS))]
        t_mean, t_ci = S.corrected_fold_t(per_fold, ratio, level)
        out[f"{ref}-{X}"] = dict(
            question="RQ1" if X == "A" else "RQ2", level=level, difference=diff, per_fold=per_fold,
            clip_bootstrap=dict(ci=[lo, hi], decision=S.decide(diff, lo, hi)),
            source_bootstrap=dict(ci=src_ci, decision=S.decide(diff, *src_ci)),
            fold_t=dict(ci=t_ci, decision=S.decide(t_mean, *t_ci)))
    return dict(reference=ref, n_source_recordings=int(n_sources), pairs=out)


# ---- cost ---------------------------------------------------------------------------------------------
def _latency(model, w, n=50, warmup=10):
    import torch
    t = []
    with torch.no_grad():
        for i in range(n + warmup):
            if w.is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(model.features(w))
            if w.is_cuda:
                torch.cuda.synchronize()
            if i >= warmup:
                t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1000)


def measure_cost(paths, W, models, n_classes):
    """Parameters, weight size, and median latency for one W-second clip (CPU and, if present, GPU)."""
    import torch
    from .models import Classifier
    from .models.logmel_lr import n_parameters
    out = {}
    for code in models:
        if code not in C.NEURAL_MODELS:
            out[code] = dict(parameters=n_parameters(n_classes), trained_parameters=n_parameters(n_classes))
            continue
        m = Classifier(code, paths.weights, n_classes).eval()
        n_total = sum(p.numel() for p in m.parameters())
        buf = io.BytesIO(); torch.save(m.state_dict(), buf)
        w = torch.randn(1, int(W * m.sr)) * 0.1
        out[code] = dict(parameters=n_total,
                         trained_parameters=sum(p.numel() for p in m.head.parameters()) if m.frozen else n_total,
                         size_mb=buf.tell() / 2 ** 20, cpu_ms=_latency(m, w),
                         gpu_ms=_latency(m.cuda(), w.cuda()) if torch.cuda.is_available() else None)
        del m
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return dict(W=W, gpu=gpu, models=out)


# ---- everything -------------------------------------------------------------------------------------
def evaluate_all(preds, log=print):
    per_model, curves = {}, {"threshold": {}, "reliability": {}}
    t0 = time.time()
    for m, mp in preds.items():
        d = dict(name=C.MODELS[m]["name"], protocol=mp.protocol, seeds=mp.seeds,
                 settings={f"round{r}_seed{s}": v for (r, s), v in mp.info.items() if s == mp.seeds[0]})
        d["clean"] = clean(mp)
        f1 = d["clean"]["macro_f1"]
        d["noise"] = noise(mp, f1)
        d["rq3_seen_vs_unseen"] = rq3_seen_vs_unseen(mp)
        d["fsd50k"] = fsd50k(mp, f1)
        d["distractors"] = distractors(mp)
        d["auroc"] = auroc(mp)
        d["map"] = mean_ap(mp)
        cal = calibration(mp)
        curves["reliability"][m] = cal.pop("bins")
        d["calibration"] = cal
        d["threshold_exploratory"], curves["threshold"][m] = threshold(mp)
        per_model[m] = d
        log(f"{m}: macro-F1 {f1:.3f} ({time.time() - t0:.0f} s)")
    return dict(models=per_model, comparisons=comparisons(preds, per_model)), curves
