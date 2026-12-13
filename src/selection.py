"""Answer the research questions and choose one final model for the caregiver alarm.

Research answers (model comparison): taken from the evaluation, with the decision rule of src/stats.py.

Final model (alarm use): among the models that catch at least MIN_RISK_RECALL of the risk sounds, pick
the one with the lowest alarm score = mean of
  - the false-alarm rate on harmless ESC-50 test clips (background and other), and
  - the false-alarm rate on the distractor clips (everyday sounds never seen in training).
Ties go to the model with the lower CPU latency. All rates come from out-of-fold test predictions,
so every clip is scored by a model that never trained on it.

How firm the choice is: the point estimates hide two sources of chance, which test clips happened to be
drawn and which seeds the models were trained with, and both can move a model across the recall limit.
selection_stability() therefore re-applies the WHOLE rule (eligibility and score) to bootstrap samples
that resample the seeds of every model, the ESC-50 test clips by source recording and the distractor
clips, and counts how often each model wins. The choice is called firm only if one model wins in at least
SELECTION_FIRM_SHARE of the samples. The clip bootstrap of the score difference to the runner-up is kept
as secondary information: it treats the eligible set and the trained models as fixed.
"""
import numpy as np

from . import config as C
from .metrics import is_alarm
from .stats import interval, source_bootstrap_weights


def _per_clip_alarms(mp):
    nonrisk = ~is_alarm(mp.y, mp.classes)
    test = is_alarm(mp.test.argmax(-1), mp.classes).mean(0)[nonrisk]              # (non-risk clips,)
    dis = is_alarm(mp.distractor.argmax(-1), mp.classes).mean((0, 1))             # (distractor clips,)
    return test, dis


def alarm_table(evaluation, cost):
    rows = []
    for m, d in evaluation["models"].items():
        fa, dis = d["clean"]["false_alarm_rate"], d["distractors"]["alarm_rate"]
        c = (cost or {}).get("models", {}).get(m, {})
        rows.append(dict(model=m, name=d["name"], macro_f1=d["clean"]["macro_f1"],
                         risk_recall=d["clean"]["risk_recall"], false_alarm_test=fa, false_alarm_distractors=dis,
                         alarm_score=(fa + dis) / 2, cpu_ms=c.get("cpu_ms"),
                         eligible=d["clean"]["risk_recall"] >= C.MIN_RISK_RECALL))
    return rows


def choose(rows):
    eligible = [r for r in rows if r["eligible"]]
    pool = eligible or rows
    key = lambda r: (round(r["alarm_score"], 9), r["cpu_ms"] if r["cpu_ms"] is not None else np.inf)
    if not eligible:      # nobody meets the recall constraint: fall back to the highest recall
        key = lambda r: -r["risk_recall"]
    ranked = sorted(pool, key=key)
    return ranked[0], (ranked[1] if len(ranked) > 1 else None), bool(eligible)


def score_difference_ci(preds, a, b, seed=0):
    """Clip bootstrap of alarm_score(a) - alarm_score(b); non-risk and distractor clips resampled separately."""
    ta, da = _per_clip_alarms(preds[a])
    tb, db = _per_clip_alarms(preds[b])
    rng = np.random.RandomState(seed)
    it = rng.randint(0, len(ta), (C.N_BOOTSTRAP, len(ta)))
    idd = rng.randint(0, len(da), (C.N_BOOTSTRAP, len(da)))
    v = (ta[it].mean(1) + da[idd].mean(1)) / 2 - (tb[it].mean(1) + db[idd].mean(1)) / 2
    return float((ta.mean() + da.mean()) / 2 - (tb.mean() + db.mean()) / 2), interval(v, C.CI_LEVEL)


def _alarm_matrices(mp):
    """Per-seed alarms: ESC-50 test clips (seeds, n) and distractor clips averaged over rounds (seeds, d)."""
    test = is_alarm(mp.test.argmax(-1), mp.classes).astype(float)
    dis = is_alarm(mp.distractor.argmax(-1), mp.classes).mean(1)
    return test, dis


def _winners(recall, score, limit):
    """Rule of choose() on arrays (samples, models) -> index of the winning model per sample.
    Eligible models compete on the score; with no eligible model the highest recall wins.
    (The CPU-latency tie-break is left out: exact ties do not occur on resampled rates.)"""
    eligible = recall >= limit
    pick = np.where(eligible, score, np.inf).argmin(1)
    return np.where(eligible.any(1), pick, recall.argmax(1))


def selection_stability(preds, models, limit=C.MIN_RISK_RECALL, limits=C.RECALL_SENSITIVITY,
                        n=C.N_BOOTSTRAP, seed=0, chunk=1000):
    """Re-apply the whole rule to bootstrap samples of seeds, test clips (by source recording) and distractors.

    Every model's seeds are resampled on their own (seeds are separate training runs, not paired across
    models); the clips are resampled once per sample and shared by all models, so models are compared on
    the same clips. Returns how often each model wins, the seed-aware recall interval of every model, the
    winner per seed, and the same frequencies for every recall limit in `limits`."""
    mats = {m: _alarm_matrices(preds[m]) for m in models}
    y, classes, files = preds[models[0]].y, preds[models[0]].classes, preds[models[0]].file
    for m in models:
        assert np.array_equal(preds[m].y, y) and np.array_equal(preds[m].file, files), f"{m}: clips do not align"
    risk = is_alarm(y, classes)
    sources = np.array([f.split("-")[1] for f in files])
    Wt, _ = source_bootstrap_weights(sources, n, seed)                      # (n, clips)
    rng = np.random.RandomState(seed + 1)
    n_dis = next(iter(mats.values()))[1].shape[1]
    recall, score = np.zeros((n, len(models))), np.zeros((n, len(models)))
    for i in range(0, n, chunk):
        k = min(chunk, n - i)
        w = Wt[i:i + k]
        wr, wh = w * risk, w * ~risk
        idd = rng.randint(0, n_dis, (k, n_dis))
        for j, m in enumerate(models):
            test, dis = mats[m]
            s = rng.randint(0, len(test), (k, len(test)))                   # resampled seeds of this model
            a = test[s].mean(1)                                             # (k, clips)
            recall[i:i + k, j] = (wr * a).sum(1) / wr.sum(1)
            fa = (wh * a).sum(1) / wh.sum(1)
            dsel = np.take_along_axis(dis[s].mean(1), idd, 1).mean(1)
            score[i:i + k, j] = (fa + dsel) / 2
    freq = lambda lim: {m: float(np.mean(_winners(recall, score, lim) == j)) for j, m in enumerate(models)}
    share = freq(limit)
    top = max(share, key=share.get)

    per_seed = []                                   # the rule on each seed alone (models with one seed reuse it)
    for s in range(max(mats[m][0].shape[0] for m in models)):
        r = np.array([[mats[m][0][min(s, len(mats[m][0]) - 1)][risk].mean() for m in models]])
        fa = np.array([[mats[m][0][min(s, len(mats[m][0]) - 1)][~risk].mean() for m in models]])
        d = np.array([[mats[m][1][min(s, len(mats[m][1]) - 1)].mean() for m in models]])
        per_seed.append(models[int(_winners(r, (fa + d) / 2, limit)[0])])

    return dict(n_samples=int(n), selection_share=share, most_often=top,
                firm=share[top] >= C.SELECTION_FIRM_SHARE, firm_share=C.SELECTION_FIRM_SHARE,
                candidates=[m for m in sorted(share, key=share.get, reverse=True)
                            if share[m] >= C.SELECTION_CANDIDATE_SHARE],
                risk_recall_ci95={m: interval(recall[:, j], C.CI_LEVEL) for j, m in enumerate(models)},
                alarm_score_ci95={m: interval(score[:, j], C.CI_LEVEL) for j, m in enumerate(models)},
                eligible_share={m: float(np.mean(recall[:, j] >= limit)) for j, m in enumerate(models)},
                winner_per_seed=per_seed,
                recall_limit_sensitivity={f"{lim:g}": freq(lim) for lim in limits})


def selection_optimism(preds, models, limit=C.MIN_RISK_RECALL, n=2000, seed=0):
    """How optimistic are the selected model's figures, because the same clips both choose and report it?

    Split-half check: the test clips (by source recording) and the distractors are split at random into two
    halves; the rule picks a model on half 1, and that model's figures on half 1 are compared with its
    figures on half 2, which played no part in the choice. Positive values mean the figures on the choosing
    half look better than on fresh clips (recall higher, alarm score lower)."""
    mats = {m: _alarm_matrices(preds[m]) for m in models}
    test = {m: t.mean(0) for m, (t, _) in mats.items()}                     # seed-averaged, per clip
    dis = {m: d.mean(0) for m, (_, d) in mats.items()}
    y, classes, files = preds[models[0]].y, preds[models[0]].classes, preds[models[0]].file
    risk = is_alarm(y, classes)
    sources = np.array([f.split("-")[1] for f in files])
    groups = np.unique(sources)
    n_dis = len(next(iter(dis.values())))
    rng = np.random.RandomState(seed)
    rec_opt, score_opt = [], []

    def rates(m, clips, dclips):
        fa = test[m][clips & ~risk].mean()
        return test[m][clips & risk].mean(), (fa + dis[m][dclips].mean()) / 2

    for _ in range(n):
        half = np.isin(sources, rng.choice(groups, len(groups) // 2, replace=False))
        dhalf = np.zeros(n_dis, bool)
        dhalf[rng.choice(n_dis, n_dis // 2, replace=False)] = True
        r1, s1 = np.array([rates(m, half, dhalf) for m in models]).T
        w = models[int(_winners(r1[None], s1[None], limit)[0])]
        (ra, sa), (rb, sb) = rates(w, half, dhalf), rates(w, ~half, ~dhalf)
        rec_opt.append(ra - rb)
        score_opt.append(sb - sa)
    return dict(n_splits=int(n), risk_recall=float(np.mean(rec_opt)), alarm_score=float(np.mean(score_opt)),
                risk_recall_range95=interval(np.array(rec_opt), C.CI_LEVEL),
                alarm_score_range95=interval(np.array(score_opt), C.CI_LEVEL))


def select(evaluation, preds, cost=None):
    rows = alarm_table(evaluation, cost)
    best, runner_up, constraint_met = choose(rows)
    out = dict(rule=dict(min_risk_recall=C.MIN_RISK_RECALL,
                         score="mean of false-alarm rate on harmless test clips and on distractor clips",
                         tie_break="lower CPU latency"),
               table=rows, selected=best["model"], constraint_met=constraint_met,
               best_macro_f1=max(rows, key=lambda r: r["macro_f1"])["model"])
    models = [r["model"] for r in rows if r["model"] in preds]
    if len(models) > 1:
        out["stability"] = selection_stability(preds, models)
        out["firm"] = bool(out["stability"]["firm"] and out["stability"]["most_often"] == best["model"])
        out["optimism"] = selection_optimism(preds, models)
    if runner_up:
        diff, ci = score_difference_ci(preds, best["model"], runner_up["model"])
        out["runner_up"] = runner_up["model"]
        # secondary: clips resampled, eligibility and trained models held fixed
        out["score_difference_vs_runner_up"] = dict(difference=diff, ci95=ci, excludes_zero=ci[1] < 0)
    return out
