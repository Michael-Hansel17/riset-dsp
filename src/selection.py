"""Answer the research questions and choose one final model for the caregiver alarm.

Research answers (model comparison): taken from the evaluation, with the decision rule of src/stats.py.

Final model (alarm use): among the models that catch at least MIN_RISK_RECALL of the risk sounds, pick
the one with the lowest alarm score = mean of
  - the false-alarm rate on harmless ESC-50 test clips (background and other), and
  - the false-alarm rate on the distractor clips (everyday sounds never seen in training).
Ties go to the model with the lower CPU latency. All rates come from out-of-fold test predictions,
so every clip is scored by a model that never trained on it. A clip bootstrap of the score difference
to the runner-up shows how firm the choice is.
"""
import numpy as np

from . import config as C
from .metrics import is_alarm
from .stats import interval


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


def select(evaluation, preds, cost=None):
    rows = alarm_table(evaluation, cost)
    best, runner_up, constraint_met = choose(rows)
    out = dict(rule=dict(min_risk_recall=C.MIN_RISK_RECALL,
                         score="mean of false-alarm rate on harmless test clips and on distractor clips",
                         tie_break="lower CPU latency"),
               table=rows, selected=best["model"], constraint_met=constraint_met,
               best_macro_f1=max(rows, key=lambda r: r["macro_f1"])["model"])
    if runner_up:
        diff, ci = score_difference_ci(preds, best["model"], runner_up["model"])
        out["runner_up"] = runner_up["model"]
        out["score_difference_vs_runner_up"] = dict(difference=diff, ci95=ci, firm=ci[1] < 0)
    return out
