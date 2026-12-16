"""Figures (PNG) and results/RESULTS.md: one page with every table and figure, readable on GitHub.

Visual rules: one fixed colour per model (validated colour-blind-safe palette, never re-assigned),
plus a distinct marker and line style per model so the figures also read in black and white.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import config as C

COLOR = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#ee7fac", "D32": "#6a4ce2"}
MARKER = {"A": "o", "B": "s", "C": "D", "D": "^", "E": "v", "D32": "P"}
LINE = {"A": "-", "B": "--", "C": "-", "D": "-.", "E": ":", "D32": (0, (3, 1, 1, 1))}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def label(m):
    return f"{m} · {C.MODELS[m]['name']}"


def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    return f"figures/{name}.png"


def fig_main(ev, out):
    M = ev["models"]
    order = sorted(M, key=lambda m: M[m]["clean"]["macro_f1"])
    fig, ax = plt.subplots(figsize=(6.6, 0.45 * len(order) + 0.9))
    for i, m in enumerate(order):
        c = M[m]["clean"]
        lo, hi = c["ci95"]
        ax.plot([lo, hi], [i, i], color=INK, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(c["per_fold"], [i + 0.22] * len(c["per_fold"]), s=12, color=INK2, alpha=0.7, lw=0, zorder=2)
        ax.scatter([c["macro_f1"]], [i], s=46, color=COLOR[m], marker=MARKER[m], edgecolor="white", lw=1.5, zorder=3)
        ax.text(hi + 0.012, i, f"{c['macro_f1']:.3f}  [{lo:.3f}, {hi:.3f}]", va="center", fontsize=8)
    ax.set_yticks(range(len(order)), [label(m) for m in order])
    ax.set_xlim(min(M[m]["clean"]["ci95"][0] for m in M) - 0.05, 1.1)
    ax.set_xlabel("macro-F1 on ESC-50 test clips (all 5 folds pooled)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, markersize=6, label="mean over seeds"),
                       Line2D([], [], color=INK, lw=2, label="95% bootstrap interval"),
                       Line2D([], [], marker="o", ls="", color=INK2, alpha=0.7, markersize=3, label="one fold")],
              loc="upper left", fontsize=7.5)
    return _save(fig, out, "fig1_macro_f1")


def fig_noise(ev, out):
    M = ev["models"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    snrs = [str(s) for s in C.TEST_SNR_DB]
    for ax, group, title in [(axs[0], "seen", "(a) noise seen in training (rain, wind)"),
                             (axs[1], "unseen", "(b) unseen noise (washing machine, vacuum)")]:
        for m in M:
            y = [M[m]["clean"]["macro_f1"]] + [M[m]["noise"][group][s]["macro_f1"] for s in snrs]
            ax.plot(range(len(y)), y, color=COLOR[m], ls=LINE[m], lw=2, marker=MARKER[m], ms=6,
                    markeredgecolor="white", markeredgewidth=1, label=label(m))
        ax.set_xticks(range(len(snrs) + 1), ["clean"] + snrs)
        ax.set_xlabel("SNR (dB)")
        ax.set_title(title, loc="left")
    lowest = min(M[m]["noise"][g][s]["macro_f1"] for m in M for g in ("seen", "unseen") for s in snrs)
    axs[0].set_ylim(min(0.2, np.floor(lowest * 10) / 10), 1.0)    # never cut off a point (E at 0 dB)
    axs[0].set_ylabel("macro-F1")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13), fontsize=7.5)
    fig.tight_layout()
    return _save(fig, out, "fig2_noise")


def fig_confusion(ev, out, models):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, axs = plt.subplots(1, len(models), figsize=(3.9 * len(models), 3.6))
    axs = np.atleast_1d(axs)
    for ax, (tag, m) in zip(axs, models):
        cm = np.array(ev["models"][m]["clean"]["confusion"], float)
        keep = cm.sum(1) > 0
        cm = cm[keep][:, keep]
        names = [c.replace("_", " ") for c, k in zip(C.CLASSES, keep) if k]
        pr = cm / cm.sum(1, keepdims=True)
        ax.imshow(pr, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(pr)):
            for j in range(len(pr)):
                ax.text(j, i, f"{pr[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if pr[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(names)), names, fontsize=7.5, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(names)), names, fontsize=7.5)
        ax.set_xlabel("predicted class")
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{tag}: {label(m)}", loc="left", fontsize=8.5)
    axs[0].set_ylabel("true class (% of row)")
    fig.tight_layout()
    return _save(fig, out, "fig3_confusion")


def fig_distractors(ev, curves, out):
    M = ev["models"]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for m in M:
        k = curves["threshold"][m]
        ax.plot(np.array(k["detection"]) * 100, np.array(k["distractor"]) * 100, color=COLOR[m], ls=LINE[m], lw=1.8)
    for m in M:
        k, r = curves["threshold"][m], M[m]["threshold_exploratory"]["mean"]
        ax.scatter([k["detection"][0] * 100], [k["distractor"][0] * 100], s=52, marker=MARKER[m],
                   facecolor="white", edgecolor=COLOR[m], lw=1.8, zorder=5)
        ax.scatter([r["detection_tau"] * 100], [r["distractor_tau"] * 100], s=58, marker=MARKER[m],
                   color=COLOR[m], edgecolor=INK, lw=0.8, zorder=6)
    handles = [Line2D([], [], color=COLOR[m], ls=LINE[m], lw=1.8, marker=MARKER[m], ms=6, markeredgecolor="white",
                      label=label(m)) for m in M]
    handles += [Line2D([], [], ls="", marker="o", ms=6, markerfacecolor="white", markeredgecolor=INK2,
                       label="no threshold (τ = 0)"),
                Line2D([], [], ls="", marker="o", ms=6, color=INK2, markeredgecolor=INK, label="cross-fitted threshold")]
    ax.legend(handles=handles, loc="upper left", fontsize=7)
    ax.set_xlim(40, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("risk clips that raise an alarm (%)")
    ax.set_ylabel("distractor clips that raise an alarm (%)")
    return _save(fig, out, "fig4_distractors")


def fig_alarm_selection(sel, out):
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    st = sel.get("stability", {})
    for r in sel["table"]:
        m = r["model"]
        if m in st.get("risk_recall_ci95", {}):     # seed- and clip-aware 95% intervals
            (x0, x1), (y0, y1) = st["risk_recall_ci95"][m], st["alarm_score_ci95"][m]
            ax.errorbar([r["risk_recall"] * 100], [r["alarm_score"] * 100],
                        xerr=[[(r["risk_recall"] - x0) * 100], [(x1 - r["risk_recall"]) * 100]],
                        yerr=[[(r["alarm_score"] - y0) * 100], [(y1 - r["alarm_score"]) * 100]],
                        fmt="none", ecolor=COLOR[m], elinewidth=1, alpha=0.55, zorder=2)
        ax.scatter([r["risk_recall"] * 100], [r["alarm_score"] * 100], s=70, marker=MARKER[m], color=COLOR[m],
                   edgecolor=INK if m == sel["selected"] else "white", lw=1.6 if m == sel["selected"] else 1, zorder=3)
        ax.annotate(m + ("  (selected)" if m == sel["selected"] else ""), (r["risk_recall"] * 100, r["alarm_score"] * 100),
                    xytext=(7, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axvline(C.MIN_RISK_RECALL * 100, color=INK2, lw=1, ls="--")
    ax.text(C.MIN_RISK_RECALL * 100, ax.get_ylim()[1], f" minimum recall {C.MIN_RISK_RECALL:.0%}", fontsize=7.5,
            va="top", color=INK2)
    ax.set_xlabel("risk clips that raise an alarm (%)  →  better")
    ax.set_ylabel("alarm score: mean false-alarm rate (%)  ↓ better")
    return _save(fig, out, "fig5_alarm_selection")


def fig_cost(ev, cost, out):
    M = ev["models"]
    pts = [(m, cost["models"][m]) for m in M if m in cost["models"] and cost["models"][m].get("cpu_ms")]
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for m, c in pts:
        f1 = M[m]["clean"]["macro_f1"]
        ax.scatter([c["cpu_ms"]], [f1], s=60, marker=MARKER[m], color=COLOR[m], edgecolor="white", lw=1.2, zorder=3)
        gpu = f" · {c['gpu_ms']:.0f} ms GPU" if c.get("gpu_ms") else ""
        ax.annotate(f"{m}  {c['cpu_ms']:.0f} ms CPU{gpu} · {c['size_mb']:.0f} MB", (c["cpu_ms"], f1),
                    xytext=(8, 0), textcoords="offset points", fontsize=7.5, va="center")
    xs = [c["cpu_ms"] for _, c in pts]
    ax.set_xlim(min(xs) * 0.85, max(xs) * 1.6)
    ax.set_xlabel(f"CPU latency per {cost['W']:g}-s clip (ms)")
    ax.set_ylabel("macro-F1 on ESC-50")
    return _save(fig, out, "fig6_cost")


def fig_calibration(ev, curves, out):
    M = list(ev["models"])
    fig, axs = plt.subplots(1, len(M), figsize=(1.85 * len(M), 2.3), sharey=True)
    for ax, m in zip(np.atleast_1d(axs), M):
        bins = [b for b in curves["reliability"][m] if b["n"] > 0]
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
        ax.bar([(b["low"] + b["high"]) / 2 for b in bins], [b["accuracy"] for b in bins], width=1 / C.ECE_BINS - 0.008,
               color=COLOR[m], lw=0)
        ax.set_title(f"{m} · ECE {ev['models'][m]['calibration']['ece']:.3f}", loc="left")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("confidence")
    np.atleast_1d(axs)[0].set_ylabel("accuracy")
    return _save(fig, out, "fig7_calibration")


# ---- RESULTS.md ----------------------------------------------------------------------------------
def _pct(v):
    """One decimal, rounding halves up. Rounding to 9 decimals first removes float noise, so that 0.6335 and
    0.6335000000000001 (the same rate computed two ways) both print as 63.4%."""
    from decimal import ROUND_HALF_UP, Decimal
    if not np.isfinite(v):
        return "–"
    return f"{Decimal(str(round(v * 100, 9))).quantize(Decimal('0.1'), ROUND_HALF_UP)}%"


def _pts(v):
    return f"{v * 100:+.1f}"


def write_results_md(ev, sel, cost, figs, tuning, path):
    M = ev["models"]
    models = list(M)
    protocols = sorted({M[m]["protocol"] for m in models})
    md = ["# Results", "",
          "Generated by `pipeline.ipynb` (stage s9) from `results/predictions/`. Do not edit by hand.", ""]
    if any(p.startswith("v0") for p in protocols):
        md += ["> **These predictions come from the first protocol (v0)**: learning rates and the window W were tuned "
               "once on round 1 and reused in every round, the class set had no `other` class, and Cnn14 at 32 kHz "
               "(D32) was not trained. The fixed protocol is built into the code; set `RUN_TRAINING = True` to "
               "replace these numbers.", ""]
    md += ["## 1. RQ2: final model for the caregiver alarm", ""]
    s = sel["selected"]
    md.append(f"**Selected: {label(s)}.** Rule: among models that raise an alarm for at least "
              f"{C.MIN_RISK_RECALL:.0%} of risk clips, lowest mean false-alarm rate on harmless test clips and on "
              f"never-seen distractor clips; ties go to the faster model.")
    if not sel["constraint_met"]:
        md.append("\nNo model met the recall constraint, so the model with the highest recall was chosen.")
    st = sel.get("stability")
    if st:
        sh = st["selection_share"]
        verdict = (f"the choice is firm (at least {st['firm_share']:.0%} needed)" if sel.get("firm") else
                   f"the choice is **not firm** (at least {st['firm_share']:.0%} needed); the candidates that cannot "
                   f"be separated are {', '.join(st['candidates'])}")
        md.append(f"\n**How firm.** The whole rule was re-applied to {st['n_samples']:,} bootstrap samples that resample "
                  f"every model's seeds, the test clips by source recording and the distractor clips. {s} wins in "
                  f"{sh[s]:.0%} of them: {verdict}. Applied to each seed alone, the rule picks "
                  f"{', '.join(st['winner_per_seed'])}.")
    if "optimism" in sel:
        o = sel["optimism"]
        md.append(f"\n**Selection optimism.** The same clips both choose the model and report its figures. In a split-half "
                  f"check ({o['n_splits']:,} random halves; choose on one half, measure on the other), the chosen "
                  f"model's figures on the choosing half were better by {_pts(o['risk_recall'])} points of risk recall "
                  f"and {_pts(o['alarm_score'])} points of alarm score, on average.")
    if "runner_up" in sel:
        d = sel["score_difference_vs_runner_up"]
        md.append(f"\nAgainst the runner-up ({sel['runner_up']}) the alarm score differs by {_pts(d['difference'])} points, "
                  f"95% CI [{_pts(d['ci95'][0])}, {_pts(d['ci95'][1])}] (clip bootstrap only, with the eligible models "
                  f"and the trained models held fixed).")
    if sel["best_macro_f1"] != s:
        md.append(f"\nThe model with the highest macro-F1 is {sel['best_macro_f1']}, a different model: "
                  "telling the six classes apart is not the same job as raising few false alarms.")
    md += ["", "| Model | Risk clips with alarm ↑ | False alarms, harmless test clips ↓ | False alarms, distractors ↓ | "
           "Alarm score ↓ | macro-F1 ↑ | Meets recall rule |", "|---|---|---|---|---|---|---|"]
    for r in sorted(sel["table"], key=lambda r: r["alarm_score"]):
        name = f"**{r['model']}**" if r["model"] == s else r["model"]
        md.append(f"| {name} {r['name']} | {_pct(r['risk_recall'])} | {_pct(r['false_alarm_test'])} | "
                  f"{_pct(r['false_alarm_distractors'])} | {_pct(r['alarm_score'])} | {r['macro_f1']:.3f} | "
                  f"{'yes' if r['eligible'] else 'no'} |")
    if st:
        lims = list(st["recall_limit_sensitivity"])
        md += ["", "Seed- and clip-aware view of the same rule: 95% intervals from the bootstrap above, the share of "
               "samples in which the model meets the recall limit, and how often it is selected at other recall limits.", "",
               "| Model | Risk recall [95% CI] | Alarm score [95% CI] | Meets limit | "
               + " | ".join(f"Selected at {float(l):.0%}" for l in lims) + " |",
               "|---|---|---|---|" + "---|" * len(lims)]
        for m in sorted(st["selection_share"], key=st["selection_share"].get, reverse=True):
            rc, sc = st["risk_recall_ci95"][m], st["alarm_score_ci95"][m]
            md.append(f"| {m} | [{_pct(rc[0])}, {_pct(rc[1])}] | [{_pct(sc[0])}, {_pct(sc[1])}] | "
                      f"{st['eligible_share'][m]:.0%} | "
                      + " | ".join(f"{st['recall_limit_sensitivity'][l][m]:.0%}" for l in lims) + " |")
    md += ["", f"![Alarm selection]({figs['alarm']})", ""]

    md += ["## 2. Main comparison (macro-F1 on ESC-50)", "",
           "macro-F1 = F1 averaged over the classes, so each class counts equally. Pooled over all five test folds "
           "and averaged over seeds; 95% interval from 10,000 clip bootstraps.", "",
           "| Model | macro-F1 | 95% CI | seed range | FSD50K macro-F1 | ECE ↓ | AUROC risk vs harmless |",
           "|---|---|---|---|---|---|---|"]
    for m in sorted(models, key=lambda m: -M[m]["clean"]["macro_f1"]):
        c = M[m]["clean"]
        md.append(f"| {label(m)} | {c['macro_f1']:.3f} | [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}] | "
                  f"{c['seed_range'][0]:.3f}–{c['seed_range'][1]:.3f} | {M[m]['fsd50k']['macro_f1']:.3f} | "
                  f"{M[m]['calibration']['ece']:.3f} | {M[m]['auroc']['risk_vs_nonrisk']['auroc']:.3f} |")
    md += ["", f"![Main result]({figs['main']})", ""]

    comp = ev["comparisons"]
    if comp:
        ref = comp["reference"]
        pairs = list(comp["pairs"].values())
        md += [f"### RQ1: {ref} against every other model", "",
               "A model counts as better only if the interval excludes 0 **and** the gap is at least "
               f"{C.MIN_DIFFERENCE * 100:.0f} points. The {len(pairs)} comparisons form one family: each interval is "
               f"Bonferroni-corrected to {pairs[0]['level']:.0%}. Three intervals are shown: "
               "resampling clips, resampling source recordings, and a corrected t-interval over the five folds "
               "(the only one that also counts variation between training runs).", "",
               f"| Pair | Question | Difference (points) | Level | Clip bootstrap | Source bootstrap | Fold t-interval |",
               "|---|---|---|---|---|---|---|"]
        for k, v in comp["pairs"].items():
            cell = lambda x: f"[{_pts(x['ci'][0])}, {_pts(x['ci'][1])}] {x['decision']}"
            md.append(f"| {k} | {v['question']} | {_pts(v['difference'])} | {v['level']:.1%} | {cell(v['clip_bootstrap'])} | "
                      f"{cell(v['source_bootstrap'])} | {cell(v['fold_t'])} |")
        md.append("")

    md += ["## 3. Noise (supporting analysis)", "",
           "Does unseen noise hurt more than the noise used in training? Mean macro-F1 over 4 SNRs × 2 noise types.", "",
           "| Model | seen noise | unseen noise | seen − unseen (points) | 95% CI | F1 at 0 dB seen / unseen |",
           "|---|---|---|---|---|---|"]
    for m in models:
        h, n = M[m]["seen_vs_unseen"], M[m]["noise"]
        md.append(f"| {m} | {h['seen']:.3f} | {h['unseen']:.3f} | {_pts(h['seen_minus_unseen'])} | "
                  f"[{_pts(h['ci95'][0])}, {_pts(h['ci95'][1])}] | {n['seen']['0']['macro_f1']:.3f} / {n['unseen']['0']['macro_f1']:.3f} |")
    md += ["", f"![Noise]({figs['noise']})", ""]

    md += ["## 4. Second dataset (supporting analysis)", "",
           f"Curated FSD50K clips ({M[models[0]]['fsd50k']['n_clips']} clips, balanced over the five original classes).", "",
           "| Model | ESC-50 | FSD50K | FSD50K − ESC-50 (points) | 95% CI |", "|---|---|---|---|---|"]
    for m in models:
        f = M[m]["fsd50k"]
        md.append(f"| {m} | {M[m]['clean']['macro_f1']:.3f} | {f['macro_f1']:.3f} | {_pts(f['minus_esc50'])} | "
                  f"[{_pts(f['minus_esc50_ci95'][0])}, {_pts(f['minus_esc50_ci95'][1])}] |")
    al0 = M[models[0]]["fsd50k"]["alarm"]
    md += ["", f"Alarm view on FSD50K ({al0['n_risk']} risk clips, {al0['n_harmless']} background clips; "
           "95% clip-bootstrap intervals). Only risk vs not-risk counts here, so calling a background clip `other` "
           "is not an error. Added after the results were seen, so it is exploratory.", "",
           "| Model | Risk clips with alarm | 95% CI | Background clips with alarm | 95% CI |", "|---|---|---|---|---|"]
    for m in models:
        al = M[m]["fsd50k"]["alarm"]
        md.append(f"| {m} | {_pct(al['risk_recall'])} | [{_pct(al['risk_recall_ci95'][0])}, "
                  f"{_pct(al['risk_recall_ci95'][1])}] | {_pct(al['false_alarm'])} | "
                  f"[{_pct(al['false_alarm_ci95'][0])}, {_pct(al['false_alarm_ci95'][1])}] |")
    md.append("")

    md += ["## 5. Everyday distractor sounds", "",
           "Share of never-seen everyday sounds that raise an alarm, per category.", "",
           "| Model | all | " + " | ".join(C.DISTRACTORS) + " |", "|---" * (len(C.DISTRACTORS) + 2) + "|"]
    for m in models:
        d = M[m]["distractors"]
        md.append(f"| {m} | {_pct(d['alarm_rate'])} | " + " | ".join(_pct(d["per_category"].get(c, float("nan")))
                                                               for c in C.DISTRACTORS) + " |")
    md += ["", "**Exploratory** (designed after seeing the distractor result): raise an alarm only when the model is "
           "confident (τ chosen on the other folds, distractors never used).", "",
           "| Model | τ range | risk detection 0 → τ | distractor alarms 0 → τ | drop (points) [95% CI] |", "|---|---|---|---|---|"]
    for m in models:
        t = M[m]["threshold_exploratory"]; r = t["mean"]
        md.append(f"| {m} | {t['tau_range'][0]:.2f}–{t['tau_range'][1]:.2f} | {_pct(r['detection_0'])} → {_pct(r['detection_tau'])} | "
                  f"{_pct(r['distractor_0'])} → {_pct(r['distractor_tau'])} | {t['distractor_drop'] * 100:.1f} "
                  f"[{t['distractor_drop_ci95'][0] * 100:.1f}, {t['distractor_drop_ci95'][1] * 100:.1f}] |")
    md += ["", f"![Distractors]({figs['distractors']})", "", f"![Confusion]({figs['confusion']})", ""]

    md += ["## 6. Calibration and cost", "", f"![Calibration]({figs['calibration']})", ""]
    if figs.get("cost"):
        md += [f"Cost measured on: {cost.get('gpu') or 'CPU only'}.", "",
               "| Model | parameters | size (MB) | CPU ms | GPU ms |", "|---|---|---|---|---|"]
        for m in models:
            c = cost["models"].get(m)
            if c:
                num = lambda k, fmt="{:.0f}": fmt.format(c[k]) if c.get(k) is not None else "–"
                n = c["parameters"]
                md.append(f"| {m} | {n / 1e6:.1f} M | " if n >= 1e5 else f"| {m} | {n} | ")
                md[-1] += f"{num('size_mb')} | {num('cpu_ms')} | {num('gpu_ms')} |"
        md += ["", f"![Cost]({figs['cost']})", ""]

    md += ["## 7. Settings used per round", "", "| Model | settings (round 1 … 5) |", "|---|---|"]
    for m in models:
        st = M[m]["settings"]
        md.append(f"| {m} | " + "; ".join(f"{k.split('_')[0]}: " + ", ".join(f"{a}={b:g}" if isinstance(b, float) else f"{a}={b}"
                                                                        for a, b in v.items() if a in ("W", "lr", "C"))
                                          for k, v in st.items()) + " |")
    if tuning:
        md += ["", "Tuning was done per round on that round's validation fold (`results/tuning.json`)."]
        edges = [f"{m} (round {k.removeprefix('round')}, lr={v['chosen']:g})" for k, t in sorted(tuning.items())
                 for m, v in t.get("lr", {}).items() if v.get("at_grid_edge")]
        if edges:
            md += ["", f"**Learning rate at the edge of the grid** ({len(edges)} cases; the best value may lie outside "
                   "the grid): " + ", ".join(edges) + "."]
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def build(ev, curves, sel, cost, tuning, results_dir):
    out = results_dir / "figures"
    M = ev["models"]
    second = sel["best_macro_f1"] if sel["best_macro_f1"] != sel["selected"] else ("E" if "E" in M else None)
    conf = [("selected", sel["selected"])] + ([("highest macro-F1" if second != "E" else "baseline", second)]
                                              if second and second != sel["selected"] else [])
    figs = dict(main=fig_main(ev, out), noise=fig_noise(ev, out), confusion=fig_confusion(ev, out, conf),
                distractors=fig_distractors(ev, curves, out), alarm=fig_alarm_selection(sel, out),
                calibration=fig_calibration(ev, curves, out), cost=fig_cost(ev, cost, out) if cost else None)
    write_results_md(ev, sel, cost or {}, figs, tuning, results_dir / "RESULTS.md")
    return figs
