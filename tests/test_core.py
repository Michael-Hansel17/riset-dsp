"""Unit tests for the core functions: metrics, bootstrap, decision rule, folds, preprocessing, noise,
prediction files and the final-model selection rule.

    python -m pytest tests
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import f1_score

from src import config as C
from src import predictions as PR
from src import stats as S
from src.metrics import confusion, f1_batch, false_alarm_and_miss, macro_f1, risk_score
from src.noise import measured_snr, mix
from src.preprocess import loudest_window, normalise_rms, preprocess, repeat_to, trim_zeros
from src.selection import choose, selection_optimism, selection_stability

NK = len(C.CLASSES)
BG = C.CLASSES.index("background")
OTHER = C.CLASSES.index("other")


def _random(n=200, correct=0.8, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, NK, n)
    p = np.where(rng.rand(n) < correct, y, rng.randint(0, NK, n))
    return y, p


# ---- metrics ------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_macro_f1_matches_sklearn(seed):
    y, p = _random(seed=seed)
    assert macro_f1(y, p) == pytest.approx(f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0))


def test_macro_f1_only_counts_classes_present():
    y = np.arange(NK).repeat(3)
    assert macro_f1(y, y) == 1.0
    assert macro_f1([0, 0], [0, 0]) == 1.0          # absent classes do not count as F1 = 0


def test_f1_batch_matches_macro_f1():
    y, p = _random()
    P = np.stack([p, np.roll(p, 1)])
    idx = np.random.RandomState(3).randint(0, len(y), (4, len(y)))
    expected = [np.mean([macro_f1(y[i], P[s][i], np.unique(y)) for s in range(2)]) for i in idx]
    assert f1_batch(y, P, idx) == pytest.approx(expected)


def test_alarm_rates_treat_background_and_other_as_harmless():
    y = np.array([BG, BG, OTHER, 0, 1, 2, 3])
    p = np.array([BG, 0, OTHER, BG, 1, 2, OTHER])
    assert confusion(y, p, NK).sum() == len(y)
    fa, miss = false_alarm_and_miss(y, p, C.CLASSES)
    assert fa == pytest.approx(1 / 3)               # 1 of 3 harmless clips raises an alarm
    assert miss == pytest.approx(2 / 4)             # 2 of 4 risk clips do not


def test_risk_score_is_one_minus_harmless_probability():
    prob = np.array([[0.1, 0.1, 0.1, 0.1, 0.4, 0.2]])
    assert risk_score(prob, C.CLASSES)[0] == pytest.approx(0.4)


# ---- bootstrap and decision rule -------------------------------------------------------------------
def test_bootstrap_contains_point_and_is_repeatable():
    y, p = _random(n=300)
    t, lo, hi = S.bootstrap_f1(y, p, n=1000)
    assert lo < t < hi and 0 <= lo and hi <= 1
    assert S.bootstrap_f1(y, p, n=1000) == (t, lo, hi)


def test_bootstrap_diff_identical_models_is_zero():
    y, p = _random()
    assert S.bootstrap_diff(y, p, p, n=500) == (0, 0, 0)


def test_bootstrap_diff_much_better_model():
    y, good = _random(n=400, correct=0.95, seed=1)
    bad = np.where(np.random.RandomState(2).rand(400) < 0.4, y, (y + 1) % NK)
    t, lo, hi = S.bootstrap_diff(y, good, bad, n=1000)
    assert lo > 0 and S.decide(t, lo, hi) == "better"


@pytest.mark.parametrize("diff,lo,hi,expected", [
    (0.05, 0.01, 0.09, "better"),
    (0.015, 0.001, 0.03, "not distinguishable"),     # interval excludes 0 but gap < 2 points
    (0.05, -0.01, 0.11, "not distinguishable"),      # gap >= 2 points but interval contains 0
    (-0.04, -0.06, -0.01, "worse"),
])
def test_decision_rule(diff, lo, hi, expected):
    assert S.decide(diff, lo, hi) == expected


def test_bonferroni():
    assert S.bonferroni(3) == pytest.approx(1 - 0.05 / 3)


# ---- folds ---------------------------------------------------------------------------------------
def test_fold_split_disjoint_and_each_fold_tested_once():
    tests = []
    for r in C.FOLDS:
        train, val, test = C.fold_split(r)
        assert len(train) == 3 and val not in train and test not in train and val != test
        assert sorted(train + [val, test]) == C.FOLDS
        tests.append(test)
    assert sorted(tests) == C.FOLDS


def test_reject_class_is_disjoint_from_distractors_and_noise():
    other = {k for k, v in C.ESC50_TO_CLASS.items() if v == "other"}
    assert other and not other & set(C.DISTRACTORS) and not other & set(C.NOISE)


def test_w_grid_fits_inside_curated_fsd50k_windows():
    assert max(C.W_GRID) <= C.FSD50K_WINDOW_S


# ---- preprocessing ---------------------------------------------------------------------------------
def test_trim_and_repeat():
    x = np.array([0, 0, 1, 2, 0, 3, 0], dtype=np.float32)
    assert trim_zeros(x).tolist() == [1, 2, 0, 3]
    assert repeat_to(np.array([1, 2], dtype=np.float32), 5).tolist() == [1, 2, 1, 2, 1]


def test_loudest_window_finds_burst():
    sr = 1000
    x = np.zeros(5 * sr, dtype=np.float32)
    x[3200:3400] = 1.0
    w = loudest_window(x, sr, 1.0)
    assert len(w) == sr and w.sum() == pytest.approx(200)


def test_preprocess_length_and_rms():
    sr = 44100
    t = np.arange(int(2.5 * sr)) / sr
    y = preprocess((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr, 1.0)
    assert len(y) == C.SR
    assert 20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2))) == pytest.approx(C.RMS_TARGET_DB, abs=0.01)
    assert np.all(normalise_rms(np.zeros(10, dtype=np.float32)) == 0)


# ---- noise --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("snr", C.TEST_SNR_DB)
def test_mix_reaches_target_snr(snr):
    sr = C.SR
    x = (np.sin(2 * np.pi * 300 * np.arange(sr) / sr) * 0.5).astype(np.float32)
    d = np.random.RandomState(0).randn(3 * sr).astype(np.float32)
    mixed, scaled = mix(x, d, snr, sr, rng=np.random.RandomState(1))
    assert measured_snr(x, scaled, sr) == pytest.approx(snr, abs=1e-3)
    assert np.allclose(mixed, x + scaled, atol=1e-6)


# ---- prediction files ------------------------------------------------------------------------------
def _write_run(paths, model, r, seed, protocol, rng=np.random.RandomState(0)):
    prob = lambda n: rng.dirichlet(np.ones(NK), n)
    PR.save(PR.path(paths, model, r, seed), classes=C.CLASSES, protocol=protocol, info={"W": 1.0, "lr": 1e-5},
            test_y=np.arange(6) % NK, test_file=np.array([f"{r}-{i}-A-0.wav" for i in range(6)]), test_prob=prob(6),
            noise_prob={("rain", 0): prob(6)}, fsd50k_y=np.arange(5), fsd50k_file=np.arange(5).astype(str),
            fsd50k_prob=prob(5), distractor_file=np.arange(4).astype(str),
            distractor_category=np.array(C.DISTRACTORS), distractor_prob=prob(4))


def _paths(root):
    return C.Paths.for_env(root=root, results=root / "results")


def test_prediction_files_round_trip(tmp_path):
    paths = _paths(tmp_path)
    for r in C.FOLDS:
        _write_run(paths, "B", r, 0, "test")
    mp = PR.load_all(paths)["B"]
    assert mp.test.shape == (1, 30, NK) and mp.fsd50k.shape == (1, 5, 5, NK) and mp.distractor.shape == (1, 5, 4, NK)
    assert mp.noise[("rain", 0)].shape == (1, 30, NK) and mp.classes == C.CLASSES
    assert mp.fold.tolist() == np.repeat(C.FOLDS, 6).tolist()



def test_old_protocol_runs_are_redone_and_never_mixed(tmp_path):
    from src.stages import PROTOCOL
    paths = _paths(tmp_path)
    for r in C.FOLDS:
        _write_run(paths, "B", r, 0, "v0: old")
        _write_run(paths, "B", r, 1, "v0: old")
    assert not PR.is_done(PR.path(paths, "B", 1, 0), PROTOCOL)      # s6 retrains old-protocol runs
    for r in C.FOLDS:
        _write_run(paths, "B", r, 0, PROTOCOL)
    _write_run(paths, "B", 1, 1, PROTOCOL)                           # seed 1: only round 1 redone so far
    assert PR.is_done(PR.path(paths, "B", 1, 0), PROTOCOL)
    mp = PR.load_all(paths)["B"]
    assert mp.protocol == PROTOCOL and mp.seeds == [0]               # v1 seed 0 only; no v0/v1 mix


def test_no_freesound_recording_in_both_esc50_and_fsd50k():
    from src.stages import freesound_overlap
    shared = freesound_overlap(C.Paths.for_env(root=Path(__file__).resolve().parents[1]))
    if shared is None:
        pytest.skip("ESC-50 metadata not downloaded")
    assert shared == []


def test_protocol_versions_sort_by_number(tmp_path):
    assert PR.protocol_version("v10: later") > PR.protocol_version("v2: earlier") > PR.protocol_version("old")
    paths = _paths(tmp_path)
    for p in ["v2: earlier", "v10: later"]:
        for r in C.FOLDS:
            _write_run(paths, "B", r, 0, p)
    assert PR.load_all(paths)["B"].protocol == "v10: later"


def test_merge_results_takes_finished_cloud_runs(tmp_path):
    from src.stages import PROTOCOL, merge_results, read_json, write_json
    here, cloud = _paths(tmp_path / "here"), _paths(tmp_path / "cloud")
    _write_run(here, "B", 1, 0, "v0: old")
    _write_run(cloud, "B", 1, 0, PROTOCOL)
    _write_run(cloud, "C", 1, 0, PROTOCOL)
    write_json(here.results / "tuning.json", {"round1": {"W": {"grid": {"1": 0.8}, "chosen": 1.0}}})
    write_json(cloud.results / "tuning.json", {"round1": {"W": {"grid": {"0.5": 0.7, "1": 0.8}, "chosen": 1.0},
                                                           "lr": {"B": {"grid": {"1e-05": 0.9}, "chosen": 1e-5}}}})
    assert merge_results(cloud.results, here.results) == 2
    assert PR.protocol_of(PR.path(here, "B", 1, 0)) == PROTOCOL
    t = read_json(here.results / "tuning.json")["round1"]
    assert len(t["W"]["grid"]) == 2 and t["lr"]["B"]["chosen"] == 1e-5
    assert merge_results(cloud.results, here.results) == 0                # nothing new the second time


def _poison(file):
    """Rewrite a prediction file with one NaN distractor row, as fp16 inference once produced."""
    with np.load(file, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    d["distractor_prob"][0] = np.nan
    np.savez_compressed(file, **d)


def test_nan_predictions_are_refused_redone_and_never_merged(tmp_path):
    from src.stages import PROTOCOL, merge_results
    paths, cloud = _paths(tmp_path / "here"), _paths(tmp_path / "cloud")
    bad = dict(classes=C.CLASSES, protocol=PROTOCOL, info={}, test_y=np.zeros(2, int), test_file=np.zeros(2),
               test_prob=np.full((2, NK), np.nan), noise_prob={}, fsd50k_y=np.zeros(1), fsd50k_file=np.zeros(1),
               fsd50k_prob=np.ones((1, NK)) / NK, distractor_file=np.zeros(1), distractor_category=np.zeros(1),
               distractor_prob=np.ones((1, NK)) / NK)
    with pytest.raises(FloatingPointError):
        PR.save(PR.path(paths, "D32", 1, 0), **bad)                       # never written
    for r in C.FOLDS:
        _write_run(paths, "D32", r, 0, PROTOCOL)
    _poison(PR.path(paths, "D32", 2, 0))
    assert not PR.is_done(PR.path(paths, "D32", 2, 0), PROTOCOL)          # s6 trains it again
    with pytest.raises(FloatingPointError, match="D32_r2_s0"):
        PR.load_all(paths)                                                # evaluation stops loudly
    _write_run(cloud, "D32", 2, 0, PROTOCOL)                              # a good copy replaces it
    _write_run(cloud, "D32", 3, 0, PROTOCOL); _poison(PR.path(cloud, "D32", 3, 0))
    assert merge_results(cloud.results, paths.results) == 1               # the NaN file is not copied
    assert PR.load_all(paths)["D32"].seeds == [0]


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a GPU (float16 autocast)")
def test_predict_recomputes_float16_overflow_in_float32():
    import torch
    from src import train as T

    class Big(torch.nn.Module):                     # logits ~ 3e5 overflow float16 (max 65504) -> NaN
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(2, 3, bias=False)    # autocast runs Linear in float16
            with torch.no_grad():
                self.fc.weight.copy_(torch.tensor([[3e4, 0.0], [-3e4, 0.0], [0.0, 1.0]]))
        def features(self, w):
            return w
        def forward(self, x):
            return self.fc(x)

    X = np.array([[10.0, 0.0], [0.0, 1.0]], np.float32)
    m = Big().to(T.DEVICE)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        raw = torch.softmax(m(torch.from_numpy(X).cuda()).float(), -1)
    assert not torch.isfinite(raw[0]).all() and torch.isfinite(raw[1]).all()    # the case is real
    p = T.predict(m, X)
    assert np.isfinite(p).all() and p[0].argmax() == 0
    assert np.allclose(p[1], raw[1].cpu().numpy())                              # other rows unchanged

# ---- final-model selection -----------------------------------------------------------------------------
def _row(m, recall, score, cpu=100.0):
    return dict(model=m, risk_recall=recall, alarm_score=score, cpu_ms=cpu, macro_f1=0.9,
                eligible=recall >= C.MIN_RISK_RECALL)


def test_selection_prefers_lowest_alarm_score_among_eligible():
    best, runner, met = choose([_row("A", 0.99, 0.50), _row("B", 0.96, 0.30), _row("C", 0.90, 0.10)])
    assert (best["model"], runner["model"], met) == ("B", "A", True)    # C is cheaper but misses too much


def test_selection_tie_goes_to_faster_model():
    best, _, _ = choose([_row("A", 0.99, 0.30, cpu=150), _row("B", 0.99, 0.30, cpu=90)])
    assert best["model"] == "B"


def test_selection_without_eligible_model_takes_highest_recall():
    best, _, met = choose([_row("A", 0.90, 0.2), _row("B", 0.93, 0.6)])
    assert best["model"] == "B" and not met


def _model(alarm_test, alarm_dis):
    """Fake ModelPredictions from alarm decisions: test (seeds, n) and distractors (seeds, d), 0/1."""
    risk, harmless = C.CLASSES.index(C.RISK_CLASSES[0]), BG
    n = alarm_test.shape[1]
    onehot = lambda a: np.eye(NK)[np.where(a, risk, harmless)]
    y = np.array([risk] * (n // 2) + [harmless] * (n - n // 2))
    return SimpleNamespace(classes=list(C.CLASSES), y=y, file=np.array([f"1-{i}-A-0.wav" for i in range(n)]),
                           test=onehot(alarm_test), distractor=onehot(alarm_dis)[:, None].repeat(5, 1))


def test_selection_stability_firm_when_one_model_dominates():
    n, d = 120, 40
    perfect = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(bool)
    good = _model(np.tile(perfect, (5, 1)), np.zeros((5, d), bool))              # recall 1, no false alarms
    noisy = np.tile(perfect, (5, 1)); noisy[:, n // 2::2] = True                  # recall 1, half false alarms
    bad = _model(noisy, np.ones((5, d), bool))
    st = selection_stability({"G": good, "X": bad}, ["G", "X"], n=500)
    assert st["selection_share"]["G"] == 1.0 and st["firm"] and st["winner_per_seed"] == ["G"] * 5


def test_selection_stability_not_firm_for_twin_models():
    rng = np.random.RandomState(0)
    n, d = 200, 80
    risk = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(bool)
    twin = lambda: _model(np.where(risk, rng.rand(5, n) < 0.97, rng.rand(5, n) < 0.2), rng.rand(5, d) < 0.5)
    st = selection_stability({"P": twin(), "Q": twin()}, ["P", "Q"], n=2000)
    assert 0.25 < st["selection_share"]["P"] < 0.75 and not st["firm"]
    assert set(st["candidates"]) == {"P", "Q"}


def test_selection_stability_recall_limit_excludes_model():
    n, d = 120, 40
    half = np.r_[np.ones(n // 4), np.zeros(3 * n // 4)].astype(bool)              # catches half the risk clips
    quiet = _model(np.tile(half, (5, 1)), np.zeros((5, d), bool))
    perfect = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(bool)
    loud = _model(np.tile(perfect, (5, 1)), np.ones((5, d), bool))
    st = selection_stability({"Q": quiet, "L": loud}, ["Q", "L"], n=500)
    assert st["selection_share"]["L"] == 1.0 and st["eligible_share"]["Q"] == 0.0


def _tune(tmp_path, monkeypatch, f):
    from src import stages
    monkeypatch.setattr(stages, "_val_f1", lambda run, code, W, lr, r: f(lr))
    run = stages.Run(paths=_paths(tmp_path), models=["A"], rounds=[1])
    return stages.s5_tune(run)["round1"]["lr"]["A"], run


def test_next_lr_follows_the_1_3_10_ladder():
    from src.stages import next_lr
    assert [next_lr(x) for x in (1e-3, 3e-3, 1e-2, 3e-4)] == [3e-3, 1e-2, 3e-2, 1e-3]


def test_tuning_extends_grid_until_best_is_inside(tmp_path, monkeypatch):
    t, run = _tune(tmp_path, monkeypatch, lambda lr: -abs(np.log10(lr) - np.log10(3e-3)))   # peak at 3e-3
    assert t["chosen"] == 3e-3 and not t["at_grid_edge"]
    assert set(t["grid"]) == {f"{x:g}" for x in C.LR_GRID} | {"0.003", "0.01"}


def test_tuning_flags_learning_rate_still_at_edge_after_extensions(tmp_path, monkeypatch):
    t, run = _tune(tmp_path, monkeypatch, lambda lr: lr)                  # higher lr always better
    assert len(t["grid"]) == len(C.LR_GRID) + C.LR_MAX_EXTENSIONS and t["at_grid_edge"]
    assert "WARNING" in (run.paths.results / "logs" / "s5_tune.log").read_text(encoding="utf-8")


def test_tuning_does_not_extend_when_best_is_inside(tmp_path, monkeypatch):
    t, _ = _tune(tmp_path, monkeypatch, lambda lr: -abs(np.log10(lr) - np.log10(3e-5)))
    assert t["chosen"] == 3e-5 and len(t["grid"]) == len(C.LR_GRID) and not t["at_grid_edge"]


def test_selection_optimism_positive_when_choosing_among_equal_models():
    rng = np.random.RandomState(1)
    n, d = 200, 80
    risk = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(bool)
    equal = lambda: _model(np.where(risk, rng.rand(5, n) < 0.99, rng.rand(5, n) < 0.3), rng.rand(5, d) < 0.6)
    preds = {k: equal() for k in "PQRS"}
    o = selection_optimism(preds, list(preds), n=300)
    assert o["alarm_score"] > 0          # the best-looking of equal models looks better than it is


def test_selection_optimism_zero_for_single_dominant_model():
    n, d = 120, 40
    perfect = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(bool)
    good = _model(np.tile(perfect, (5, 1)), np.zeros((5, d), bool))
    bad = _model(np.tile(perfect, (5, 1)), np.ones((5, d), bool))
    o = selection_optimism({"G": good, "X": bad}, ["G", "X"], n=100)
    assert o["alarm_score"] == 0 and o["risk_recall"] == 0
