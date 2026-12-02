import dataclasses

import numpy as np

import wcs_cv as CV
import wcs_models as M
from common import speakers, speaker_where

SMALL = M.Grids(sigma=np.array([8.0, 20.0]), h=np.array([4.0, 11.0]),
                lam=np.array([1.0, 100.0]), s=np.array([0.0, 1 / 20 ** 2]),
                eps=np.array([1e-4, 1e-2, 0.1]))


def _specs(names=("G-cent", "E-kde", "D-cent")):
    allspecs = M.make_specs(SMALL)
    return {n: allspecs[n] for n in names}


def _sp():
    return speaker_where(lambda s: len(s.y) >= 300)


def test_shapes():
    sp, chips = _sp(), speakers()[1]
    n = len(sp.y)
    for scheme, nf in (("random", 5), ("blocked", 10)):
        res = CV.evaluate(sp, scheme, chips, _specs(), SMALL.eps)
        assert res["cnum"].shape == res["y"].shape == res["fold"].shape == res["scored"].shape == (n,)
        assert res["fold"].max() == nf - 1
        for m, spec in _specs().items():
            nt = len(spec.grid)
            assert res[f"{m}|theta"].shape[0] == nt
            assert res[f"{m}|outer"].shape == (nt, n) and res[f"{m}|outer"].dtype == np.float32
            assert res[f"{m}|inner"].shape == (nf, nt, len(SMALL.eps))
            assert res[f"{m}|choice"].shape == (nf, 2)


def test_chosen_bits_matches_direct():
    sp, chips = _sp(), speakers()[1]
    specs = _specs()
    res = CV.evaluate(sp, "random", chips, specs, SMALL.eps)
    f = 2
    test = (res["fold"] == f) & res["scored"]
    train = res["fold"] != f
    for m, spec in specs.items():
        ti, ei = res[f"{m}|choice"][f]
        lp = spec.predict(spec.grid[ti], sp, sp.X[train], sp.y[train], sp.X[test])
        direct = M.picked(M.with_lapse(lp, SMALL.eps[ei]), sp.y[test]) / M.LOG2
        got = CV.chosen_bits(res, m)[test]
        assert np.abs(direct - got).max() < 1e-5, m


def test_no_test_leak():
    sp, chips = _sp(), speakers()[1]
    specs = _specs()
    res = CV.evaluate(sp, "blocked", chips, specs, SMALL.eps)
    f = 3
    test = np.flatnonzero(res["fold"] == f)
    y2 = sp.y.copy()
    y2[test] = (y2[test] + 1) % len(sp.words)          # every test answer changed
    sp2 = dataclasses.replace(sp, y=y2)
    res2 = CV.evaluate(sp2, "blocked", chips, specs, SMALL.eps)
    for m in specs:
        assert np.array_equal(res[f"{m}|inner"][f], res2[f"{m}|inner"][f]), m
        assert np.array_equal(res[f"{m}|choice"][f], res2[f"{m}|choice"][f]), m


def test_unscored_are_nan():
    sp, chips = _sp(), speakers()[1]
    res = CV.evaluate(sp, "random", chips, _specs(), SMALL.eps, train_share=0.2)
    for m in _specs():
        out = res[f"{m}|outer"]
        assert np.array_equal(np.isnan(out).all(0), ~res["scored"]), m
        assert not np.isnan(out[:, res["scored"]]).any(), m


def test_k2_speaker_runs():
    k2 = [s for s in speakers()[0] if len(s.words) == 2]
    for sp in (min(k2, key=lambda s: len(s.y)), max(k2, key=lambda s: len(s.y))):
        _check_k2(sp)


def _check_k2(sp):
    res = CV.evaluate(sp, "random", speakers()[1], _specs(), SMALL.eps, train_share=0.2)
    for m in _specs():
        b = CV.chosen_bits(res, m)
        assert np.isfinite(b[res["scored"]]).all(), m


def test_blocked_train_share_raises():
    try:
        CV.evaluate(_sp(), "blocked", speakers()[1], _specs(), SMALL.eps, train_share=0.2)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def _fold_without_inner_val():
    """A real (speaker, blocked fold) where test chips pass the >=3 rule but no
    inner validation chip does."""
    chips = speakers()[1]
    for sp in speakers()[0]:
        labels = CV.outer_folds(sp, "blocked", chips)
        ids = np.unique(labels)
        for fi, f in enumerate(ids):
            train = labels != f
            ok = ~train & (np.bincount(sp.y[train], minlength=len(sp.words))[sp.y] >= M.MIN_TRAIN)
            if ok.any() and not CV.inner_splits(sp, train, "blocked", f, chips, 0):
                return sp, fi
    raise AssertionError("no such fold found")


def test_fold_without_inner_val_is_unscored():
    sp, fi = _fold_without_inner_val()
    res = CV.evaluate(sp, "blocked", speakers()[1], _specs(("G-cent",)), SMALL.eps)
    assert not res["scored"][res["fold"] == fi].any()
