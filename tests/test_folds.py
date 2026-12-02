import numpy as np

import wcs_cv as CV
from common import speakers, speaker_where


def _big():
    return speaker_where(lambda s: len(s.y) >= 300)


def _strip_of(sp, chips):
    info = chips.set_index("cnum").loc[sp.cnum]
    col = info["col"].to_numpy()
    return np.where(col > 0, (col - 1) // 4, -1)


def test_blocked_inner_distinct():
    sp, chips = _big(), speakers()[1]
    outer = CV.outer_folds(sp, "blocked", chips)
    strip = _strip_of(sp, chips)
    for f in range(10):
        train = outer != f
        inner = CV.inner_folds(sp, train, "blocked", f, chips, seed=0)
        st = strip[train]
        used = []
        for j in range(5):
            chrom = st[(inner == j) & (st >= 0)]
            assert len(chrom) > 0, (f, j)
            assert len(set(chrom)) == 1, (f, j, set(chrom))
            used.append(int(chrom[0]))
        assert len(set(used)) == 5 and f not in used, (f, used)


def test_inner_disjoint_from_test():
    sp, chips = _big(), speakers()[1]
    for scheme in ("random", "blocked"):
        outer = CV.outer_folds(sp, scheme, chips)
        for f in np.unique(outer):
            train = outer != f
            inner = CV.inner_folds(sp, train, scheme, f, chips, seed=0)
            assert len(inner) == train.sum()
            # inner labels index training chips only, so test chips can't be in them
            assert set(np.unique(inner)) <= {-1, 0, 1, 2, 3, 4}


def test_random_inner_covers_train():
    sp, chips = _big(), speakers()[1]
    outer = CV.outer_folds(sp, "random", chips)
    train = outer != 0
    inner = CV.inner_folds(sp, train, "random", 0, chips, seed=0)
    assert (inner >= 0).all()
    assert set(np.unique(inner)) == {0, 1, 2, 3, 4}


def test_subsample_size_and_strata():
    sp = speaker_where(lambda s: len(s.y) == 320) if any(len(s.y) == 320 for s in speakers()[0]) else _big()
    train = np.ones(len(sp.y), bool)
    n_target = round(0.2 * len(sp.y))
    keep = CV.subsample_train(sp.y, train, n_target, seed=3)
    assert keep.sum() == n_target
    assert not (keep & ~train).any()
    counts = np.bincount(sp.y, minlength=len(sp.words))
    kept = np.bincount(sp.y[keep], minlength=len(sp.words))
    assert (kept[counts >= 5] >= 1).all()


def test_subsample_deterministic():
    sp = _big()
    train = np.arange(len(sp.y)) % 5 != 0
    a = CV.subsample_train(sp.y, train, 60, seed=7)
    b = CV.subsample_train(sp.y, train, 60, seed=7)
    assert (a == b).all()


def test_subsample_target_below_word_count():
    y = np.array([0, 1, 1])
    keep = CV.subsample_train(y, np.ones(3, bool), 1, seed=0)
    assert keep.sum() == 2 and set(y[keep]) == {0, 1}
