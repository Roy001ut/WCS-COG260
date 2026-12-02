"""Nested cross-validation for the WCS models (design: docs/2026-12-02-design-decisions.md).

Outer folds score models; inner 5-fold CV inside each outer training set picks
hyperparameters and the lapse eps (E1). The inner split uses the same kind of
split as the outer one: random -> random, blocked -> held-out hue strips.
"""
import numpy as np

import wcs_models as M

N_INNER = 5


# ----------------------------------------------------------------------------
# Folds
# ----------------------------------------------------------------------------
def outer_folds(sp, scheme, chips, seed=0):
    if scheme == "random":
        return M.random_folds(sp.y, 5, seed)
    if scheme == "blocked":
        return M.blocked_folds(sp.cnum, chips)
    raise ValueError(scheme)


def inner_folds(sp, train_mask, scheme, outer_label, chips, seed):
    """Inner fold label (0..4) for each training chip, or -1 = always train.

    blocked: the 9 hue strips left after removing the outer test strip, in hue
    order starting just after it; inner fold j holds the strip at position 2j
    (5 evenly spread strips, each 4 columns wide like the outer test strip).
    Achromatic training chips (column 0) are dealt to folds 0..4 by row order.
    """
    if scheme == "random":
        return M.random_folds(sp.y[train_mask], N_INNER, seed + 1)
    if scheme != "blocked":
        raise ValueError(scheme)
    info = chips.set_index("cnum").loc[sp.cnum[train_mask]]
    col = info["col"].to_numpy()
    row = info["row"].to_numpy()
    out = np.full(len(col), -1)
    remaining = [(outer_label + 1 + i) % 10 for i in range(9)]
    strip = (col - 1) // 4
    for j in range(N_INNER):
        out[(col > 0) & (strip == remaining[2 * j])] = j
    achro = np.flatnonzero(col == 0)
    for k, i in enumerate(achro[np.argsort(row[achro], kind="stable")]):
        out[i] = k % N_INNER
    return out


def subsample_train(y, train_mask, n_target, seed):
    """Keep exactly n_target training chips, stratified by word (each word
    present keeps >= 1). Returns a boolean mask over all chips."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(train_mask)
    n_target = int(min(n_target, len(idx)))
    words, counts = np.unique(y[idx], return_counts=True)
    quota = np.maximum(1, np.round(n_target * counts / counts.sum()).astype(int))
    quota = np.minimum(quota, counts)
    keep = []
    spare = []
    for w, q in zip(words, quota):
        c = rng.permutation(idx[y[idx] == w])
        keep.append(c[:q])
        spare.append(c[q:])
    keep = np.concatenate(keep)
    spare = np.concatenate(spare)
    if len(keep) > n_target:                      # drop from words with > 1 kept
        wk = y[keep]
        while len(keep) > n_target:
            cnt = np.bincount(wk, minlength=y.max() + 1)
            cand = np.flatnonzero(cnt[wk] > 1)
            i = rng.choice(cand)
            keep, wk = np.delete(keep, i), np.delete(wk, i)
    elif len(keep) < n_target:
        keep = np.concatenate([keep, rng.choice(spare, n_target - len(keep), replace=False)])
    mask = np.zeros(len(y), bool)
    mask[keep] = True
    return mask
