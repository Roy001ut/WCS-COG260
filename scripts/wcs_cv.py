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
            if len(cand) == 0:                    # one chip per word already: stop
                break
            i = rng.choice(cand)
            keep, wk = np.delete(keep, i), np.delete(wk, i)
    elif len(keep) < n_target:
        keep = np.concatenate([keep, rng.choice(spare, n_target - len(keep), replace=False)])
    mask = np.zeros(len(y), bool)
    mask[keep] = True
    return mask


# ----------------------------------------------------------------------------
# Evaluation of one speaker
# ----------------------------------------------------------------------------
def _lapsed_sum(pv, eps_grid, K):
    """Sum over chips of log((1-e) p + e/K) for each e; pv = log p (nats)."""
    return np.logaddexp(np.log1p(-eps_grid)[None] + pv[:, None],
                        np.log(eps_grid / K)[None]).sum(0)


def inner_splits(sp, train_mask, scheme, outer_label, chips, seed):
    """[(inner train idx, inner validation idx)] for the inner folds that have
    at least one validation chip whose word keeps >= MIN_TRAIN inner training
    chips. Shared by every model, so all models are selected on the same chips."""
    y, K = sp.y, len(sp.words)
    tr_idx = np.flatnonzero(train_mask)
    inner = inner_folds(sp, train_mask, scheme, outer_label, chips, seed)
    splits = []
    for j in range(N_INNER):
        itr, iva = tr_idx[inner != j], tr_idx[inner == j]
        nin = np.bincount(y[itr], minlength=K)
        iva = iva[nin[y[iva]] >= M.MIN_TRAIN]
        if len(iva):
            splits.append((itr, iva))
    return splits


def evaluate(sp, scheme, chips, specs, eps_grid, seed=0, train_share=None,
             counts=None, own_terms=None):
    """Nested CV for one speaker. See the plan, Task 3, for the returned arrays.

    Keys: cnum, y, fold (position 0..n_folds-1), K, eps, scored, and per model
    m: m|theta, m|outer (log2 p of the observed word, no lapse; NaN if not
    scored), m|inner (n_folds, n_theta, n_eps summed inner log-lik, with
    lapse), m|choice (n_folds, 2 = theta index, eps index). R-cons|outer when
    counts is given.
    """
    if train_share is not None and scheme != "random":
        raise ValueError("learning curve runs only under random CV")
    eps_grid = np.asarray(eps_grid, float)
    y, X, K, n = sp.y, sp.X, len(sp.words), len(sp.y)
    labels = outer_folds(sp, scheme, chips, seed)
    fold_ids = np.unique(labels)
    fold = np.searchsorted(fold_ids, labels)
    nf, ne = len(fold_ids), len(eps_grid)
    res = {"cnum": sp.cnum, "y": y, "fold": fold, "K": np.array(K), "eps": eps_grid,
           "scored": np.zeros(n, bool)}
    for m, spec in specs.items():
        res[f"{m}|theta"] = np.array(spec.grid, float)
        res[f"{m}|outer"] = np.full((len(spec.grid), n), np.nan, np.float32)
        res[f"{m}|inner"] = np.zeros((nf, len(spec.grid), ne))
        res[f"{m}|choice"] = np.zeros((nf, 2), int)

    for fi, f in enumerate(fold_ids):
        test = labels == f
        train = ~test
        if train_share is not None:
            train = subsample_train(y, train, round(train_share * n), seed * 1000 + fi)
        ntr = np.bincount(y[train], minlength=K)
        ok = test & (ntr[y] >= M.MIN_TRAIN)
        splits = inner_splits(sp, train, scheme, f, chips, seed)
        if not splits:              # nothing to select on: leave the fold unscored
            ok[:] = False
        res["scored"] |= ok
        for m, spec in specs.items():
            inn = res[f"{m}|inner"][fi]
            for ti, th in enumerate(spec.grid):
                for itr, iva in splits:
                    lp = spec.predict(th, sp, X[itr], y[itr], X[iva])
                    inn[ti] += _lapsed_sum(M.picked(lp, y[iva]), eps_grid, K)
                if ok.any():
                    lp = spec.predict(th, sp, X[train], y[train], X[ok])
                    res[f"{m}|outer"][ti, ok] = M.picked(lp, y[ok]) / M.LOG2
            res[f"{m}|choice"][fi] = np.unravel_index(np.argmax(inn), inn.shape)

    if counts is not None:
        out = np.full(n, np.nan)
        sc = res["scored"]
        lp = M.r_cons_logp(sp, sp.cnum[sc], counts, own_terms)
        out[sc] = M.picked(lp, y[sc]) / M.LOG2
        res["R-cons|outer"] = out
    return res


def chosen_bits(res, model):
    """Per-chip held-out log2 p (with lapse) at each fold's chosen (theta, eps)."""
    outer = res[f"{model}|outer"].astype(float)
    ch = res[f"{model}|choice"]
    ti, ei = ch[res["fold"], 0], ch[res["fold"], 1]
    eps = res["eps"][ei]
    K = int(res["K"])
    p = 2.0 ** outer[ti, np.arange(outer.shape[1])]
    out = np.log2((1 - eps) * p + eps / K)
    out[~res["scored"]] = np.nan
    return out
