import numpy as np, wcs_models as M
CUR = {}
def select(make_logp, grid, X, y, K, seed):
    if CUR["scheme"] == "blocked":
        lab = np.array([CUR["strip"][tuple(r)] for r in X])
    else:
        lab = M.random_folds(y, 5, seed + 1)
    tot = np.zeros((len(grid), len(M.EPS_GRID)))
    for f in np.unique(lab):
        te, tr = lab == f, lab != f
        ok = te & (np.bincount(y[tr], minlength=K)[y] >= M.MIN_TRAIN)
        if not ok.any(): continue
        for i, th in enumerate(grid):
            lp = make_logp(th, X[tr], y[tr], X[ok], K)
            for j, e in enumerate(M.EPS_GRID):
                tot[i, j] += M.picked(M.with_lapse(lp, e), y[ok]).sum()
    i, j = np.unravel_index(tot.argmax(), tot.shape)
    return grid[i], M.EPS_GRID[j]
M._select = select
