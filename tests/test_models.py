import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import wcs_models as M
from common import speakers, speaker_where


def _fit_softmax_lbfgs(X, y, K, T, lam, b_ridge=1e-4):
    """The old L-BFGS fit, kept here as a reference."""
    Y = np.eye(K)[y]
    T0 = np.nan_to_num(T)

    def obj(theta):
        W, b = theta[:3 * K].reshape(K, 3), theta[3 * K:]
        Z = X @ W.T + b
        lp = Z - logsumexp(Z, axis=1, keepdims=True)
        G = np.exp(lp) - Y
        D = W - T0
        val = -(lp * Y).sum() + lam * (D ** 2).sum() + b_ridge * (b ** 2).sum()
        return val, np.concatenate([(G.T @ X + 2 * lam * D).ravel(), G.sum(0) + 2 * b_ridge * b])

    res = minimize(obj, np.zeros(4 * K), jac=True, method="L-BFGS-B",
                   options={"maxiter": 20000, "gtol": 1e-10, "ftol": 1e-15})
    return res.x[:3 * K].reshape(K, 3), res.x[3 * K:]


def _probs(X, W, b):
    Z = X @ W.T + b
    return np.exp(Z - logsumexp(Z, axis=1, keepdims=True))


def test_newton_matches_lbfgs():
    for sp in speakers()[0][:5]:
        K = len(sp.words)
        T = np.zeros((K, 3))
        W, b = M.fit_softmax(sp.X, sp.y, K, T, 100.0)
        W2, b2 = _fit_softmax_lbfgs(sp.X, sp.y, K, T, 100.0)
        assert np.abs(_probs(sp.X, W, b) - _probs(sp.X, W2, b2)).max() < 1e-4


def test_newton_converges_small_lambda():
    sp = speaker_where(lambda s: np.bincount(s.y).min() <= 2)
    K = len(sp.words)
    W, b, info = M.fit_softmax(sp.X, sp.y, K, np.zeros((K, 3)), 0.1, return_info=True)
    assert info["grad_max"] < 1e-6, info


def test_specs_rows_normalised():
    sp = speakers()[0][0]
    specs = M.make_specs(M.DEFAULT_GRIDS)
    tr = np.arange(len(sp.y)) % 5 != 0
    for name, spec in specs.items():
        for th in (spec.grid[0], spec.grid[-1]):
            lp = spec.predict(th, sp, sp.X[tr], sp.y[tr], sp.X[~tr])
            assert lp.shape == ((~tr).sum(), len(sp.words)), name
            assert np.allclose(logsumexp(lp, axis=1), 0, atol=1e-9), (name, th)


def test_missing_word_minus_inf():
    sp = speaker_where(lambda s: np.isnan(s.lang_focus[:, 0]).any())
    w = int(np.flatnonzero(np.isnan(sp.lang_focus[:, 0]))[0])
    spec = M.make_specs(M.DEFAULT_GRIDS)["G-lang"]
    lp = spec.predict(spec.grid[0], sp, sp.X, sp.y, sp.X)
    assert np.all(np.isneginf(lp[:, w]))
    assert np.all(np.isfinite(M.with_lapse(lp, 1e-5)))


def test_kde_mean_vs_sum():
    Xf = np.zeros((10, 3))
    yf = np.array([0] + [1] * 9)
    Xe = np.zeros((1, 3))
    p_sum = np.exp(M.kde_logp(Xe, Xf, yf, 5.0, 2))
    p_mean = np.exp(M.kde_logp(Xe, Xf, yf, 5.0, 2, norm="mean"))
    assert np.isclose(p_sum[0, 1], 0.9)
    assert np.isclose(p_mean[0, 1], 0.5)


def test_s_zero_equals_d0():
    sp = speakers()[0][0]
    specs = M.make_specs(M.DEFAULT_GRIDS)
    tr = np.arange(len(sp.y)) % 5 != 0
    a = specs["D-cent"].predict((10.0, 0.0), sp, sp.X[tr], sp.y[tr], sp.X[~tr])
    b = specs["D-0"].predict((10.0, 0.0), sp, sp.X[tr], sp.y[tr], sp.X[~tr])
    assert np.abs(a - b).max() < 1e-8
