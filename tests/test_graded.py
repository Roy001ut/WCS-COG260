import numpy as np
import pandas as pd

import wcs_graded as G
from common import speakers


def test_entropy_known():
    assert np.isclose(G.entropy(np.array(["r", "r", "o", "o"])), 1.0)
    assert G.entropy(np.array(["r", "r"])) == 0.0


def test_d_boundary_zero_neighbour():
    pts = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    d = G.boundary_distance(pts, np.array(["a", "a", "b", "b"]))
    assert np.allclose(d, [2, 1, 1, 2])


def test_focus_distance_nearest_any_word():
    pts = np.array([[0.0, 0, 0], [10, 0, 0]])
    foci = np.array([[2.0, 0, 0], [7, 0, 0]])
    assert np.allclose(G.focus_distance(pts, foci), [2, 3])


def test_simulated_entropy_deterministic_model():
    # two speakers, two chips, one-hot predictions: speaker 0 says w0 on both,
    # speaker 1 says w1 on chip 0 and w0 on chip 1
    P = [np.array([[1.0, 0], [1, 0]]), np.array([[0.0, 1], [1, 0]])]
    cn = [np.array([5, 6]), np.array([5, 6])]
    words = [np.array(["a", "b"]), np.array(["a", "b"])]
    h = G.simulate_entropy_from(P, cn, words, reps=10, seed=0)
    assert np.isclose(h[5], 1.0) and np.isclose(h[6], 0.0)


def test_fit_mixed_recovers_slope():
    rng = np.random.default_rng(0)
    rows = []
    for l in range(30):
        u = rng.normal(0, 0.2)
        for _ in range(40):
            a, b = rng.uniform(0, 30), rng.uniform(0, 30)
            rows.append((l, a, b, 0.5 + u + 0.03 * a - 0.01 * b + rng.normal(0, 0.1)))
    df = pd.DataFrame(rows, columns=["lnum", "d_focus", "d_boundary", "entropy"])
    res = G.fit_mixed(df)
    assert abs(res.params["d_focus"] - 0.03) < 0.005
    assert abs(res.params["d_boundary"] + 0.01) < 0.005


_REAL = []


def _real_table():
    if not _REAL:
        from wcs_load import load_terms
        sps, _, lab = speakers()
        _REAL.append(G.language_table(sps, load_terms(), lab))
    return _REAL[0]


def _healthy(fit):
    return fit.converged and np.isfinite(fit.llf) and np.all(np.isfinite(fit.bse_fe))


def test_fit_mixed_real_data_is_not_degenerate():
    # lbfgs returned llf=inf, group var 0, NaN intercept SE on the full WCS table
    fit = G.fit_mixed(_real_table())
    assert _healthy(fit) and float(fit.cov_re.iloc[0, 0]) > 0.01


def test_fit_mixed_slopes_real_data_converges():
    # bfgs stopped at the start values (not converged) for the random-slope model
    assert _healthy(G.fit_mixed(_real_table(), slopes=True))
