import numpy as np

import wcs_full_fit as FF
import wcs_models as M
from common import speaker_where
from test_evaluate import SMALL


def _sp():
    return speaker_where(lambda s: len(s.y) >= 300)


def test_rows_sum_to_one():
    sp = _sp()
    spec = M.make_specs(SMALL)["E-kde"]
    theta, eps, P = FF.select_and_fit(sp, spec, SMALL.eps)
    assert P.shape == (len(sp.y), len(sp.words))
    assert np.allclose(P.sum(1), 1)


def test_matches_predict_at_theta():
    sp = _sp()
    spec = M.make_specs(SMALL)["D-0"]
    theta, eps, P = FF.select_and_fit(sp, spec, SMALL.eps)
    lp = M.with_lapse(spec.predict(theta, sp, sp.X, sp.y, sp.X), eps)
    assert np.allclose(np.exp(lp), P)
    assert tuple(theta) in [tuple(t) for t in spec.grid] and eps in SMALL.eps
