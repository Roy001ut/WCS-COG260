import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import wcs_stats as S
import wcs_store as ST


def test_holm_known():
    got = S.holm([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(got, [0.04, 0.09, 0.09, 0.5])


def test_holm_capped_monotone():
    got = S.holm([0.6, 0.6, 1.0])
    assert (got <= 1).all() and np.allclose(got, [1.0, 1.0, 1.0])


def _synthetic(mu, n_lang=50, n_spk=5, sd=0.05, seed=1):
    rng = np.random.default_rng(seed)
    rows = [(l, s, rng.normal(mu, sd)) for l in range(n_lang) for s in range(n_spk)]
    return pd.DataFrame(rows, columns=["lnum", "spkr", "delta"])


def test_bootstrap_ci_covers_known_mean():
    lo, hi = S.cluster_bootstrap(_synthetic(0.1), n=2000)
    assert lo < 0.1 < hi and lo > 0


def test_signflip_null():
    df = _synthetic(0.0)
    df["delta"] -= S.language_mean(df).mean()
    assert S.signflip_p(df, n=2000) > 0.2


def test_signflip_detects_effect():
    assert S.signflip_p(_synthetic(0.1), n=2000) < 0.01


def test_single_speaker_language():
    df = pd.concat([_synthetic(0.1, n_lang=10), pd.DataFrame({"lnum": [99], "spkr": [1], "delta": [0.2]})])
    lo, hi = S.cluster_bootstrap(df, n=500)
    assert np.isfinite([lo, hi]).all()


def _fake(run, model, bits, scored):
    n = len(bits)
    part = {"cnum": np.arange(n), "y": np.zeros(n, int), "fold": np.zeros(n, int), "K": np.array(2),
            "eps": np.array([1e-5]), "scored": scored, "theta": np.array([[1.0]]),
            "outer": np.array([bits], np.float32), "inner": np.zeros((1, 1, 1)),
            "choice": np.array([[0, 0]])}
    ST.save_result(ST.result_path(run, "random", model, 1, 1), part)


def test_speaker_delta_pairs_chips():
    with tempfile.TemporaryDirectory() as d:
        run = Path(d)
        rng = np.random.default_rng(0)
        p = rng.uniform(0.2, 0.9, 150)
        scored = np.ones(150, bool)
        scored[:10] = False
        _fake(run, "A", np.log2(p), scored)
        _fake(run, "B", np.log2(p / 2), scored)          # A - B = exactly 1 bit before lapse
        df = S.speaker_delta(run, "random", "A", "B", min_scored=100)
        assert len(df) == 1 and df.n.iloc[0] == 140
        assert abs(df.delta.iloc[0] - 1.0) < 1e-3 and df.se_paired.iloc[0] < 1e-3
        assert len(S.speaker_delta(run, "random", "A", "B", min_scored=141)) == 0


def _verdict_tables(main, f20=None):
    cols = ["scheme", "comparison", "delta", "lo", "hi", "p_holm"]
    stats = pd.DataFrame([("random", "D-lang - D-cent", *main), ("blocked", "D-lang - D-cent", 0.5, 0.4, 0.6, 0.001)], columns=cols)
    lc = pd.DataFrame([("random_f20", "D-lang - D-cent", *f20)] if f20 else [], columns=cols)
    return stats, lc


def test_d4_verdict_rules():
    sig_pos, sig_neg, ns = (0.02, 0.01, 0.03, 0.004), (-0.02, -0.03, -0.01, 0.004), (0.01, -0.01, 0.03, 0.30)
    assert S.d4_verdict(*_verdict_tables(sig_pos)) == "H1 supported"
    assert S.d4_verdict(*_verdict_tables(sig_neg)) == "consistent with H3"
    assert S.d4_verdict(*_verdict_tables(ns, sig_pos)) == "weaker H1 (20% learning curve only)"
    assert S.d4_verdict(*_verdict_tables(ns, sig_neg)) == "no evidence for H1"
    assert S.d4_verdict(*_verdict_tables(ns)) == "no evidence for H1"
    # CI excludes 0 but Holm p not < .05 -> not significant (blocked row must be ignored)
    assert S.d4_verdict(*_verdict_tables((0.02, 0.001, 0.04, 0.06))) == "no evidence for H1"
