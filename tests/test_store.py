import tempfile
from pathlib import Path

import numpy as np

import wcs_cv as CV
import wcs_store as ST
from common import speakers, speaker_where
from test_evaluate import SMALL, _specs


def _res():
    sp = speaker_where(lambda s: len(s.y) >= 300)
    return sp, CV.evaluate(sp, "random", speakers()[1], _specs(), SMALL.eps)


def test_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.npz"
        res = {"a": np.array([1.0, -np.inf, np.nan]), "K": np.array(3)}
        ST.save_result(p, res)
        back = ST.load_result(p)
        assert np.array_equal(back["a"], res["a"], equal_nan=True)
        assert int(back["K"]) == 3


def test_split_by_model():
    sp, res = _res()
    parts = ST.split_by_model(res)
    assert set(parts) == set(_specs())
    for m, part in parts.items():
        assert np.array_equal(part["fold"], res["fold"])
        assert np.array_equal(part["scored"], res["scored"])
        assert np.array_equal(part["outer"], res[f"{m}|outer"], equal_nan=True)


def test_tmp_not_done():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.npz"
        p.with_suffix(".tmp.npz").write_bytes(b"partial")
        assert not ST.is_done(p)
        p.write_bytes(b"not a zip")
        assert not ST.is_done(p)


def test_summary_bits():
    sp, res = _res()
    with tempfile.TemporaryDirectory() as d:
        run = Path(d)
        for m, part in ST.split_by_model(res).items():
            ST.save_result(ST.result_path(run, "random", m, sp.lnum, sp.spkr), part)
        df = ST.summarize(run, "random")
        for m in _specs():
            row = df[(df.model == m) & (df.lnum == sp.lnum) & (df.spkr == sp.spkr)].iloc[0]
            assert np.isclose(row.bits, np.nanmean(CV.chosen_bits(res, m)))
            assert row.n_scored == res["scored"].sum()
        assert (run / "summary_random.csv").exists()
