import tempfile
from pathlib import Path

import numpy as np

import grid_check as GC
import wcs_store as ST


def _write(run, model, theta, eps, choice):
    part = {"cnum": np.arange(3), "y": np.zeros(3, int), "fold": np.array([0, 1, 1]),
            "K": np.array(2), "eps": np.array(eps), "scored": np.ones(3, bool),
            "theta": np.array(theta), "outer": np.zeros((len(theta), 3), np.float32),
            "inner": np.zeros((2, len(theta), len(eps))), "choice": np.array(choice)}
    ST.save_result(ST.result_path(run, "random", model, 1, 1), part)


def test_off_ends_marked():
    with tempfile.TemporaryDirectory() as d:
        run = Path(d)
        _write(run, "D-cent", [[1.0, 0.0], [1.0, 0.01]], [1e-5, 0.1], [[0, 0], [1, 1]])
        df = GC.boundary_report(run, "random")
        off = df[df.off_end]
        assert set(zip(off.param, off.end)) == {("s", "low"), ("eps", "low")}
        row = df[(df.param == "s") & (df.end == "high")].iloc[0]
        assert np.isclose(row.share, 0.5)
