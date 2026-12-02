import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import run_cv
import wcs_store as ST
from common import speakers
from test_evaluate import SMALL


def _setup(d):
    d = Path(d)
    sps = [s for s in speakers()[0] if len(s.y) >= 300][:2]
    pd.DataFrame({"lnum": [s.lnum for s in sps], "spkr": [s.spkr for s in sps]}).to_csv(d / "s.csv", index=False)
    g = {k: getattr(SMALL, k).tolist() for k in ("sigma", "h", "lam", "s", "eps")}
    (d / "g.json").write_text(json.dumps(g))
    return sps, d


def _args(d, models, schemes="random"):
    return ["--sample", str(d / "s.csv"), "--schemes", schemes, "--models", models,
            "--out", str(d / "run"), "--workers", "1", "--grids", str(d / "g.json")]


def test_resume():
    with tempfile.TemporaryDirectory() as d:
        sps, d = _setup(d)
        run_cv.main(_args(d, "G-cent"))
        p0 = ST.result_path(d / "run", "random", "G-cent", sps[0].lnum, sps[0].spkr)
        p1 = ST.result_path(d / "run", "random", "G-cent", sps[1].lnum, sps[1].spkr)
        t0 = p0.stat().st_mtime_ns
        p1.unlink()
        p1.with_suffix(".tmp.npz").write_bytes(b"partial")
        run_cv.main(_args(d, "G-cent"))
        assert p0.stat().st_mtime_ns == t0
        assert ST.is_done(p1)
        assert (d / "run" / "grids.json").exists()
        assert (d / "run" / "summary_random.csv").exists()


def test_add_model_later():
    with tempfile.TemporaryDirectory() as d:
        sps, d = _setup(d)
        run_cv.main(_args(d, "G-cent"))
        p = ST.result_path(d / "run", "random", "G-cent", sps[0].lnum, sps[0].spkr)
        t0 = p.stat().st_mtime_ns
        run_cv.main(_args(d, "G-cent,G-focus"))
        assert p.stat().st_mtime_ns == t0
        q = ST.result_path(d / "run", "random", "G-focus", sps[0].lnum, sps[0].spkr)
        assert np.array_equal(ST.load_result(p)["fold"], ST.load_result(q)["fold"])


def test_lc_requires_models():
    with tempfile.TemporaryDirectory() as d:
        sps, d = _setup(d)
        try:
            run_cv.main(_args(d, "all", schemes="random_f20"))
        except SystemExit as e:
            assert e.code != 0
            return
        raise AssertionError("expected an error")


def test_resume_refuses_other_grids():
    with tempfile.TemporaryDirectory() as d:
        sps, d = _setup(d)
        run_cv.main(_args(d, "G-cent"))
        g = json.loads((d / "g.json").read_text())
        g["sigma"] = [5.0, 50.0]
        (d / "g2.json").write_text(json.dumps(g))
        args = _args(d, "G-cent")
        args[args.index("--grids") + 1] = str(d / "g2.json")
        try:
            run_cv.main(args)
        except SystemExit as e:
            assert e.code != 0
        else:
            raise AssertionError("expected refusal")
        # without --grids, the run folder's own grids are reused
        no_g = _args(d, "G-cent")[:-2]
        run_cv.main(no_g)
        assert json.loads((d / "run" / "grids.json").read_text())["sigma"] == [8.0, 20.0]
