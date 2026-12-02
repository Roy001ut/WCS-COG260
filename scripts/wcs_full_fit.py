"""Full predicted distributions for descriptive figures (Fig 1, Fig 4 model curves).

Parameters are reselected on all of a speaker's chips with the same inner
random 5-fold procedure as E1, then the model is fitted on all chips
(Roy approved 2026-12-02). Not used for the model comparison.

python scripts/wcs_full_fit.py --models G-focus,E-kde,D-0 [--sample all] [--workers 10]
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

import run_cv  # noqa: E402
import wcs_cv as CV  # noqa: E402
import wcs_models as M  # noqa: E402
import wcs_store as ST  # noqa: E402
from wcs_load import ROOT  # noqa: E402

OUT = ROOT / "outputs" / "cv" / "fullfit"
_STATE = {}


def select_and_fit(sp, spec, eps_grid, seed=0):
    """Returns (theta, eps, P) with P (n_chips, K) probabilities incl. lapse."""
    eps_grid = np.asarray(eps_grid, float)
    K = len(sp.words)
    allchips = np.ones(len(sp.y), bool)
    splits = CV.inner_splits(sp, allchips, "random", 0, None, seed)
    score = np.zeros((len(spec.grid), len(eps_grid)))
    for ti, th in enumerate(spec.grid):
        for itr, iva in splits:
            lp = spec.predict(th, sp, sp.X[itr], sp.y[itr], sp.X[iva])
            score[ti] += CV._lapsed_sum(M.picked(lp, sp.y[iva]), eps_grid, K)
    ti, ei = np.unravel_index(np.argmax(score), score.shape)
    theta, eps = spec.grid[ti], float(eps_grid[ei])
    P = np.exp(M.with_lapse(spec.predict(theta, sp, sp.X, sp.y, sp.X), eps))
    return np.array(theta), eps, P


def _init(grids):
    sps, _, _ = M.build_speakers()
    _STATE.update(sps={(s.lnum, s.spkr): s for s in sps}, specs=M.make_specs(grids), grids=grids)


def _run(job):
    key, model = job
    sp = _STATE["sps"][key]
    theta, eps, P = select_and_fit(sp, _STATE["specs"][model], _STATE["grids"].eps)
    ST.save_result(OUT / model / f"{key[0]}_{key[1]}.npz",
                   {"cnum": sp.cnum, "y": sp.y, "P": P.astype(np.float32), "theta": theta,
                    "eps": np.array(eps), "words": np.array(sp.words)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--sample", default="all")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args(argv)
    grids = run_cv.load_grids()
    sps, _, _ = M.build_speakers()
    keys = run_cv._sample(a.sample, sps)
    jobs = [(k, m) for m in a.models.split(",") for k in keys
            if not ST.is_done(OUT / m / f"{k[0]}_{k[1]}.npz")]
    print(f"{len(jobs)} fits", flush=True)
    with Pool(min(a.workers, 10), initializer=_init, initargs=(grids,)) as pool:
        for i, _ in enumerate(pool.imap_unordered(_run, jobs), 1):
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
