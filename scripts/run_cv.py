"""Run nested CV for a sample of speakers and store per-model result files.

python scripts/run_cv.py --sample {pilot,all,FILE.csv} --schemes random,blocked
    [--models all|M1,M2] --out outputs/cv/<run_name> [--workers 10] [--grids FILE.json]

Scheme tags: random, blocked, random_f20, random_f60 (learning curve, E3;
needs an explicit --models list). Existing finished files are skipped, so a
crashed run can simply be restarted, and a model added later runs alone.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import wcs_cv as CV  # noqa: E402
import wcs_models as M  # noqa: E402
import wcs_store as ST  # noqa: E402
from wcs_load import ROOT, load_terms  # noqa: E402

MAX_WORKERS = 10
TAGS = {"random": ("random", None), "blocked": ("blocked", None),
        "random_f20": ("random", 0.2), "random_f60": ("random", 0.6)}
REF = "R-cons"
_STATE = {}


def load_grids(path=None) -> M.Grids:
    p = Path(path) if path else ROOT / "outputs" / "cv" / "grids.json"
    if not p.exists():
        return M.DEFAULT_GRIDS
    g = json.loads(p.read_text())
    return M.Grids(**{k: np.array(g[k], float) for k in ("sigma", "h", "lam", "s", "eps")})


def _grids_dict(g):
    return {k: [float(v) for v in getattr(g, k)] for k in ("sigma", "h", "lam", "s", "eps")}


def _init(grids):
    sps, chips, _ = M.build_speakers()
    terms = load_terms()
    _STATE.update(sps={(s.lnum, s.spkr): s for s in sps}, chips=chips,
                  counts=M.consensus_table(terms), grids=grids,
                  specs=M.make_specs(grids),
                  tw=terms.dropna().set_index(["lnum", "spkr", "cnum"]).term)


def _run(job):
    key, tag, models, out = job
    sp = _STATE["sps"][key]
    scheme, share = TAGS[tag]
    specs = {m: _STATE["specs"][m] for m in models if m != REF}
    ref = REF in models
    res = CV.evaluate(sp, scheme, _STATE["chips"], specs, _STATE["grids"].eps,
                      train_share=share,
                      counts=_STATE["counts"] if ref else None,
                      own_terms=_STATE["tw"].loc[key].to_dict() if ref else None)
    for m, part in ST.split_by_model(res).items():
        ST.save_result(ST.result_path(out, tag, m, *key), part)
    return key, tag


def _sample(arg, sps):
    if arg == "all":
        return [(s.lnum, s.spkr) for s in sps]
    path = ROOT / "outputs" / "pilot_results.csv" if arg == "pilot" else Path(arg)
    df = pd.read_csv(path)[["lnum", "spkr"]].drop_duplicates()
    return [tuple(map(int, r)) for r in df.to_numpy()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--schemes", required=True)
    ap.add_argument("--models", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--grids", default=None)
    a = ap.parse_args(argv)

    tags = a.schemes.split(",")
    bad = [t for t in tags if t not in TAGS]
    if bad:
        ap.error(f"unknown scheme tags {bad}")
    if a.models == "all" and any(TAGS[t][1] is not None for t in tags):
        ap.error("learning-curve tags need an explicit --models list (E3: main-test pair only)")
    out = Path(a.out)
    own = out / "grids.json"
    grids = load_grids(a.grids if a.grids or not own.exists() else own)
    if own.exists() and _grids_dict(load_grids(own)) != _grids_dict(grids):
        ap.error(f"{own} holds different grids; use a new --out or pass no --grids to resume")
    names = list(M.make_specs(grids)) + [REF]
    models = names if a.models == "all" else a.models.split(",")
    unknown = [m for m in models if m not in names]
    if unknown:
        ap.error(f"unknown models {unknown}")

    out.mkdir(parents=True, exist_ok=True)
    own.write_text(json.dumps(_grids_dict(grids), indent=1))

    sps, _, _ = M.build_speakers()
    keys = _sample(a.sample, sps)
    known = {(s.lnum, s.spkr) for s in sps}
    keys = [k for k in keys if k in known]
    jobs = []
    for key in keys:
        for tag in tags:
            missing = [m for m in models if not ST.is_done(ST.result_path(out, tag, m, *key))]
            if missing:
                jobs.append((key, tag, missing, out))
    workers = max(1, min(a.workers, MAX_WORKERS))
    print(f"{len(keys)} speakers x {tags}: {len(jobs)} jobs to run, {workers} workers", flush=True)

    t0 = time.time()

    def report(i):
        if i % 50 == 0 or i == len(jobs):
            el = time.time() - t0
            left = el / i * (len(jobs) - i)
            print(f"  {i}/{len(jobs)} done, {el / 60:.1f} min elapsed, ~{left / 60:.1f} min left", flush=True)

    if workers == 1:
        _init(grids)
        for i, job in enumerate(jobs, 1):
            _run(job)
            report(i)
    else:
        with Pool(workers, initializer=_init, initargs=(grids,)) as pool:
            for i, _ in enumerate(pool.imap_unordered(_run, jobs), 1):
                report(i)

    for tag in tags:
        if (out / tag).exists():
            ST.summarize(out, tag)
    print(f"finished in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
