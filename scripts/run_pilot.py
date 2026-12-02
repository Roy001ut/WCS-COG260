"""Pilot run of the spec v2 model comparison on a sample of speakers.

Usage: python scripts/run_pilot.py [speakers_per_language] [n_workers]
Writes outputs/pilot_results.csv (one row per speaker x scheme x model).
"""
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

import wcs_models as M  # noqa: E402
from wcs_load import ROOT, load_terms  # noqa: E402

_STATE = {}


def _init():
    sps, chips, _ = M.build_speakers()
    terms = load_terms()
    _STATE.update(sps={(s.lnum, s.spkr): s for s in sps}, chips=chips,
                  counts=M.consensus_table(terms),
                  tw=terms.dropna().set_index(["lnum", "spkr", "cnum"]).term)


def _run(key):
    sp = _STATE["sps"][key]
    own = _STATE["tw"].loc[key].to_dict()
    rows = []
    for scheme in ("random", "blocked"):
        out, info = M.evaluate_speaker(sp, scheme, _STATE["chips"],
                                       counts=_STATE["counts"], own_terms=own)
        for m, v in out.items():
            eps = [d["eps"] for d in info.get(m, [])]
            rows.append({"lnum": sp.lnum, "spkr": sp.spkr, "scheme": scheme, "model": m,
                         "K": len(sp.words), "n_scored": int(np.isfinite(v).sum()),
                         "bits": float(np.nanmean(v)),
                         "se": float(np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum())),
                         "eps_median": float(np.median(eps)) if eps else np.nan})
    return rows


def main(per_lang=2, workers=20, seed=0):
    sps, _, _ = M.build_speakers()
    df = pd.DataFrame([(s.lnum, s.spkr) for s in sps], columns=["lnum", "spkr"])
    sample = df.sample(frac=1, random_state=seed).groupby("lnum").head(per_lang)
    keys = list(map(tuple, sample.to_numpy()))
    print(f"pilot: {len(keys)} speakers from {sample.lnum.nunique()} languages, {workers} workers")
    t0 = time.time()
    with Pool(workers, initializer=_init) as pool:
        rows = [r for chunk in pool.imap_unordered(_run, keys) for r in chunk]
    out = pd.DataFrame(rows)
    path = ROOT / "outputs" / "pilot_results.csv"
    out.to_csv(path, index=False)
    print(f"done in {time.time() - t0:.0f}s -> {path}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 2, int(a[1]) if len(a) > 1 else 20)
