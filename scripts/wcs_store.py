"""Result files: one compressed .npz per speaker x scheme x model (E4).

Layout: <run_dir>/<scheme_tag>/<model>/<lnum>_<spkr>.npz
Each file holds the shared arrays (cnum, y, fold, K, eps, scored) and that
model's arrays without the "model|" prefix (theta, outer, inner, choice).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

import wcs_cv as CV

SHARED = ("cnum", "y", "fold", "K", "eps", "scored")


def result_path(run_dir, scheme_tag, model, lnum, spkr) -> Path:
    return Path(run_dir) / scheme_tag / model / f"{lnum}_{spkr}.npz"


def split_by_model(res: dict) -> dict:
    shared = {k: res[k] for k in SHARED}
    parts = {}
    for key, val in res.items():
        if "|" in key:
            m, field = key.split("|", 1)
            parts.setdefault(m, dict(shared))[field] = val
    return parts


def save_result(path, res: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **res)
    os.replace(tmp, path)


def load_result(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def is_done(path) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    try:
        with np.load(path) as z:
            z.files
        return True
    except Exception:
        return False


def part_bits(model, part) -> np.ndarray:
    """Per-chip held-out log2 p at the chosen parameters for one model file."""
    if "choice" not in part:                      # reference model without grid (R-cons)
        return np.where(part["scored"], part["outer"], np.nan)
    res = {k: part[k] for k in SHARED}
    res.update({f"{model}|{k}": part[k] for k in ("theta", "outer", "inner", "choice")})
    return CV.chosen_bits(res, model)


def summarize(run_dir, scheme_tag) -> pd.DataFrame:
    run_dir = Path(run_dir)
    rows = []
    for mdir in sorted(p for p in (run_dir / scheme_tag).iterdir() if p.is_dir()):
        model = mdir.name
        for f in sorted(mdir.glob("*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            lnum, spkr = map(int, f.stem.split("_"))
            part = load_result(f)
            b = part_bits(model, part)
            ok = np.isfinite(b)
            row = {"lnum": lnum, "spkr": spkr, "model": model, "K": int(part["K"]),
                   "n_scored": int(ok.sum()), "bits": float(b[ok].mean()) if ok.any() else np.nan,
                   "se": float(b[ok].std(ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 1 else np.nan}
            if "choice" in part:
                th = part["theta"][part["choice"][:, 0]]
                row["theta0_median"] = float(np.median(th[:, 0]))
                row["theta1_median"] = float(np.median(th[:, 1])) if th.shape[1] > 1 else np.nan
                row["eps_median"] = float(np.median(part["eps"][part["choice"][:, 1]]))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / f"summary_{scheme_tag}.csv", index=False)
    return df
