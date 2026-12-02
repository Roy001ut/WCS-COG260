"""Share of (speaker, outer fold) choices at each end of each grid (E2).

python scripts/grid_check.py <run_dir> [scheme_tag ...]
Prints rows with share >= 5% (excluding "off" ends) and writes
<run_dir>/boundary_report.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import wcs_store as ST  # noqa: E402

THRESHOLD = 0.05
EPS_FLOOR = 1e-5


def _is_off(name, end, v):
    """Ends that mean "this part switched off": s = 0 (target model = D-0) and
    the eps floor (lapse effectively off; going lower only lowered held-out
    scores on the pilot, grid_tune_1)."""
    if end != "low":
        return False
    return (name == "s" and v <= 1e-12) or (name == "eps" and v <= EPS_FLOOR * (1 + 1e-9))


def _params(model):
    if model.startswith("G-"):
        return ["sigma"]
    if model.startswith("E-"):
        return ["h"]
    if model == "D-0":
        return ["lam", None]
    if model.startswith("D-"):
        return ["lam", "s"]
    return []


def boundary_report(run_dir, scheme_tag) -> pd.DataFrame:
    rows = []
    for mdir in sorted(p for p in (Path(run_dir) / scheme_tag).iterdir() if p.is_dir()):
        model, params = mdir.name, _params(mdir.name)
        if not params:
            continue
        chosen_th, chosen_eps, theta, eps = [], [], None, None
        for f in mdir.glob("*.npz"):
            if f.name.endswith(".tmp.npz"):
                continue
            part = ST.load_result(f)
            theta, eps = part["theta"], part["eps"]
            chosen_th.append(theta[part["choice"][:, 0]])
            chosen_eps.append(eps[part["choice"][:, 1]])
        if theta is None:
            continue
        th = np.concatenate(chosen_th)
        cols = [(p, th[:, i], np.unique(theta[:, i])) for i, p in enumerate(params) if p]
        cols.append(("eps", np.concatenate(chosen_eps), np.unique(eps)))
        for name, vals, grid in cols:
            for end, v in (("low", grid.min()), ("high", grid.max())):
                rows.append({"scheme": scheme_tag, "model": model, "param": name, "end": end,
                             "value": v, "share": float(np.mean(np.isclose(vals, v))),
                             "n_choices": len(vals),
                             "off_end": _is_off(name, end, v)})
    return pd.DataFrame(rows)


def main(argv):
    run = Path(argv[0])
    tags = argv[1:] or [p.name for p in run.iterdir() if p.is_dir()]
    df = pd.concat([boundary_report(run, t) for t in tags], ignore_index=True)
    df.to_csv(run / "boundary_report.csv", index=False)
    hits = df[(df.share >= THRESHOLD) & ~df.off_end]
    print(hits.to_string(index=False) if len(hits) else "no boundary hits >= 5%")
    return df


if __name__ == "__main__":
    main(sys.argv[1:])
