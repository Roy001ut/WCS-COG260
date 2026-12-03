"""Second test: gradedness of naming disagreement (D8, D8b).

Per language and chip: entropy of the included speakers' non-blank answers,
distance to the nearest language focus (any word), distance to the nearest
chip with a different modal word. Mixed model with a random intercept per
language (main) or random slopes (robustness, chosen post hoc).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import wcs_store as ST

MIN_SPEAKERS = 5


def entropy(labels) -> float:
    _, c = np.unique(labels, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def focus_distance(points, foci):
    d = np.linalg.norm(points[:, None, :] - foci[None], axis=-1)
    return d.min(1)


def boundary_distance(points, modal):
    d = np.linalg.norm(points[:, None, :] - points[None], axis=-1)
    diff = modal[:, None] != modal[None]
    return np.where(diff, d, np.inf).min(1)


def language_table(speakers, terms, lab) -> pd.DataFrame:
    """speakers: included Speaker objects; terms: load_terms(); lab: centred
    CIELAB indexed by cnum. Languages with < MIN_SPEAKERS speakers dropped;
    df.attrs["dropped_languages"] lists them."""
    by_lang = {}
    for s in speakers:
        by_lang.setdefault(s.lnum, []).append(s)
    t = terms.dropna(subset=["term"])
    rows, dropped = [], []
    for l, sps in sorted(by_lang.items()):
        if len(sps) < MIN_SPEAKERS:
            dropped.append(l)
            continue
        inc = {s.spkr for s in sps}
        tl = t[(t.lnum == l) & t.spkr.isin(inc)]
        # language focus per word: mean of speakers' focus centroids (one vote each)
        fc = {}
        for s in sps:
            for w, f in zip(s.words, s.focus):
                fc.setdefault(w, []).append(f)
        foci = np.array([np.mean(v, 0) for v in fc.values()])
        g = tl.groupby("cnum")["term"]
        cn = np.array(sorted(g.groups))
        ent = np.array([entropy(g.get_group(c).to_numpy()) for c in cn])
        modal = np.array([g.get_group(c).value_counts().sort_index().idxmax() for c in cn])
        pts = lab.loc[cn].to_numpy()
        rows.append(pd.DataFrame({"lnum": l, "cnum": cn, "entropy": ent,
                                  "n_resp": g.size().loc[cn].to_numpy(), "modal": modal,
                                  "d_focus": focus_distance(pts, foci),
                                  "d_boundary": boundary_distance(pts, modal)}))
    df = pd.concat(rows, ignore_index=True)
    df.attrs["dropped_languages"] = dropped
    return df


def fit_mixed(df, slopes=False):
    re = "~ d_focus + d_boundary" if slopes else "~ 1"
    model = smf.mixedlm("entropy ~ d_focus + d_boundary", df, groups=df["lnum"], re_formula=re)
    # On the full WCS table each optimiser fails on one model: lbfgs reaches a
    # degenerate point (llf=inf, NaN SE) for the intercept model, bfgs stops
    # at the start values for the slope model. Keep healthy fits, best llf.
    fits = []
    for meth in ("bfgs", "lbfgs"):
        try:
            f = model.fit(method=meth)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if f.converged and np.isfinite(f.llf) and np.all(np.isfinite(f.bse_fe)):
            fits.append(f)
    if not fits:
        raise RuntimeError("no optimiser gave a healthy mixed model fit")
    return max(fits, key=lambda f: f.llf)


def simulate_entropy_from(P_list, cnum_list, word_list, reps=100, seed=0) -> pd.Series:
    """Each speaker draws one word per chip from its predicted distribution;
    entropy across speakers per chip, averaged over reps."""
    rng = np.random.default_rng(seed)
    vocab = sorted({w for ws in word_list for w in ws})
    vid = {w: i for i, w in enumerate(vocab)}
    chips = np.array(sorted({c for cn in cnum_list for c in cn}))
    cid = {c: i for i, c in enumerate(chips)}
    S = np.full((len(P_list), len(chips), reps), -1)
    for k, (P, cn, ws) in enumerate(zip(P_list, cnum_list, word_list)):
        cum = np.cumsum(P, 1)
        u = rng.random((len(cn), reps))
        draw = (u[:, :, None] > cum[:, None, :]).sum(-1).clip(max=P.shape[1] - 1)
        gw = np.array([vid[w] for w in ws])[draw]
        S[k, [cid[c] for c in cn]] = gw
    out = np.zeros(len(chips))
    for j in range(len(chips)):
        hs = []
        for r in range(reps):
            v = S[:, j, r]
            v = v[v >= 0]
            c = np.bincount(v)
            p = c[c > 0] / len(v)
            hs.append(-(p * np.log2(p)).sum())
        out[j] = np.mean(hs)
    return pd.Series(out, index=chips)


def simulate_language(lnum, model, fullfit_dir, reps=100, seed=0) -> pd.Series:
    files = sorted((Path(fullfit_dir) / model).glob(f"{lnum}_*.npz"))
    parts = [ST.load_result(f) for f in files if not f.name.endswith(".tmp.npz")]
    return simulate_entropy_from([p["P"].astype(float) for p in parts], [p["cnum"] for p in parts],
                                 [p["words"] for p in parts], reps, seed)
