"""Statistics for model comparisons (D4-D6; docs/notes_models_evaluation_statistics.md §4-5).

Per speaker: delta = mean over chips of bits_A - bits_B (same chips).
Per language: mean of its speakers' deltas. Overall: mean of language means.
CI: two-stage cluster bootstrap. p: sign-flip test on language means. Holm.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import wcs_store as ST


def _bits_by_speaker(run_dir, tag, model):
    out = {}
    for f in sorted((Path(run_dir) / tag / model).glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        key = tuple(map(int, f.stem.split("_")))
        out[key] = ST.part_bits(model, ST.load_result(f))
    return out


def speaker_delta(run_dir, tag, a, b, min_scored=100) -> pd.DataFrame:
    """One row per speaker that has both model files and >= min_scored chips
    scored in both. Speakers missing a file are dropped; the count is in
    df.attrs["n_missing"]."""
    A, B = _bits_by_speaker(run_dir, tag, a), _bits_by_speaker(run_dir, tag, b)
    rows = []
    for key in sorted(set(A) & set(B)):
        d = A[key] - B[key]
        d = d[np.isfinite(d)]
        if len(d) < min_scored:
            continue
        rows.append((*key, d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)))
    df = pd.DataFrame(rows, columns=["lnum", "spkr", "delta", "se_paired", "n"])
    df.attrs["n_missing"] = len(set(A) ^ set(B))
    return df


def language_mean(df) -> pd.Series:
    return df.groupby("lnum")["delta"].mean()


def overall(df) -> float:
    return float(language_mean(df).mean())


def cluster_bootstrap(df, n=10000, seed=0, level=0.95):
    """Resample languages with replacement, then speakers within each sampled
    language with replacement; statistic = mean of language means."""
    rng = np.random.default_rng(seed)
    groups = [g.to_numpy() for _, g in df.groupby("lnum")["delta"]]
    L = len(groups)
    stats = np.empty(n)
    for i in range(n):
        pick = rng.integers(L, size=L)
        stats[i] = np.mean([groups[j][rng.integers(len(groups[j]), size=len(groups[j]))].mean()
                            for j in pick])
    a = (1 - level) / 2 * 100
    return tuple(np.percentile(stats, [a, 100 - a]))


def signflip_p(df, n=10000, seed=0) -> float:
    rng = np.random.default_rng(seed)
    m = language_mean(df).to_numpy()
    obs = abs(m.mean())
    null = np.abs((rng.choice([-1.0, 1.0], size=(n, len(m))) * m).mean(1))
    return float((np.sum(null >= obs - 1e-15) + 1) / (n + 1))


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def compare(run_dir, tag, pairs, n_boot=10000, n_perm=10000, seed=0, min_scored=100) -> pd.DataFrame:
    """pairs: list of (a, b). Holm is applied across the given pairs."""
    rows = []
    for a, b in pairs:
        df = speaker_delta(run_dir, tag, a, b, min_scored)
        lo, hi = cluster_bootstrap(df, n_boot, seed)
        clear = df.delta.abs() > 2 * df.se_paired
        rows.append({"scheme": tag, "comparison": f"{a} - {b}", "delta": overall(df),
                     "lo": lo, "hi": hi, "p": signflip_p(df, n_perm, seed),
                     "n_lang": df.lnum.nunique(), "n_spk": len(df),
                     "n_missing": df.attrs["n_missing"],
                     "share_a_wins": float((clear & (df.delta > 0)).mean()),
                     "share_b_wins": float((clear & (df.delta < 0)).mean())})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    return out


def _row(df, scheme, comparison="D-lang - D-cent"):
    r = df[(df.scheme == scheme) & (df.comparison == comparison)]
    return None if r.empty else r.iloc[0]


def d4_verdict(stats, lc) -> str:
    """Apply the D4 decision rule (docs/2026-12-02-design-decisions.md) to the
    main test (random CV, D-lang - D-cent) and the learning-curve 20% point.

    Significant = 95% CI excludes 0 AND Holm-adjusted p < .05.
    Returns exactly one of:
      "H1 supported", "weaker H1 (20% learning curve only)",
      "no evidence for H1", "consistent with H3".
    """
    main = _row(stats, "random")
    f20 = _row(lc, "random_f20") if len(lc) else None

    def sig(r):
        return r is not None and (r.lo > 0 or r.hi < 0) and r.p_holm < 0.05

    if sig(main):
        return "H1 supported" if main.delta > 0 else "consistent with H3"
    if sig(f20) and f20.delta > 0:
        return "weaker H1 (20% learning curve only)"
    return "no evidence for H1"
