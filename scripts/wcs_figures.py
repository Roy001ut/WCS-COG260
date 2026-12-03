"""Fig 1-4 and Table 1 (D9). All inputs come from saved results.

Default run directory: outputs/cv/full; full fits: outputs/cv/fullfit.
Figures go to outputs/figures/*.pdf|png, tables to outputs/tables/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import wcs_stats as S  # noqa: E402
import wcs_store as ST  # noqa: E402
from wcs_load import ROOT, load_chips, load_foci  # noqa: E402
from wcs_plots import naming_colours, plot_chart  # noqa: E402

RUN = ROOT / "outputs" / "cv" / "full"
FULLFIT = ROOT / "outputs" / "cv" / "fullfit"
FIGS = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
MAIN_PAIRS = [("D-lang", "D-cent"), ("D-focus", "D-cent"), ("G-cent", "E-kde"), ("D-0", "E-kde")]
MODELS = ["G-focus", "G-lang", "G-cent", "E-kde", "E-kde-mean", "D-0", "D-cent", "D-focus", "D-lang", "R-cons"]
FITTED = {"G-focus": "0", "G-lang": "0", "G-cent": "3K (centroids)", "E-kde": "0 (stores chips)",
          "E-kde-mean": "0 (stores chips)", "D-0": "4K", "D-cent": "4K", "D-focus": "4K",
          "D-lang": "4K", "R-cons": "0"}
TUNED = {"G": "sigma, eps", "E": "h, eps", "D-0": "lambda, eps", "D": "lambda, s, eps", "R": "-"}


def _save(fig, name, out=FIGS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _tuned(m):
    return TUNED["D-0"] if m == "D-0" else TUNED[m[0]]


# ----------------------------------------------------------------------------
def fig1(key=(61, 5), models=("G-focus", "D-focus", "E-kde"), fullfit=FULLFIT, out=FIGS):
    chips = load_chips()
    lab = chips.set_index("cnum")[["L", "a", "b"]].sort_index()
    foci = load_foci().dropna(subset=["cnum"])
    fc = foci[(foci.lnum == key[0]) & (foci.spkr == key[1])].cnum.astype(int).unique()
    parts = {m: ST.load_result(Path(fullfit) / m / f"{key[0]}_{key[1]}.npz") for m in models}
    first = next(iter(parts.values()))
    words = first["words"]
    fig, axes = plt.subplots(len(models) + 1, 1, figsize=(7, 1.6 * (len(models) + 1)), sharex=True)
    plot_chart(naming_colours(first["cnum"], words[first["y"]], lab), chips, ax=axes[0], foci=fc,
               title=f"Language {key[0]}, speaker {key[1]}: observed naming")
    for ax, m in zip(axes[1:], models):
        p = parts[m]
        pred = p["P"].argmax(1)
        acc = (pred == p["y"]).mean()
        plot_chart(naming_colours(p["cnum"], words[pred], lab), chips, ax=ax, foci=fc,
                   title=f"{m}: most probable word ({100 * acc:.0f}% of chips match)")
    axes[-1].set_xlabel("hue column")
    _save(fig, "fig1_speaker", out)


# ----------------------------------------------------------------------------
def main_stats(run=RUN, n=10000):
    tabs = [S.compare(run, tag, MAIN_PAIRS, n, n) for tag in ("random", "blocked")]
    lc = []
    for tag in ("random_f20", "random_f60"):
        if (Path(run) / tag).exists():
            lc.append(S.compare(run, tag, [("D-lang", "D-cent")], n, n))
    lc = pd.concat(lc, ignore_index=True) if lc else pd.DataFrame()
    if len(lc):
        lc["p_holm"] = S.holm(lc.p)                  # D4: own family of 2
    return pd.concat(tabs, ignore_index=True), lc


def fig2(stats, lc, out=FIGS):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), gridspec_kw={"width_ratios": [1, 1, 0.8], "wspace": 0.45})
    for ax, tag in zip(axes[:2], ("random", "blocked")):
        c = stats[stats.scheme == tag].reset_index(drop=True)
        y = np.arange(len(c))[::-1]
        ax.errorbar(c.delta, y, xerr=[c.delta - c.lo, c.hi - c.delta], fmt="o", capsize=3)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_yticks(y, c.comparison if tag == "random" else [""] * len(c))
        ax.set_title(f"{tag} CV" + (" (primary)" if tag == "random" else ""), fontsize=10)
        ax.set_xlabel("language-level Δ (bits/chip), 95% CI")
    ax = axes[2]
    if len(lc):
        main = stats[(stats.scheme == "random") & (stats.comparison == "D-lang - D-cent")]
        pts = pd.concat([lc.assign(share=[20, 60][:len(lc)]), main.assign(share=80)])
        ax.errorbar(pts.share, pts.delta, yerr=[pts.delta - pts.lo, pts.hi - pts.delta], fmt="o-", capsize=3)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks([20, 60, 80])
    ax.set_xlabel("training chips (% of speaker's chips)")
    ax.set_ylabel("D-lang − D-cent (bits/chip)")
    ax.set_title("learning curve (random CV)", fontsize=10)
    _save(fig, "fig2_main", out)


# ----------------------------------------------------------------------------
def _bits_at_lambda(part, lam, K):
    """Per-chip bits when lambda is fixed and (s, eps) are chosen by inner CV."""
    th, inner, outer = part["theta"], part["inner"], part["outer"].astype(float)
    idx = np.flatnonzero(np.isclose(th[:, 0], lam))
    out = np.full(outer.shape[1], np.nan)
    for f in range(inner.shape[0]):
        sub = inner[f, idx]
        ti, ei = np.unravel_index(np.argmax(sub), sub.shape)
        e = part["eps"][ei]
        m = (part["fold"] == f) & part["scored"]
        out[m] = np.log2((1 - e) * 2.0 ** outer[idx[ti], m] + e / K)
    return out


def fig3_table(run=RUN, tag="random", targets=("D-cent", "D-focus", "D-lang"), min_scored=100):
    base_dir = Path(run) / tag / "D-0"
    lams = None
    rows = []
    for f in sorted(base_dir.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        p0 = ST.load_result(f)
        if p0["scored"].sum() < min_scored:
            continue
        K = int(p0["K"])
        lams = np.unique(p0["theta"][:, 0])
        lnum, spkr = map(int, f.stem.split("_"))
        for t in targets:
            ft = Path(run) / tag / t / f.name
            if not ST.is_done(ft):
                continue
            pt = ST.load_result(ft)
            for lam in lams:
                d = _bits_at_lambda(pt, lam, K) - _bits_at_lambda(p0, lam, K)
                rows.append((lnum, spkr, t, lam, np.nanmean(d)))
    df = pd.DataFrame(rows, columns=["lnum", "spkr", "target", "lam", "gain"])
    return df.groupby(["target", "lam", "lnum"]).gain.mean().groupby(["target", "lam"]).mean().reset_index()


def fig3(tab, out=FIGS):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for t, g in tab.groupby("target"):
        ax.plot(g.lam, g.gain, "o-", label=t)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("penalty strength λ")
    ax.set_ylabel("gain over D-0 at same λ (bits/chip)")
    ax.legend(fontsize=8)
    _save(fig, "fig3_lambda", out)


# ----------------------------------------------------------------------------
def fig4(real, curves, bins=np.arange(0, 61, 5), out=FIGS):
    """real: gradedness table; curves: {model: DataFrame[lnum, cnum, entropy]}."""
    fig, ax = plt.subplots(figsize=(5, 3.2))

    def binned(df):
        b = pd.cut(df.d_focus, bins)
        g = df.groupby(b, observed=True).entropy
        return np.array([i.mid for i in g.mean().index]), g.mean().to_numpy(), g.sem().to_numpy()

    x, m, se = binned(real)
    ax.errorbar(x, m, yerr=se, fmt="ko", capsize=2, label="WCS data")
    for name, sim in curves.items():
        d = real[["lnum", "cnum", "d_focus"]].merge(sim, on=["lnum", "cnum"])
        x, m, _ = binned(d)
        ax.plot(x, m, "-", label=name)
    ax.set_xlabel("CIELAB distance to nearest focus (ΔE)")
    ax.set_ylabel("naming entropy (bits)")
    ax.legend(fontsize=8)
    _save(fig, "fig4_gradedness", out)


# ----------------------------------------------------------------------------
def table1(run=RUN, n=10000, out=TABLES):
    rows = []
    for m in MODELS:
        row = {"model": m, "fitted parameters": FITTED[m], "tuned": _tuned(m)}
        for tag in ("random", "blocked"):
            sm = Path(run) / f"summary_{tag}.csv"
            if not sm.exists():
                continue
            s = pd.read_csv(sm)
            s = s[(s.model == m) & (s.n_scored >= 100)].rename(columns={"bits": "delta"})
            if not len(s):
                continue
            lo, hi = S.cluster_bootstrap(s, n)
            row[f"{tag} bits"] = f"{S.overall(s):.3f} [{lo:.3f}, {hi:.3f}]"
            if "eps_median" in s and s.eps_median.notna().any():
                row[f"{tag} median eps"] = float(s.eps_median.median())
            if m != "D-0":
                d = S.speaker_delta(run, tag, m, "D-0")
                if len(d):
                    row[f"{tag} % clear wins vs D-0"] = round(100 * float((d.delta > 2 * d.se_paired).mean()), 1)
        rows.append(row)
    t = pd.DataFrame(rows)
    Path(out).mkdir(parents=True, exist_ok=True)
    t.to_csv(Path(out) / "table1.csv", index=False)
    return t
