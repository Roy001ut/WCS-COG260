"""Pilot checks for topics A-D: data facts that limit each idea, plus
quick model comparisons. Not final analyses."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import Delaunay, cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from wcs_load import load_chips, load_foci, load_terms  # noqa: E402

rng = np.random.default_rng(0)
ch, t, f = load_chips(), load_terms(), load_foci()
lab = ch.set_index("cnum")[["L", "a", "b"]].sort_index()
X = lab.to_numpy()
t = t.dropna(subset=["term"])
f = f.dropna(subset=["cnum"])

print("== Stimulus geometry")
nn = cKDTree(X).query(X, k=2)[0][:, 1]
print("nearest-neighbour CIELAB distance: median %.1f, min %.1f, max %.1f" % (
    np.median(nn), nn.min(), nn.max()))
chroma = np.hypot(lab.a, lab.b)
print("chroma of chromatic chips: %.0f-%.0f (chips are at max chroma, not a filled solid)" % (
    chroma[ch.set_index('cnum').C > 0].min(), chroma.max()))

print("\n== Focus data vs naming data (per speaker x term)")
used = t.groupby(["lnum", "spkr", "term"]).size().rename("n_named").reset_index()
foc = f.groupby(["lnum", "spkr", "term"]).cnum.apply(list).rename("foci").reset_index()
m = used.merge(foc, on=["lnum", "spkr", "term"], how="outer", indicator=True)
print(m._merge.value_counts().to_dict())
both = m[m._merge == "both"]
print("named terms that have a focus: %.1f%% (weighted by chips: %.1f%%)" % (
    100 * (m._merge == "both").sum() / m.n_named.notna().sum(),
    100 * both.n_named.sum() / m.n_named.sum()))
print("foci per term: median chips %.0f, share with >1 chip %.1f%%" % (
    both.foci.str.len().median(), 100 * (both.foci.str.len() > 1).mean()))
# does the speaker's focus fall inside their own category?
inside = []
tw = t.set_index(["lnum", "spkr", "cnum"]).term
for r in both.itertuples():
    lab_terms = [tw.get((r.lnum, r.spkr, c)) for c in r.foci]
    inside.append(np.mean([x == r.term for x in lab_terms]))
print("focus chips named with the same term by that speaker: %.1f%%" % (100 * np.mean(inside)))
print("terms used for 1-2 chips only: %.1f%%" % (100 * (used.n_named <= 2).mean()))

print("\n== Pilot A: prototype vs exemplar, per speaker (sample of 400 speakers)")
spk = both.groupby(["lnum", "spkr"]).size().index.to_list()
sample = [spk[i] for i in rng.choice(len(spk), 400, replace=False)]
res = []
for (l, s) in sample:
    nm = t[(t.lnum == l) & (t.spkr == s)].set_index("cnum").term
    fo = both[(both.lnum == l) & (both.spkr == s)]
    fo = fo[fo.term.isin(nm.unique())]
    if fo.term.nunique() < 2:
        continue
    ok = nm.index[nm.isin(fo.term)]          # only chips whose term has a focus
    y = nm.loc[ok].to_numpy()
    Xs = lab.loc[ok].to_numpy()
    # prototype: nearest focus centroid
    terms_ = fo.term.to_numpy()
    cents = np.stack([lab.loc[c].to_numpy().mean(0) for c in fo.foci])
    d = np.linalg.norm(Xs[:, None] - cents[None], axis=2)
    proto = terms_[d.argmin(1)]
    # exemplar: leave-one-out 1-NN over the speaker's own other named chips
    dd = np.linalg.norm(Xs[:, None] - Xs[None], axis=2)
    np.fill_diagonal(dd, np.inf)
    exem = y[dd.argmin(1)]
    res.append({"lnum": l, "spkr": s, "n_terms": len(terms_),
                "proto_acc": (proto == y).mean(), "exem_acc": (exem == y).mean(),
                "coverage": len(ok) / len(nm)})
r = pd.DataFrame(res)
print(r[["n_terms", "proto_acc", "exem_acc", "coverage"]].describe().round(3).loc[["mean", "50%", "min"]])
print(stats.wilcoxon(r.proto_acc, r.exem_acc))
print("NOTE: exemplar 1-NN is trivially favoured here (it sees 329 labelled neighbours);"
      " a fair test needs fitted generalisation gradients and held-out data.")

print("\n== Pilot B: convexity in CIELAB (language modal maps)")
mode = t.groupby(["lnum", "cnum"]).term.agg(lambda x: x.value_counts().index[0])
conv, conv_rand = [], []
for l in mode.index.get_level_values(0).unique():
    mp = mode.loc[l]
    for term, idx in mp.groupby(mp).groups.items():
        pts = lab.loc[idx].to_numpy()
        if len(pts) < 8:
            continue
        hull = Delaunay(pts)
        inh = hull.find_simplex(X) >= 0
        conv.append((mp.reindex(lab.index[inh]) == term).mean())
        # random category of same size (contiguity not preserved)
        ridx = rng.choice(lab.index, len(pts), replace=False)
        rh = Delaunay(lab.loc[ridx].to_numpy())
        rin = rh.find_simplex(X) >= 0
        conv_rand.append(np.isin(lab.index[rin], ridx).mean())
print("degree of convexity: real %.3f vs random same-size %.3f (n=%d categories)" % (
    np.mean(conv), np.mean(conv_rand), len(conv)))

print("\n== Pilot C: disagreement vs distance to language focus")
# language-level entropy per chip; distance to nearest language-level focus centroid
tt = t.copy()
H = tt.groupby(["lnum", "cnum"]).term.apply(lambda x: stats.entropy(x.value_counts(), base=2))
fl = f.groupby(["lnum", "term"]).cnum.apply(lambda c: lab.loc[c].to_numpy().mean(0))
rows = []
for l in H.index.get_level_values(0).unique():
    if l not in fl.index.get_level_values(0):
        continue
    C = np.stack(fl.loc[l].to_numpy())
    dmin = np.linalg.norm(X[:, None] - C[None], axis=2).min(1)
    h = H.loc[l].reindex(lab.index)
    rows.append(stats.spearmanr(dmin, h, nan_policy="omit")[0])
print("per-language rho(distance to nearest focus, naming entropy): median %.2f, %d/%d positive" % (
    np.median(rows), sum(x > 0 for x in rows), len(rows)))

print("\n== Pilot D: how deterministic is one speaker?")
print("each speaker gives exactly one response per chip -> per-speaker p(w|c) is 0/1;"
      " no within-speaker repeats in WCS")
