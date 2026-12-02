"""Diagnostics for the plan: grid edges, optimiser health, and information-matched
control targets (others' naming centroids; own full-category centroid)."""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, r"C:\Users\roy\code_base\wcs_analysis\scripts")
from multiprocessing import Pool
import numpy as np, pandas as pd
import wcs_models as M
from newton import newton
M.fit_softmax = lambda X,y,K,T,lam: newton(X,y,K,T,lam)[:2]
from wcs_load import load_terms
import patch

M.EPS_GRID = np.array([1e-3, 1e-2, 3e-2, 0.1, 0.2])
LAM = [0.1, 1., 10., 100., 1000., 10000.]
S = [0., 1/80**2, 1/40**2, 1/20**2, 1/10**2]
ST = {}

def init():
    sps, chips, lab = M.build_speakers()
    t = load_terms().dropna(subset=["term"]).join(lab, on="cnum")
    cen = t.groupby(["lnum", "term", "spkr"])[["L", "a", "b"]].mean()
    ST.update(sps={(s.lnum, s.spkr): s for s in sps}, chips=chips, cen=cen)

def others_naming_centroid(sp):
    c = ST["cen"].loc[sp.lnum]
    c = c[c.index.get_level_values("spkr") != sp.spkr]
    return c.groupby(level="term").mean().reindex(sp.words).to_numpy()

def dmodel(C, grid):
    def model(sp, Xtr, ytr, Xte, seed):
        def f(th, Xf, yf, Xe, K):
            lam, s = th
            T = s * (M.class_centroids(Xf, yf, K) if isinstance(C, str) else C)
            W, b = M.fit_softmax(Xf, yf, K, T, lam)
            return M._normalise(Xe @ W.T + b)
        return M._fit_and_predict(f, grid, Xtr, ytr, Xte, len(sp.words), seed)
    return model

def run(key):
    sp = ST["sps"][key]; t0 = time.time()
    full = [(l, s) for l in LAM for s in S]
    old = [(l, s) for l in [10., 100., 1000.] for s in S[1:]]
    Z = np.zeros((len(sp.words), 3))
    models = {
        "D-0": dmodel(Z, [(l, 0.) for l in LAM]),
        "D-cent": dmodel("cent", full), "D-focus": dmodel(sp.focus, full),
        "D-lang": dmodel(sp.lang_focus, full),
        "D-langcent": dmodel(others_naming_centroid(sp), full),
        "D-ownfull": dmodel(M.class_centroids(sp.X, sp.y, len(sp.words)), full),
    }
    rows = []
    patch.CUR["strip"] = {tuple(r): f for r, f in zip(sp.X, M.blocked_folds(sp.cnum, ST["chips"]))}
    models["G-cent"] = M.g_cent; models["E-kde"] = M.e_kde; models["G-focus"] = M.g_fixed("focus")
    for scheme in ("random", "blocked"):
        patch.CUR["scheme"] = scheme
        out, info = M.evaluate_speaker(sp, scheme, ST["chips"], models=models)
        for m, v in out.items():
            th = [d["theta"] for d in info[m]]
            rows.append(dict(lnum=sp.lnum, spkr=sp.spkr, scheme=scheme, model=m, n=len(sp.y),
                             bits=np.nanmean(v) if np.isfinite(v).any() else np.nan,
                             lam=[np.ravel(x)[0] for x in th], s=[np.ravel(x)[-1] for x in th],
                             eps=[d["eps"] for d in info[m]], sec=time.time()-t0))
    return rows

if __name__ == "__main__":
    sps, _, _ = M.build_speakers()
    df = pd.DataFrame([(s.lnum, s.spkr) for s in sps], columns=["lnum", "spkr"])
    k = df.sample(frac=1, random_state=0).groupby("lnum").head(2)
    keys = list(map(tuple, k.to_numpy()))
    t0 = time.time()
    with Pool(10, initializer=init) as p:
        rows = [r for c in p.imap_unordered(run, keys) for r in c]
    pd.DataFrame(rows).to_pickle(os.path.join(os.path.dirname(__file__), "diag.pkl"))
    print("done", len(keys), "speakers", round(time.time()-t0), "s")
