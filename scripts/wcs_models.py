"""Models and cross-validation for the WCS prototype / exemplar / boundary
project (docs/project_spec_v2.md).

Conventions
-----------
* Colours are CIELAB, centred on (50, 0, 0) for numerical stability.
* Every model returns an (n_test x K) matrix of log-probabilities over the
  speaker's K modelled words, with the shared lapse already applied.
* Each model is a ModelSpec: a grid of hyperparameter tuples plus a predict
  function returning log-probabilities WITHOUT the lapse. Selection of
  hyperparameters and eps happens in wcs_cv.py (nested 5-fold CV).
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from wcs_load import load_chips, load_foci, load_terms

CENTRE = np.array([50.0, 0.0, 0.0])
LOG2 = np.log(2.0)
MIN_TRAIN = 3                                                  # spec §4


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@dataclass
class Speaker:
    lnum: int
    spkr: int
    words: list            # K modelled words
    cnum: np.ndarray       # chips evaluated (n,)
    X: np.ndarray          # centred CIELAB (n, 3)
    y: np.ndarray          # word index 0..K-1 (n,)
    focus: np.ndarray      # own focus centroid per word (K, 3)
    lang_focus: np.ndarray  # other speakers' mean focus per word (K, 3); NaN if none
    n_excluded: int = 0
    extra: dict = field(default_factory=dict)


def build_speakers(min_words=2, min_cov=0.8):
    """Apply the spec §2 inclusion rules and return (speakers, chips, lab)."""
    chips = load_chips()
    lab = chips.set_index("cnum")[["L", "a", "b"]].sort_index() - CENTRE
    terms = load_terms().dropna(subset=["term"])
    foci = load_foci().dropna(subset=["cnum"])
    foci = foci.drop_duplicates(["lnum", "spkr", "term", "cnum"])

    # own focus centroid per (language, speaker, word)
    fpts = foci.join(lab, on="cnum")
    fcent = fpts.groupby(["lnum", "spkr", "term"])[["L", "a", "b"]].mean()

    all_named = terms.groupby(["lnum", "spkr"]).size()   # non-blank responses
    speakers = []
    for (l, s), d in terms.groupby(["lnum", "spkr"]):
        if (l, s) not in fcent.index.droplevel(2):
            continue
        own = fcent.loc[(l, s)]
        d = d[d.term.isin(own.index)]          # modelled words: focus AND used
        words = sorted(d.term.unique())
        cov = len(d) / all_named.loc[(l, s)]
        if len(words) < min_words or cov < min_cov:
            continue
        # other speakers' focus centroids for the same words (one vote each)
        others = fcent.loc[l].drop(index=s, level=0, errors="ignore")
        lang = others.groupby(level="term").mean().reindex(words)
        widx = {w: i for i, w in enumerate(words)}
        speakers.append(Speaker(
            lnum=l, spkr=s, words=words, cnum=d.cnum.to_numpy(),
            X=lab.loc[d.cnum].to_numpy(), y=d.term.map(widx).to_numpy(),
            focus=own.reindex(words).to_numpy(), lang_focus=lang.to_numpy(),
            n_excluded=int(all_named.loc[(l, s)] - len(d))))
    return speakers, chips, lab


# ----------------------------------------------------------------------------
# Folds
# ----------------------------------------------------------------------------
def random_folds(y, k=5, seed=0):
    """Stratified by word: each word's chips are dealt round-robin."""
    rng = np.random.default_rng(seed)
    f = np.empty(len(y), int)
    for w in np.unique(y):
        idx = np.flatnonzero(y == w)
        rng.shuffle(idx)
        f[idx] = (np.arange(len(idx)) + rng.integers(k)) % k
    return f


def blocked_folds(cnum, chips):
    """10 folds: strips of 4 hue columns; achromatic chips by row (A..J)."""
    info = chips.set_index("cnum").loc[cnum]
    col = info["col"].to_numpy()
    row = info["row"].map(lambda r: ord(r) - ord("A")).to_numpy()
    return np.where(col > 0, (col - 1) // 4, row)


# ----------------------------------------------------------------------------
# Shared pieces
# ----------------------------------------------------------------------------
def with_lapse(logp, eps):
    K = logp.shape[1]
    return np.logaddexp(np.log1p(-eps) + logp, np.log(eps / K))


def picked(logp, y):
    return logp[np.arange(len(y)), y]


def log_prior(y, K):
    c = np.bincount(y, minlength=K) + 0.5
    return np.log(c / c.sum())


def _normalise(z):
    return z - logsumexp(z, axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# Generative, centre-only (spec §3a)
# ----------------------------------------------------------------------------
def gauss_logp(Xte, centres, sigma, logpi):
    d2 = ((Xte[:, None, :] - centres[None]) ** 2).sum(-1)
    z = logpi[None] - d2 / (2 * sigma ** 2)
    z = np.where(np.isnan(z), -np.inf, z)        # word without a centre
    return _normalise(z)


def class_centroids(X, y, K):
    C = np.full((K, 3), np.nan)
    for w in range(K):
        if (y == w).any():
            C[w] = X[y == w].mean(0)
    return C


# ----------------------------------------------------------------------------
# Non-parametric generative: exemplar / KDE (spec §3c)
# ----------------------------------------------------------------------------
def kde_logp(Xe, Xf, yf, h, K, norm="sum"):
    """Exemplar model. norm="sum": summed similarity (bigger categories get
    more weight); norm="mean": divided by the word's training-chip count."""
    d2 = ((Xe[:, None, :] - Xf[None]) ** 2).sum(-1) / (2 * h ** 2)
    z = np.full((len(Xe), K), -np.inf)
    for w in range(K):
        m = yf == w
        if m.any():
            z[:, w] = logsumexp(-d2[:, m], axis=1)
            if norm == "mean":
                z[:, w] -= np.log(m.sum())
    return _normalise(z)


# ----------------------------------------------------------------------------
# Discriminative with shrinkage targets (spec §3b)
# ----------------------------------------------------------------------------
def fit_softmax(X, y, K, T, lam, b_ridge=1e-4, tol=1e-6, maxit=100, return_info=False):
    """Penalised ML for p(w|x) ∝ exp(W_w·x + b_w) by Newton's method.

    Penalty lam * ||W - T||^2 (NaN rows of T -> target 0) plus b_ridge * ||b||^2.
    The objective is strictly convex, so Newton with backtracking converges.
    """
    n = len(y)
    A = np.hstack([X, np.ones((n, 1))])
    Y = np.eye(K)[y]
    T0 = np.hstack([np.nan_to_num(T, nan=0.0), np.zeros((K, 1))])
    r = np.array([lam, lam, lam, b_ridge])

    def f(B):
        z = A @ B.T
        lp = z - logsumexp(z, axis=1, keepdims=True)
        return -(lp * Y).sum() + (r * (B - T0) ** 2).sum(), lp

    B = T0.copy()
    v, lp = f(B)
    it = 0
    for it in range(maxit):
        p = np.exp(lp)
        g = (p - Y).T @ A + 2 * r * (B - T0)
        if np.abs(g).max() < tol:
            break
        PA = (p[:, :, None] * A[:, None, :]).reshape(n, -1)
        H = -PA.T @ PA
        for k in range(K):
            H[4 * k:4 * k + 4, 4 * k:4 * k + 4] += (A * p[:, [k]]).T @ A
        H[np.diag_indices(4 * K)] += np.tile(2 * r, K)
        d = -np.linalg.solve(H, g.ravel()).reshape(K, 4)
        t, slope = 1.0, (g * d).sum()
        while True:
            nv, nlp = f(B + t * d)
            if nv <= v + 1e-4 * t * slope or t < 1e-10:
                break
            t /= 2
        B, v, lp = B + t * d, nv, nlp
    W, b = B[:, :3], B[:, 3]
    if return_info:
        p = np.exp(lp)
        g = (p - Y).T @ A + 2 * r * (B - T0)
        return W, b, {"grad_max": float(np.abs(g).max()), "iters": it, "obj": float(v)}
    return W, b


# ----------------------------------------------------------------------------
# Model specs
# ----------------------------------------------------------------------------
@dataclass
class Grids:
    sigma: np.ndarray
    h: np.ndarray
    lam: np.ndarray
    s: np.ndarray
    eps: np.ndarray


DEFAULT_GRIDS = Grids(
    sigma=np.array([4, 6, 8, 11, 15, 20, 28, 40, 56, 80], float),        # Delta E
    h=np.array([2, 3, 4, 6, 8, 11, 15, 20, 28, 40], float),              # Delta E
    lam=np.array([0.1, 1, 10, 100, 1000, 10000], float),
    s=np.array([0.0, 1 / 160 ** 2, 1 / 80 ** 2, 1 / 40 ** 2, 1 / 20 ** 2, 1 / 10 ** 2]),
    eps=np.array([1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.2]),
)


@dataclass
class ModelSpec:
    """grid: list of hyperparameter tuples; predict(theta, sp, Xtr, ytr, Xte)
    returns (n_te, K) natural-log probabilities without lapse."""
    name: str
    grid: list
    predict: Callable


def _g_predict(centres):
    def predict(theta, sp, Xtr, ytr, Xte):
        K = len(sp.words)
        C = centres(sp, Xtr, ytr, K)
        return gauss_logp(Xte, C, theta[0], log_prior(ytr, K))
    return predict


def _kde_predict(norm):
    def predict(theta, sp, Xtr, ytr, Xte):
        return kde_logp(Xte, Xtr, ytr, theta[0], len(sp.words), norm)
    return predict


def _d_predict(target):
    def predict(theta, sp, Xtr, ytr, Xte):
        lam, s = theta
        K = len(sp.words)
        if target == "zero" or s == 0:
            T = np.zeros((K, 3))
        elif target == "focus":
            T = s * sp.focus
        elif target == "lang":
            T = s * sp.lang_focus
        else:
            T = s * class_centroids(Xtr, ytr, K)
        W, b = fit_softmax(Xtr, ytr, K, T, lam)
        return _normalise(Xte @ W.T + b)
    return predict


def make_specs(grids: Grids) -> dict:
    sig = [(float(v),) for v in grids.sigma]
    hh = [(float(v),) for v in grids.h]
    d0 = [(float(l), 0.0) for l in grids.lam]
    dt = [(float(l), float(s)) for l in grids.lam for s in grids.s]
    specs = [
        ModelSpec("G-focus", sig, _g_predict(lambda sp, X, y, K: sp.focus)),
        ModelSpec("G-lang", sig, _g_predict(lambda sp, X, y, K: sp.lang_focus)),
        ModelSpec("G-cent", sig, _g_predict(lambda sp, X, y, K: class_centroids(X, y, K))),
        ModelSpec("E-kde", hh, _kde_predict("sum")),
        ModelSpec("E-kde-mean", hh, _kde_predict("mean")),
        ModelSpec("D-0", d0, _d_predict("zero")),
        ModelSpec("D-cent", dt, _d_predict("cent")),
        ModelSpec("D-focus", dt, _d_predict("focus")),
        ModelSpec("D-lang", dt, _d_predict("lang")),
    ]
    return {m.name: m for m in specs}


# ----------------------------------------------------------------------------
# Reference: language consensus (spec §3d)
# ----------------------------------------------------------------------------
def consensus_table(terms):
    """counts[(lnum, cnum)] -> Series of word counts over all speakers."""
    t = terms.dropna(subset=["term"])
    return t.groupby(["lnum", "cnum", "term"]).size()


def r_cons_logp(sp, cnum_te, counts, own_terms, alpha=0.5):
    tab = counts.loc[sp.lnum].unstack(fill_value=0).reindex(columns=sp.words, fill_value=0)
    tab = tab.reindex(cnum_te, fill_value=0).to_numpy(float)
    own = np.zeros_like(tab)                         # remove the speaker's own answer
    for i, c in enumerate(cnum_te):
        w = own_terms.get(c)
        if w in sp.words:
            own[i, sp.words.index(w)] = 1
    tab = tab - own + alpha
    return np.log(tab / tab.sum(1, keepdims=True))
