"""Models and cross-validation for the WCS prototype / exemplar / boundary
project (docs/project_spec_v2.md).

Conventions
-----------
* Colours are CIELAB, centred on (50, 0, 0) for numerical stability.
* Every model returns an (n_test x K) matrix of log-probabilities over the
  speaker's K modelled words, with the shared lapse already applied.
* Hyperparameters (sigma, h, lambda, s) and the lapse eps are chosen on an
  inner validation split of the training chips, never on test chips.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from wcs_load import load_chips, load_foci, load_terms

CENTRE = np.array([50.0, 0.0, 0.0])
LOG2 = np.log(2.0)
EPS_GRID = np.array([1e-3, 1e-2, 3e-2, 0.1, 0.2])
SIGMA_GRID = np.array([4, 6, 8, 11, 15, 20, 28, 40], float)   # Delta E
H_GRID = np.array([2, 3, 4, 6, 8, 11, 15, 20], float)          # Delta E
LAMBDA_GRID = np.array([10.0, 100.0, 1000.0])
S_GRID = 1.0 / np.array([40.0, 20.0, 10.0]) ** 2               # s ~ 1/sigma^2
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


def _select(make_logp, grid, Xtr, ytr, K, seed):
    """Pick (theta, eps) on an inner validation split of the training chips."""
    val = random_folds(ytr, 5, seed + 1) == 0
    best = (-np.inf, None, None)
    for th in grid:
        lp = make_logp(th, Xtr[~val], ytr[~val], Xtr[val], K)
        for e in EPS_GRID:
            v = picked(with_lapse(lp, e), ytr[val]).sum()
            if v > best[0]:
                best = (v, th, e)
    return best[1], best[2]


def _fit_and_predict(make_logp, grid, Xtr, ytr, Xte, K, seed):
    th, e = _select(make_logp, grid, Xtr, ytr, K, seed)
    return with_lapse(make_logp(th, Xtr, ytr, Xte, K), e), {"theta": th, "eps": e}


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


def g_fixed(centres_attr):
    def model(sp, Xtr, ytr, Xte, seed):
        C = getattr(sp, centres_attr)
        f = lambda sig, Xf, yf, Xe, K: gauss_logp(Xe, C, sig, log_prior(yf, K))
        return _fit_and_predict(f, SIGMA_GRID, Xtr, ytr, Xte, len(sp.words), seed)
    return model


def g_cent(sp, Xtr, ytr, Xte, seed):
    f = lambda sig, Xf, yf, Xe, K: gauss_logp(Xe, class_centroids(Xf, yf, K), sig,
                                              log_prior(yf, K))
    return _fit_and_predict(f, SIGMA_GRID, Xtr, ytr, Xte, len(sp.words), seed)


# ----------------------------------------------------------------------------
# Non-parametric generative: exemplar / KDE (spec §3c)
# ----------------------------------------------------------------------------
def kde_logp(Xe, Xf, yf, h, K):
    d2 = ((Xe[:, None, :] - Xf[None]) ** 2).sum(-1) / (2 * h ** 2)
    z = np.full((len(Xe), K), -np.inf)
    for w in range(K):
        m = yf == w
        if m.any():
            z[:, w] = logsumexp(-d2[:, m], axis=1)   # summed similarity
    return _normalise(z)


def e_kde(sp, Xtr, ytr, Xte, seed):
    f = lambda h, Xf, yf, Xe, K: kde_logp(Xe, Xf, yf, h, K)
    return _fit_and_predict(f, H_GRID, Xtr, ytr, Xte, len(sp.words), seed)


# ----------------------------------------------------------------------------
# Discriminative with shrinkage targets (spec §3b)
# ----------------------------------------------------------------------------
def shrinkage_penalty(W, T, lam):
    """Penalty pulling softmax weights W (K x 3) toward targets T (K x 3).

    Returns (value, gradient wrt W). T may contain NaN rows for words that
    have no target centre (e.g. no other speaker gave a focus for the word).
    """
    # A word with no target centre falls back to target 0 (plain L2, as in D-0),
    # so every weight vector stays penalised and no small word can blow up.
    D = W - np.nan_to_num(T, nan=0.0)
    return lam * (D ** 2).sum(), 2 * lam * D


def fit_softmax(X, y, K, T, lam, b_ridge=1e-4):
    """Penalised ML for p(w|x) ∝ exp(W_w·x + b_w). Intercepts get only a tiny
    ridge (b_ridge) so words absent from training stay finite."""
    n = len(y)
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1

    def obj(theta):
        W, b = theta[:3 * K].reshape(K, 3), theta[3 * K:]
        Z = X @ W.T + b
        lp = Z - logsumexp(Z, axis=1, keepdims=True)
        G = np.exp(lp) - Y                         # dNLL/dZ
        pen, gpen = shrinkage_penalty(W, T, lam)
        val = -(lp * Y).sum() + pen + b_ridge * (b ** 2).sum()
        gW = G.T @ X + gpen
        gb = G.sum(0) + 2 * b_ridge * b
        return val, np.concatenate([gW.ravel(), gb])

    theta0 = np.zeros(4 * K)
    res = minimize(obj, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000})
    return res.x[:3 * K].reshape(K, 3), res.x[3 * K:]


def d_model(target):
    """target: 'zero' | 'focus' | 'lang' | 'cent'."""
    def make(theta, Xf, yf, Xe, K, sp=None):
        lam, s = theta
        if target == "zero":
            T = np.zeros((K, 3))
        elif target == "focus":
            T = s * sp.focus
        elif target == "lang":
            T = s * sp.lang_focus
        else:
            T = s * class_centroids(Xf, yf, K)
        W, b = fit_softmax(Xf, yf, K, T, lam)
        return _normalise(Xe @ W.T + b)

    def model(sp, Xtr, ytr, Xte, seed):
        grid = [(l, s) for l in LAMBDA_GRID for s in (S_GRID if target != "zero" else [0.0])]
        f = lambda th, Xf, yf, Xe, K: make(th, Xf, yf, Xe, K, sp)
        return _fit_and_predict(f, grid, Xtr, ytr, Xte, len(sp.words), seed)
    return model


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


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
MODELS = {
    "G-focus": g_fixed("focus"),
    "G-lang": g_fixed("lang_focus"),
    "G-cent": g_cent,
    "E-kde": e_kde,
    "D-0": d_model("zero"),
    "D-focus": d_model("focus"),
    "D-lang": d_model("lang"),
    "D-cent": d_model("cent"),
}


def evaluate_speaker(sp, scheme, chips, models=MODELS, seed=0, counts=None,
                     own_terms=None):
    """Held-out log-likelihood (bits) per scored chip for each model.

    A test chip is scored only if its word keeps >= MIN_TRAIN training chips
    in that fold; the rule is identical for every model.
    """
    folds = random_folds(sp.y, 5, seed) if scheme == "random" else blocked_folds(sp.cnum, chips)
    K = len(sp.words)
    out = {m: np.full(len(sp.y), np.nan) for m in models}
    if counts is not None:
        out["R-cons"] = np.full(len(sp.y), np.nan)
    info = {m: [] for m in models}
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        ntr = np.bincount(sp.y[tr], minlength=K)
        ok = te & (ntr[sp.y] >= MIN_TRAIN)
        if not ok.any():
            continue
        for name, model in models.items():
            lp, meta = model(sp, sp.X[tr], sp.y[tr], sp.X[ok], seed)
            out[name][ok] = picked(lp, sp.y[ok]) / LOG2
            info[name].append(meta)
        if counts is not None:
            lp = r_cons_logp(sp, sp.cnum[ok], counts, own_terms)
            out["R-cons"][ok] = picked(lp, sp.y[ok]) / LOG2
    return out, info
