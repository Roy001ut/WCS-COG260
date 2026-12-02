# Project specification: Where do colour-category centres come from?

COG260 course project · World Color Survey (WCS) · draft spec, 2026-11-18

## 1. Research question

When a person names a colour, what is the category compared against?

- **H1 Prototype.** Each word is stored as its best example. A chip gets the word
  whose best example is perceptually closest, with a smooth fall-off in
  similarity (Rosch, 1973; Shepard, 1987).
- **H2 Exemplar.** Each word is stored as many remembered instances. A chip gets
  the word with the greatest summed similarity to those instances (Nosofsky, 1986).
- **H3 Boundary.** Categories are learned as boundaries that best separate the
  words. Best examples are a by-product with no special role (Roberson et al., 2000).

**Unifying view** (Ashby & Alfonso-Reese, 1995). Categorization is density estimation.
H1 is a *parametric* generative model (one Gaussian per word), H2 is a
*non-parametric* generative model (a kernel density over remembered instances), and H3 is a
*discriminative* model (only p(word | chip) is learned).

**Key equivalence.** A Gaussian generative model with a shared isotropic variance
has the same posterior form as multinomial logistic regression (a linear softmax).
So H1 and H3 differ only in **where the category centres come from**. The project's sharpest
question is:

> Do a speaker's own best-example choices sit where the centres that best explain
> their naming are, or do they add no information beyond the naming itself?

## 2. Data and inclusion rules

| Rule | Value |
|---|---|
| Source | WCS 2011 archive: `term.txt`, `foci-exp.txt`, `chip.txt`, `spkr-lsas.txt`; CIELAB from `cnum-vhcm-lab-new.txt` |
| Words modelled | Words that have a focus for that speaker. WCS collected foci only for "basic" words (used for 5 or more chips), so the rest have none by design |
| Chips evaluated | Chips named with a modelled word. Blank responses (`*`) and non-basic words are excluded for **all** models equally |
| Speakers included | 2 or more modelled words, and modelled words covering 80% or more of the speaker's chips. **2,243 speakers, 107 languages** |
| Multi-chip foci (13.7% of words) | Main analysis: the CIELAB centroid of the chosen chips |
| Distance | Main analysis: Euclidean CIELAB (ΔE76) |

## 3. Models

The same form is used for every speaker *s*, word set *W_s* (K words) and chip
*x* (CIELAB vector). Every model gets the same **lapse** term,
p(w | x) = (1 − ε) · p_model(w | x) + ε / K, so that an occasional odd answer does
not dominate the log-likelihood.

| ID | Model | p_model(w | x) ∝ | Where the centres come from | Free parameters |
|---|---|---|---|---|
| M0 | Language consensus | share of *other* speakers of the language who called chip x by word w (add-α smoothed) | n/a | α, ε |
| M1 | **Own-focus prototype** (H1) | π_w · exp(−‖x − f_w‖² / 2σ²) | speaker's own focus f_w | σ, ε |
| M1′ | Language-focus prototype (circularity control) | π_w · exp(−‖x − f̄_w‖² / 2σ²) | mean focus of *other* speakers for w | σ, ε |
| M2 | Extent-centroid prototype | π_w · exp(−‖x − m_w‖² / 2σ²) | centroid m_w of the speaker's training chips named w | σ, ε (+ centroids estimated from labels) |
| M3 | **Discriminative / boundary** (H3) | exp(β_w · x + α_w), L2 penalty λ | fitted freely to the naming | 4(K − 1), λ, ε |
| M4 | **Exemplar / kernel density** (H2) | Σ_{y ∈ train_w} exp(−‖x − y‖² / 2h²) | every training chip of w | h, ε |

π_w is the word's relative frequency in the training chips, the same for M1, M1′
and M2. M4's sum includes base rate implicitly.

**Main analysis uses squared distance** (q = 2). This makes M1, M1′ and M2 special
cases of M3's linear-softmax form, so the comparison is exactly nested. A robustness run frees
the exponent, exp(−c · d^q), including Shepard's exponential case q = 1.

## 4. Fitting and evaluation

- **5-fold cross-validation over chips** for each speaker, stratified by word so every word
  appears in training. Fit parameters on 4 folds; score the 5th.
- **Primary metric:** mean held-out log-likelihood per chip, in bits, per speaker.
  AIC appears only in an appendix table.
- **Regularization:** λ for M3 is chosen by inner cross-validation on the training folds.
- **Leakage guard:** M2 centroids and M4 exemplars use **training chips only**. M0 and M1′ use
  only *other* speakers.
- **Implementation:** numpy/scipy (`scipy.optimize.minimize`). scikit-learn's compiled
  modules are blocked by this machine's Windows Application Control policy, so it can't be
  imported here.

## 5. Predictions

| Comparison (per-speaker Δ held-out log-likelihood) | H1 predicts | H2 predicts | H3 predicts |
|---|---|---|---|
| M1 vs M3 (given centres vs free centres) | M1 ≈ M3, or M1 better (fewer parameters) | — | M3 > M1 |
| M1 vs M2 (own focus vs extent centroid) | M1 ≥ M2 | — | M2 > M1 |
| M1 vs M1′ (own vs language focus) | M1 > M1′ (individual foci carry information) | — | M1 ≈ M1′ |
| M4 vs M1/M3 | M1 ≥ M4 | M4 > M1, M3, largest for irregular categories | M3 ≥ M4 |
| Focus offset: ΔE(f_w, m_w) vs ΔE(random member, m_w) | foci closer to centre than random members | — | no difference |

## 6. Statistics

- Planned pairwise tests: Wilcoxon signed-rank on per-speaker Δ log-likelihood for
  M1–M3, M1–M2, M1–M1′, M1–M4, with Holm correction.
- **Speakers are clustered within languages.** Confidence intervals come from a cluster
  bootstrap that resamples languages.
- Moderators: a mixed model, Δ log-likelihood ~ K + mean category size + (1 | language).
- Share of speakers best fit by each model, with cluster-bootstrap confidence intervals.

## 7. Second test: gradedness (former topic C)

1. For each speaker, take the out-of-fold predicted probabilities from each model.
2. Sample one answer per chip per speaker, 1,000 times, and compute naming entropy
   per chip within each language.
3. Plot entropy against distance to the nearest language-level focus: real data
   vs each model's predicted curve.
4. Fit the regression entropy ~ d(focus) + d(boundary) + (1 | language) on the real data.

A model whose predicted curve is too flat or too steep counts against it. This
test **complements** the main comparison; it is not independent of it, since both
use the same data.

## 8. Planned figures and tables

- **Fig 1:** one speaker's real naming map next to the M1, M3 and M4 predictions
  (WCS chart, via `plotValues`).
- **Fig 2:** distribution of per-speaker Δ log-likelihood (M1 − M3, M1 − M4,
  M1 − M1′), as violins, with cluster-bootstrap confidence intervals.
- **Fig 3:** histogram of focus offsets, own focus vs random member, both measured
  to the extent centroid.
- **Fig 4:** gradedness curves, real vs model-predicted entropy against distance to focus.
- **Fig 5 (optional):** learning curves, held-out log-likelihood as training share
  goes from 10% to 80% (see section 10).
- **Table 1:** model (rows) × parameters, mean held-out log-likelihood
  (95% confidence interval), % of speakers best fit.

## 9. Robustness checks

| Check | Answers the objection |
|---|---|
| Free exponent q | "squared distance is an arbitrary choice" |
| Multi-chip foci → nearest focus chip; drop multi-chip words | "centroids land between separated choices" |
| Drop foci outside the speaker's own category (26%) | "those foci are noise and hurt M1 unfairly" |
| CAM16-UCS distance instead of CIELAB | "CIELAB is not perceptually uniform at high chroma" |
| Coverage threshold 0.9 instead of 0.8 | "results depend on the inclusion rule" |

## 10. Optional extensions (only if weeks 1–3 are on schedule)

- **Learning curves.** Generative classifiers often reach their best performance
  with less data, while discriminative ones catch up as data grows (Ng & Jordan, 2001).
  This is a statistical property of the classifiers, **not** evidence about how
  people learn colour words.
- **Hierarchical Bayesian model** on about 10 languages: partial pooling across speakers
  within a language, with the focus treated as a noisy observation of the centre,
  f_w ~ N(μ_w, σ_f²). Here σ_f measures how tightly foci track the centres implied by
  naming. Exploratory only.

## 11. Known limitations (state these in the proposal)

1. **One response per speaker per chip.** Individual naming probabilities can only come
   from a model.
2. **Foci were elicited after naming, on a different stimulus.** Naming used loose chips
   in a fixed order; best examples were picked on a 410-patch board. Foci may echo
   the speaker's own naming; M1′ measures how much.
3. **26% of foci fall on chips the speaker named differently.**
4. **The chips lie on the maximum-chroma surface.** Pale and greyish colours are almost
   absent.
5. **Fieldwork differences across languages.** There are also no reaction times or
   confidence ratings.
6. **Direction relative to Abbott et al. (2016).** They predicted foci from category extent.
   This project tests the reverse direction at the individual level.

## 12. Timeline (about 4 weeks)

| Week | Work |
|---|---|
| 1 | Data pipeline, inclusion rules, M0/M1/M1′/M2, cross-validation harness, proposal notebook |
| 2 | M3 (with inner CV), M4, main comparison, Figs 1–2 |
| 3 | Focus-offset analysis, gradedness test, robustness checks |
| 4 | Optional extensions, report writing |

## References

Checked online: Abbott et al. (2016); Ashby & Alfonso-Reese (1995); Jäger (2010);
Ng & Jordan (2001); Roberson et al. (2000); Zaslavsky et al. (2018).
From memory, **still to check**: Nosofsky (1986); Rosch (1973); Shepard (1987).

- Abbott, J. T., Griffiths, T. L., & Regier, T. (2016). Focal colors across languages are representative members of color categories. *PNAS, 113*(40), 11178–11183.
- Ashby, F. G., & Alfonso-Reese, L. A. (1995). Categorization as probability density estimation. *Journal of Mathematical Psychology, 39*(2), 216–233.
- Ng, A. Y., & Jordan, M. I. (2001). On discriminative vs. generative classifiers: A comparison of logistic regression and naive Bayes. *NIPS 14*, 841–848.
- Nosofsky, R. M. (1986). Attention, similarity, and the identification–categorization relationship. *JEP: General, 115*(1), 39–57.
- Roberson, D., Davies, I., & Davidoff, J. (2000). Color categories are not universal. *JEP: General, 129*(3), 369–398.
- Rosch, E. H. (1973). Natural categories. *Cognitive Psychology, 4*(3), 328–350.
- Shepard, R. N. (1987). Toward a universal law of generalization for psychological science. *Science, 237*(4820), 1317–1323.
