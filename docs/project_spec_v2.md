> **§3b、§4、§5 的主检验与调参规则已被 [2026-12-01-completion-plan.md](2026-12-01-completion-plan.md) §2 修订（2026-12-01）。**

# Project specification v2: Do best examples shape colour categories?

COG260 course project · World Color Survey (WCS) · revised 2026-11-18

Supersedes `project_spec.md`. Changes respond to the 12-point review. The
changelog is at the end.

## 1. Research question

When a speaker names a colour, is the category organized around a stored best
example?

- **H1 Prototype.** Each word is anchored on a stored best example, and category
  extent is shaped around it: the probability of the word falls with distance from
  the best example (Rosch, 1973).
- **H2 Exemplar.** Each word is a set of remembered instances, with no privileged
  centre. Naming follows summed similarity to those instances (Nosofsky, 1986).
- **H3 Boundary.** Each word is a learned region of colour space. Best examples
  are read off the region afterwards (e.g. its middle) and play no role in naming
  (Roberson et al., 2000).

**Framework** (Ashby & Alfonso-Reese, 1995). Prototype models are parametric
density estimators, exemplar models are non-parametric ones, and boundary models
are discriminative.

**Restricted equivalence.** *Only* for Gaussian categories with one shared,
isotropic variance and squared distance, the generative posterior has the same
form as a linear softmax: −‖x − μ_w‖²/2σ² = x·μ_w/σ² − ‖μ_w‖²/2σ² + (a term shared by all words).
So a centre μ_w maps to a softmax weight vector β_w = μ_w / σ². With free
intercepts, only *differences* between centres are identifiable, not their
absolute positions. This is not a general result about the three theories.

**Operational question (primary).**

> For a naming model of **fixed flexibility**, does knowing where a person's
> best examples are improve held-out prediction of their naming, beyond what the
> category extent itself tells us?

## 2. Data and inclusion rules

| Rule | Value |
|---|---|
| Source | WCS 2011 archive: `term.txt`, `foci-exp.txt`, `chip.txt`, `spkr-lsas.txt`; CIELAB from `cnum-vhcm-lab-new.txt` (Munsell→CIELAB under **Illuminant C**) |
| Modelled words | Words with a focus for that speaker **and** used in that speaker's naming. WCS took foci only for "basic" words (5 or more chips). The 3.4% of focus words never used in the speaker's naming are dropped and reported |
| Word unit | Term abbreviations as given. Check that `term.txt` and `foci-exp.txt` use the same abbreviation per language (cross-check with `dict.txt`) before modelling |
| Evaluated chips | Chips named with a modelled word. Excluded: 4.6% of included speakers' chips (10.8% of all responses across all 2,616 speakers, before inclusion; blanks and non-basic words). They cluster in brown (G6, H8), grey (E0, F0) and purple (F34, I36); report this map. Sensitivity analysis in §9 |
| Speakers | 2 or more modelled words, covering 80% or more of the speaker's chips → **2,243 speakers, 107 languages** |
| Multi-chip foci (13.7% of words) | Main: CIELAB centroid of the chosen chips |
| Distance | Main: Euclidean CIELAB (ΔE76) |

## 3. Models

The same lapse applies to all models: p(w | x) = (1 − ε) · p_model(w | x) + ε/K,
with ε fitted per speaker. **The distribution of ε is reported for every model**, because
ε absorbs model mismatch.

### 3a. Generative, centre-only (no free weights)

Shared isotropic Gaussian: p_model(w | x) ∝ π_w · exp(−‖x − μ_w‖² / 2σ²). π_w is the
word's training frequency.

| ID | Centre μ_w | Uses speaker's naming labels for centres? |
|---|---|---|
| G-focus | speaker's own focus | no |
| G-lang | mean focus of **other** speakers of the language | no |
| G-cent | centroid of the speaker's training chips named w | yes |

σ is fitted on the training folds. For G-cent, σ is fitted with **leave-one-out
centroids** so the in-sample fit isn't optimistic.

### 3b. Discriminative with shrinkage targets (primary comparison)

Linear softmax over CIELAB: p_model(w | x) ∝ exp(β_w · x + α_w). The fit is the
penalized maximum likelihood

  max Σ log p(w_i | x_i) − λ Σ_w ‖β_w − s · μ_w^T‖²

Intercepts α_w are **unpenalized**: they carry category size and base rate, which a
focus says nothing about.

| ID | Target centres μ_w^T | Hyperparameters (inner CV) |
|---|---|---|
| D-0 | none (target = 0; ordinary L2) | λ |
| D-focus | own focus | λ, s |
| D-lang | other speakers' mean focus | λ, s |
| D-cent | centroid of training chips named w | λ, s |

- All four have identical free parameters, 4(K − 1).
- **D-focus, D-lang and D-cent differ only in the target.** The scale s plays the
  role of 1/σ², and it gets its own inner-CV grid for each target, so no target
  starts from a worse scale.
- Adding a "distance to focus" feature instead would be redundant: free β_w absorb it.

### 3c. Non-parametric generative

| ID | Model | Hyperparameter |
|---|---|---|
| E-kde | Exemplar / KDE: p_model(w | x) ∝ Σ_{y ∈ train_w} exp(−‖x − y‖² / 2h²) | h, fitted by **leave-one-out** likelihood on training chips (otherwise h → 0) |

### 3d. Reference (not a contender)

| ID | Model | Note |
|---|---|---|
| R-cons | share of **other** speakers who gave word w for chip x, restricted to the speaker's word set W_s, add-α smoothed and renormalized | It sees other people's answers to the *same* chip, so it measures shared convention. It sits outside all comparisons |

## 4. Cross-validation and fitting

Two schemes are reported side by side.

| Scheme | Folds | What it tests |
|---|---|---|
| **Random** (interpolation) | 5 folds over chips, stratified by word | Prediction among close neighbours. Favours label-heavy models (E-kde, D-*) |
| **Blocked** (extrapolation) | 10 folds; each holds out 4 adjacent hue columns across rows B–I. Achromatic chips are assigned to folds by row | Generalization into unseen regions |

- In blocked folds, a test chip is scored only if its word keeps 3 or more training chips
  in that fold. The number of chips dropped is reported per model; the rule is identical for all.
- Inner CV for λ, s and h uses the training folds only. G-cent centroids, D-cent
  targets and E-kde exemplars come from training chips only. G-lang, D-lang and
  R-cons use other speakers only.
- Implementation: numpy/scipy (`scipy.optimize.minimize`, L-BFGS-B, analytic
  gradients).

**Primary metric:** held-out log-likelihood per chip in bits, per speaker.

## 5. Predictions: which comparisons actually discriminate

Δ = held-out log-likelihood difference (bits/chip), first model minus second.

| Comparison | H1 | H2 | H3 | Discriminates? |
|---|---|---|---|---|
| **D-focus vs D-cent** (focus beyond extent, equal flexibility) | > 0 | ≈ 0 | ≤ 0 | **Yes, for H1 vs H3**, with the caveat below |
| **D-lang vs D-cent** (other people's foci beyond own extent) | > 0 if prototypes are shared | ≈ 0 | ≤ 0 | **Yes**, and free of the circularity caveat |
| D-focus vs D-0 | > 0 | > 0 | > 0 | **No**: under H3 foci come from the person's own category, so they still help as a target |
| D-focus vs D-lang | > 0 | — | > 0 | No: both theories predict personal foci fit personal naming |
| **G-cent vs E-kde** (parametric vs non-parametric, same label access) | G-cent ≥ E-kde | E-kde > G-cent | G-cent ≥ E-kde (its posterior has the same linear form) | **Yes, for H2 vs H1/H3** |
| D-0 vs E-kde (linear boundaries vs exemplars) | D-0 ≥ E-kde (q = 2 prototypes give linear boundaries) | E-kde > D-0 | D-0 ≥ E-kde | **Yes, for H2 vs H1/H3** (the discriminative counterpart of the row above). Neither row separates H1 from H3 |
| G-focus vs G-cent | either | — | either | No: lopsided categories can favour the centroid even under H1 |
| Focus nearer the centroid than random members | yes | — | yes | No: under H3, foci are also chosen from the category's interior |

**Circularity caveat for D-focus vs D-cent.** Naming came before the focus task, so
under H3 the focus could summarize the *whole* category, including chips held out
from training. That would let D-focus beat D-cent without foci shaping anything. D-lang
does not have this problem, because other speakers' foci contain nothing about this
speaker's held-out chips. So the **D-lang vs D-cent result is the cleaner evidence for
H1**, and D-focus vs D-cent is read with this caveat.

**When the theories are indistinguishable:** if D-focus ≈ D-lang ≈ D-cent and
G-cent ≈ E-kde, the data cannot separate H1, H2 and H3 at this resolution. That outcome
gets reported as such.

## 6. Statistics

- **Unit of inference: language.** For each comparison, average Δ over speakers within each
  language, then average over languages.
- **Confidence intervals:** two-stage cluster bootstrap (resample languages, then speakers
  within each resampled language), 10,000 draws.
- **Test:** sign-flip permutation test on language-level means, with Holm correction across
  the comparisons marked "Yes" in §5.
- **Report effect sizes first:** Δ in bits/chip, plus Δ × (chips per speaker) as total
  bits per speaker. With 2,243 speakers, p-values alone are uninformative.
- **Per-speaker "clear win":** |Δ| > 2 × the paired standard error across that speaker's
  held-out chips. Report the proportion of speakers each model clearly wins, not "best fit".
- Moderators (exploratory): language-level Δ ~ mean K + mean category size + mean speaker
  agreement.

## 7. Second test: gradedness (descriptive)

- **Definitions** (per language, on the modal naming map over all speakers):
  - d_focus(x): CIELAB distance from x to the nearest language-level focus centroid.
  - d_boundary(x): CIELAB distance from x to the nearest chip whose modal word
    differs from x's modal word.
  - H(x): naming entropy across that language's speakers.
- **Real-data regression:** H ~ d_focus + d_boundary + (1 | language). Report the
  correlation between d_focus and d_boundary and the variance inflation factor.
- **Model curves:** only for models with **equal access to the labels**, compared within each group:
  - Label-free centres: G-focus vs G-lang.
  - Label-fitted models: G-cent vs D-cent vs E-kde.
  - Mixing the groups would be unfair, because label-fitted models reproduce each speaker's
    category map almost by construction.
- **Simulation:** sample one answer per chip per speaker, 1,000 times, using out-of-fold
  probabilities. Use the **same plug-in entropy estimator and the same number of speakers
  per chip** for real and simulated data, plus Miller–Madow correction as a check.

## 8. Planned figures and tables

- **Fig 1:** one speaker's real naming map next to the G-focus, D-focus and E-kde
  predictions (`plotValues`).
- **Fig 2 (main result):** language-level Δ for the discriminating comparisons
  (D-focus − D-cent, D-lang − D-cent, G-cent − E-kde, D-0 − E-kde), with cluster-bootstrap
  confidence intervals, random vs blocked cross-validation side by side.
- **Fig 3:** gain from each target over D-0, as a function of λ: how far each target
  helps when the model is pulled toward it.
- **Fig 4:** gradedness: real entropy vs d_focus, with the model curves within each
  equal-access group.
- **Fig 5:** where the excluded chips are on the WCS chart.
- **Table 1:** models × parameters, mean held-out log-likelihood (95% CI) under random and blocked
  cross-validation, % clear wins, median ε.

## 9. Robustness and sensitivity

| Check | Answers the objection |
|---|---|
| "Other" class: all excluded words pooled into one extra word, with a centroid centre for every model | "Evaluating only modelled words drops the hard transitional chips" |
| Free exponent q in G-* and E-kde | "Squared distance is arbitrary." **Note:** Shepard (1987) argued for exponential decay (q = 1). q = 2 is used to keep the generative and discriminative models nested; if q = 1 fits clearly better, the §1 equivalence no longer holds and the generative and discriminative families are compared as non-nested |
| Multi-chip foci → nearest focus chip; drop multi-chip words | "Centroids fall between separated choices" |
| Drop foci on chips the speaker did not name with that word (35.8% of focus chips; 28.3% averaged per word) | "Those foci are noise" |
| CAM16-UCS distance, using the Illuminant C white point | "CIELAB is uneven at high chroma." The conversion must be checked before use |
| Coverage threshold 0.9 | "Results depend on the inclusion rule" |

## 10. Optional extensions (only if weeks 1–3 are on schedule)

- **Learning curves** (Ng & Jordan, 2001): a property of the classifiers, not evidence
  about how people learn colour words.
- **Hierarchical Bayesian model** on about 10 languages, with focus ~ N(μ_w, σ_f²).
  Exploratory.

## 11. Limitations

1. **One response per speaker per chip.** A single person's naming probabilities only exist
   inside a model, and gradedness within one person can't be measured.
2. **Foci were collected after naming and on a different stimulus.** Naming used loose
   chips, one at a time, in a fixed numeric order; foci were picked on a 410-patch board.
   Chip numbers were randomly assigned (ρ with chart column = −0.02), so presentation order
   doesn't line up with chart position. But foci may summarize the speaker's own naming:
   see the §5 caveat.
3. **35.8% of focus chips fall on chips the speaker did not name with that word** (34.7% another word,
   1.0% blank; 28.3% when averaged per word).
4. **Evaluation excludes 4.6% of the included speakers' chips** (10.8% across all speakers before
   inclusion), concentrated in brown, grey and purple.
5. **Chips lie on the maximum-chroma surface;** pale and greyish colours are almost absent.
6. **Fieldwork differs across languages;** there are no reaction times or confidence ratings.
7. **Gradedness test:** d_focus and d_boundary are collinear; entropy from about 25 speakers is noisy
   and biased (handled by matched estimators, not removed).
8. **The theories may be indistinguishable** at this resolution (§5).
9. **Direction relative to Abbott et al. (2016),** who predicted foci from category extent;
   this project tests whether foci add information about extent.

## 12. Timeline

| Week | Work |
|---|---|
| 1 | Data pipeline, word-unit check, exclusion map, G-*, R-cons, both cross-validation harnesses, proposal notebook |
| 2 | D-* with inner CV, E-kde, main comparisons, Figs 1–3 |
| 3 | Gradedness test, robustness and sensitivity checks |
| 4 | Optional extensions, report |

## References

Checked online: Abbott et al. (2016); Ashby & Alfonso-Reese (1995); Ng & Jordan (2001);
Roberson et al. (2000). From memory, **still to check**: Nosofsky (1986); Rosch (1973);
Shepard (1987).

- Abbott, J. T., Griffiths, T. L., & Regier, T. (2016). Focal colors across languages are representative members of color categories. *PNAS, 113*(40), 11178–11183.
- Ashby, F. G., & Alfonso-Reese, L. A. (1995). Categorization as probability density estimation. *Journal of Mathematical Psychology, 39*(2), 216–233.
- Ng, A. Y., & Jordan, M. I. (2001). On discriminative vs. generative classifiers: A comparison of logistic regression and naive Bayes. *NIPS 14*, 841–848.
- Nosofsky, R. M. (1986). Attention, similarity, and the identification–categorization relationship. *JEP: General, 115*(1), 39–57.
- Roberson, D., Davies, I., & Davidoff, J. (2000). Color categories are not universal. *JEP: General, 129*(3), 369–398.
- Rosch, E. H. (1973). Natural categories. *Cognitive Psychology, 4*(3), 328–350.
- Shepard, R. N. (1987). Toward a universal law of generalization for psychological science. *Science, 237*(4820), 1317–1323.

## Changelog from v1

| Review point | Change |
|---|---|
| 1. M1 vs M3 can't discriminate | New §3b: discriminative models with shrinkage targets, equal flexibility; primary test D-focus/D-lang vs D-cent |
| 2. Unfair H1 vs H2 | H2 now tested by G-cent vs E-kde and D-0 vs E-kde, both with equal label access |
| 3. Interpolation | Blocked cross-validation added (§4). Two factual corrections: the 0.7 ΔE figure is the minimum (median 5.5), and chip numbers are random, so naming order doesn't line up with chart position |
| 4. Non-discriminating predictions | §5 rewritten, with a "Discriminates?" column and the circularity caveat |
| 5. Selection bias, word unit | Exclusion map, "other" class sensitivity analysis, word-unit check |
| 6. Statistics | Language as the unit of inference, two-stage cluster bootstrap, sign-flip test, effect sizes first, "clear win" defined |
| 7. Gradedness test | Restricted to equal-access groups, d_boundary defined, matched entropy estimators, limitations added |
| 8. Identifiability | Equivalence restricted to the isotropic shared-variance case; operational question replaces "best-fitting centres" |
| 9. Training details | Leave-one-out for h and G-cent σ, ε reported, R-cons moved out of comparisons |
| 10. q = 2 vs Shepard | Stated explicitly in §9 |
| 11. Illuminant | Illuminant C confirmed from the README; every focus maps to a chip |
| 12. Implementation note | Platform note moved out of the spec |
