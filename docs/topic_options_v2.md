# COG260 WCS project: four cognitive topics, expanded

The course grades a cognitive hypothesis, a computational method or model, an
explicit alternative hypothesis, and planned figures and statistics, all within a
one-month timeline. Each topic below is a contest between two theories of the
mind, each turned into a model and tested on WCS behaviour.

Pilot numbers come from `scripts/topic_pilots.py`. They are quick checks, not
results.

## Facts about WCS that constrain every topic

| Fact | Number | Why it matters |
|---|---|---|
| One naming response per speaker per chip, no repeats | 330 per speaker | A speaker's naming probabilities can't be estimated; all randomness has to come from a model |
| Chips are at maximum chroma for each hue/lightness | chroma 5–109 | The stimuli cover the **outer surface** of colour space, not its interior. Pale and greyish colours are almost absent |
| Chip spacing in CIELAB is uneven | nearest-neighbour distance 0.7–16.5 | Distances on the chart grid are not perceptual distances; use CIELAB, and note that CIELAB itself is only roughly uniform |
| Named terms that also have a focus (best example) | 81% of terms, 92% of chips | Some terms, mostly rare ones, have no best example |
| Focus chips that the same speaker named with that term | 74% | **26% of best examples fall outside the speaker's own category**. This is either noise or a real finding |
| Foci covering more than one chip | 24% | A best example is sometimes a region, not a point |
| Terms used for only 1–2 chips | 8.7% | Many "categories" are too small to model |
| Blank naming responses | 2.8% | Treat as missing. The course helper loads `*` as if it were a word |
| Fieldwork | about 25 speakers per language, different fieldworkers, no reaction times | Differences between languages are partly differences in procedure; there is no measure of speed or confidence |

---

## A. Prototype vs exemplar: how is a colour category represented in the mind? (recommended)

**Hypothesis (H1, prototype).** A speaker stores each colour word as a best
example (prototype) and names a chip with the word whose prototype is
perceptually closest. Following Shepard (1987), the probability of using a word
falls off with distance from its prototype.

**Alternative (H2, exemplar).** A speaker stores many remembered examples per
word and names a chip by its summed similarity to all of them (Nosofsky, 1986).

**Alternative (H3, boundary).** Categories are fixed by learned boundaries and
best examples are a side effect (Roberson et al., 2000). The model has no special
role for foci.

**Why WCS can test this.** Each speaker gave both a full naming map **and**
their own best examples. So the prototype model can be built from that
person's foci, with no circularity: the foci come from a separate task.

**Models.** Define p(word | chip) ∝ exp(−c · d(chip, prototype_word)^q) for the
prototype model, and the summed-similarity version of the same formula for
the exemplar model. Fit c, q and a per-word bias for each speaker. Compare with
held-out log-likelihood (5-fold cross-validation over chips) and AIC. Use
a mixed model across speakers to test whether one model wins more often, and
whether the winner depends on vocabulary size.

**Pilot (400 speakers, no fitting).** Nearest own focus predicts a speaker's
naming with **57%** accuracy; always answering with the speaker's own most frequent
word gets 31%, and chance (1 / number of words) is about 15%. A 1-nearest-neighbour exemplar model gets 71%, but that
comparison is **unfair**: it sees 329 already-labelled chips. A real test must give
both models the same information. The likely design is to fit on a training half
of the chips and test on the held-out half, with the prototype model also allowed
to fit its gradient.

**Figures and tables.**
- Fig 1: one speaker's naming map vs the maps predicted by each model (using `plotValues`).
- Fig 2: per-speaker difference in held-out log-likelihood (prototype − exemplar), as a histogram, coloured by number of terms.
- Fig 3: prediction accuracy by distance from the focus (centre vs edge of categories).
- Table: models (rows) × mean log-likelihood, AIC, % of speakers best fit, number of free parameters.

**Limitations specific to WCS.**
1. **The exemplar model has a home advantage.** The only "exemplars" available
   are the same chips being predicted. A fair comparison needs held-out testing
   and a matched number of parameters. This is the main design risk.
2. **26% of foci fall outside the speaker's own category.** You must decide
   whether to keep them (a test of the prototype idea) or treat them as noise.
   Either way, report it.
3. **Best examples were chosen after naming** (in the WCS procedure the naming
   task came first). A speaker may pick the centre of the region they had already
   named. That makes the prototype model partly circular, and it echoes Abbott
   et al. (2016), who predict foci *from* category extent. Your framing must be
   the opposite direction, and you must state this explicitly.
4. **Chips sit on the outer surface of colour space only**, so "distance to the
   prototype" never passes through the interior (pale and greyish colours).
5. **Novelty risk.** Abbott et al. (2016) went from category extent to foci; a
   per-speaker comparison of prototype and exemplar models in the other
   direction does not appear in the papers I checked. That check was not exhaustive.

**Feasibility:** high. All required data exists per speaker; the models are about 100
lines of numpy/scipy; fitting 2,600 speakers × 2 models takes minutes.

---

## B. Are colour categories convex regions of perceptual space?

**Hypothesis.** Natural categories are convex regions of a conceptual space
(Gärdenfors, 2000). In colour terms: if two chips share a name, every chip
between them should too.

**Alternative.** Categories are only connected regions on the chart grid
(neighbouring chips), and any convexity in CIELAB is a side effect of that.

**Method.** For each category, compute the share of chips inside its CIELAB
convex hull that carry its name. Compare against two baselines: random
same-size categories, and random **connected** regions on the chart grid.
Do this per speaker, not just per language.

**Pilot.** Language-level categories: 0.94 convexity vs 0.43 for random
same-size sets (704 categories). The random baseline is too weak, though, because
random scattered chips are trivially non-convex. The real test is the
connected-region baseline.

**Limitations.**
1. **Already done.** Jäger (2010) tested convexity on WCS and found it holds.
   You would need a new angle, e.g. individual speakers, or whether *less*
   convex categories are the ones speakers disagree on.
2. **The surface-only problem is severe here.** The convex hull of chips on a
   curved surface covers interior space with no chips in it. Measured convexity
   therefore depends on stimulus geometry as much as on the mind.
3. Small categories (fewer than 4 chips, i.e. fewer than a 3-D hull needs) can't be measured,
   which biases the sample toward large categories.

**Feasibility:** high. **Novelty:** low unless reframed.

---

## C. Are categories graded, so that speakers disagree most far from the best example?

**Hypothesis.** Category membership is graded (Kay & McDaniel, 1978). If so,
speakers should disagree more as a chip moves away from the best example, even
after accounting for how close the chip is to a boundary.

**Alternative.** Membership is all-or-none, and disagreement is just noise about
where the boundary lies. Distance to the boundary should then explain
disagreement on its own.

**Method.** Per language, compute naming entropy per chip (how much speakers
disagree). Regress it on (i) distance to the nearest language-level focus and
(ii) distance to the nearest boundary in the most-common-term map, with a
random effect for language. Use the comparison of the two predictors as the test.

**Pilot.** Distance to the nearest focus vs naming entropy: median ρ = 0.16
across languages, positive in 81 of 110. The effect is real but **weak**.

**Limitations.**
1. **The two predictors are highly correlated** (far from the focus usually means
   near a boundary). Expect collinearity, so plan for a residual or partial-correlation analysis.
2. Graded membership can only be seen **across** speakers, because each speaker
   answers once. So "graded in one mind" and "speakers disagree" can't be
   separated. This is a conceptual limitation.
3. With about 25 speakers per language, entropy per chip is noisy.

**Feasibility:** high. **Novelty:** moderate. **Effect:** weak in the pilot.

---

## D. Do individual speakers trade off simplicity and accuracy efficiently?

**Hypothesis.** Individual speakers' naming systems sit near the
information-bottleneck efficiency frontier (Zaslavsky et al., 2018), not just
the language-wide averages.

**Alternative.** Efficiency only appears in the aggregate; individuals are noisy
and far from the frontier.

**Method.** Use the published IB colour model (Zaslavsky et al.: perceptual noise
model + need distribution) to compute the frontier. Place each speaker's system
on the complexity–accuracy plane and measure how far each one is from the
frontier.

**Limitations.**
1. **A single speaker gives 0/1 data** (one answer per chip), so their encoder
   is deterministic. Deterministic encoders sit at a specific spot, systematically
   different from the averaged ones. Individuals and languages are therefore not
   directly comparable.
2. Requires their perceptual model and need prior. Code exists, but understanding
   and adapting it is the bulk of the month.
3. The result partly depends on modelling choices you didn't make, which is hard to
   defend in the individual Q&A.

**Feasibility:** medium. **Novelty:** good, **risk:** high.

---

## Recommendation

**A** is the best fit for the grading: a classic debate in cognitive science
(prototype vs exemplar vs boundary), formal models with fitted parameters,
held-out model comparison, and a use of WCS that few people make (pairing each
person's foci with their naming). The main risk (the exemplar model's home
advantage) has a clear fix, and the 26% of foci outside the speaker's own
category is itself a discussion point.

C pairs naturally with A as an extra analysis: graded prototype models predict
the disagreement pattern in C.

## References

- Abbott, J. T., Griffiths, T. L., & Regier, T. (2016). Focal colors across languages are representative members of color categories. *PNAS, 113*(40), 11178–11183.
- Gärdenfors, P. (2000). *Conceptual Spaces: The Geometry of Thought.* MIT Press.
- Heider, E. R. (1972). Universals in color naming and memory. *Journal of Experimental Psychology, 93*(1), 10–20.
- Jäger, G. (2010). Natural color categories are convex sets. In *Logic, Language and Meaning* (LNCS 6042), 11–20. Springer.
- Kay, P., & McDaniel, C. K. (1978). The linguistic significance of the meanings of basic color terms. *Language, 54*(3), 610–646.
- Nosofsky, R. M. (1986). Attention, similarity, and the identification–categorization relationship. *Journal of Experimental Psychology: General, 115*(1), 39–57.
- Roberson, D., Davies, I., & Davidoff, J. (2000). Color categories are not universal: Replications and new evidence from a stone-age culture. *Journal of Experimental Psychology: General, 129*(3), 369–398.
- Rosch, E. H. (1973). Natural categories. *Cognitive Psychology, 4*(3), 328–350.
- Shepard, R. N. (1987). Toward a universal law of generalization for psychological science. *Science, 237*(4820), 1317–1323.
- Zaslavsky, N., Kemp, C., Regier, T., & Tishby, N. (2018). Efficient compression in color naming and its evolution. *PNAS, 115*(31), 7937–7942.
