> **已被 [2026-12-01-completion-plan.md](2026-12-01-completion-plan.md) 取代（2026-12-01）。**

# Project execution plan: Do best examples shape colour categories?

COG260 · WCS · written 2026-11-18, after the proposal pilot.
Companion to `project_spec_v2.md` (the *what*); this file is the *how and when*.

Weeks count from the proposal submission (Week 0). Set real dates once the
Q&A slot and report deadline are announced.

---

## 0. The deliverables

| Stage | What | Format | Points | Who |
|---|---|---|---|---|
| I | Proposal (about 2 pages) + feasibility appendix (notebook PDF) | PDF on Quercus | 10 | one copy for the pair |
| II | Individual Q&A, 5–6 min, plus own slides/notes titled with the project title and `NAME (partner: NAME)` | slides/notes on Quercus | 5 | each person separately |
| III | Final report, 4–6 pages, **rlevy/cogsci-template LaTeX** (zero credit otherwise), code appendix with per-block authorship comments, colour-coded authorship of sections | PDF on Quercus | 15 | one copy |

Late penalty: 1 point per hour. Aim to submit every stage a day early.

---

## 1. Week-by-week

### Week 0: proposal (now)
- [x] Data pipeline, inclusion rules, word-unit check, exclusion map
- [x] All 8 models + reference, random and blocked cross-validation
- [x] Pilot: 2 speakers per language
- [ ] Submit `proposal/proposal.pdf` + `proposal/appendix_notebook.pdf`

**Pilot findings (214 speakers, 7 min):** D-lang − D-cent ≈ 0 random, +0.010 [0.001, 0.019] blocked;
E-kde ≫ G-cent but D-0 > E-kde; all target models slightly below D-0; ε at the grid floor.
These set the Week 1 fixes below.

### Week 1: lock the method, run the full comparison
| Task | Done when |
|---|---|
| Decide open inclusion choices (§3 below) and write them into spec v2 | spec updated, changelog entry |
| ~~Fix the spec's "26%" and "10.8%" figures~~ (done 2026-11-19: 35.8% / 28.3%; 4.6% excluded among included speakers) | spec §2, §9, §11 updated |
| Extend `EPS_GRID` down to 1e-4 and `S_GRID` to smaller scales (so D-0 is nearly nested in the target models); rerun the pilot to confirm | pilot table updated |
| Add per-model "chips dropped by MIN_TRAIN" count to `run_pilot.py` output | column in the CSV |
| Full run: all 2,243 speakers × 2 schemes (`run_pilot.py` with all speakers; ~1–2 h on 20 processes) | `outputs/full_results.csv` |
| Main statistics: language-level Δ, two-stage bootstrap (10,000 draws), sign-flip test, Holm correction, % clear wins | Table 1 + Fig 2 drafts |

**Checkpoint (end of Week 1):** Fig 2 and Table 1 exist with the full data. If the
full run fails or is too slow, fall back to 5 speakers per language (≈ 535 speakers),
which is still enough for language-level inference.

### Week 2: understand the main result
| Task | Done when |
|---|---|
| Fig 1: one speaker, real naming vs G-focus / D-focus / E-kde | figure saved |
| Fig 3: gain over D-0 as a function of λ for each target | figure saved |
| Per-language view: which languages drive the D-lang − D-cent effect; moderators (K, category size, agreement) | exploratory table |
| Report ε distributions per model | supplementary table |

### Week 3: second test + robustness
| Task | Done when |
|---|---|
| Gradedness (spec §7): entropy vs d_focus / d_boundary, real-data mixed model, model curves within equal-access groups, simulation with matched estimators | Fig 4 |
| Robustness (spec §9): "other" class, free exponent q, multi-chip foci, drop off-category foci, coverage 0.9 | one robustness table: does each main Δ keep its sign? |
| Fig 5: excluded-chip map (already in the notebook; polish) | figure saved |

Skip CAM16-UCS and the optional extensions unless Weeks 1–2 finished early.

### Week 4: write and present
| Task | Done when |
|---|---|
| Clone rlevy/cogsci-template, set up Overleaf or local LaTeX | template compiles |
| Write report: Abstract, Intro (H1 + alternatives H2, H3), Methods, Results, Discussion, References (≥ 5) | 4–6 pages |
| Final notebook: one clean, executed notebook that reproduces every figure; authorship comment on each code block | PDF appendix |
| Q&A slides/notes (each person writes their own) | submitted |

---

## 2. Division of labour (fill in for a pair)

Suggested split so each person can defend the whole project in the Q&A:

| Area | Person A | Person B |
|---|---|---|
| Models and cross-validation (§3–4 of the spec) | lead | review |
| Statistics and main figures (§6, Figs 2–3) | review | lead |
| Gradedness test (§7, Fig 4) | lead | review |
| Robustness table (§9) | review | lead |
| Report sections | Intro, Methods | Results, Discussion |

Both people should be able to explain the shrinkage penalty and the D-lang vs D-cent logic:
that is the core claim and the most likely Q&A question.

---

## 3. Decisions still open

| Decision | Options | Recommendation |
|---|---|---|
| Minimum evaluated chips per speaker | none / ≥ 100 | ≥ 100 (drops 21 speakers); report both |
| Words without a D-lang target (2%) | target 0 (current) / unpenalised | keep target 0; it equals D-0 for those words, so it can only make D-lang look *less* like a focus effect |
| Dictionary mismatches (19 naming / 84 focus abbreviations not in `dict.txt`) | ignore / manual map | ignore; abbreviations already match between naming and foci files |
| Hyperparameter tuning | inner validation split (current) / leave-one-out | keep the split; note the deviation in Methods |

---

## 4. How results map to conclusions

Decide this **before** looking at the full results, so the report isn't written to fit them.

| Full-run outcome | Conclusion |
|---|---|
| D-lang − D-cent > 0, CI excludes 0, both CV schemes | Shared best examples carry information about category extent beyond the extent itself → support for H1 |
| D-focus − D-cent > 0 but D-lang − D-cent ≈ 0 | Own foci help, but this can be explained by foci summarising the speaker's own naming (circularity caveat) → no clean support for H1 |
| Both ≈ 0 or < 0 | Foci add nothing beyond extent → consistent with H3 |
| G-cent − E-kde and D-0 − E-kde < 0 | Exemplar model wins at equal label access → support for H2 |
| Random and blocked CV disagree | Report both; blocked CV is the stronger test of generalisation |
| Everything ≈ 0 | The theories are not separable at WCS resolution; this is a reportable result (spec §5) |

---

## 5. Risks

| Risk | Sign | Response |
|---|---|---|
| Full run too slow | > 3 h estimate after 100 speakers | 5 per language, or drop one CV scheme from the full run and keep it for a subsample |
| Effects tiny (≈ 0.001 bits/chip) | pilot CIs straddle 0 | report total bits per speaker and % clear wins; the "indistinguishable" outcome is planned for |
| Optimiser not converging for some speakers | warnings, NaN bits | log `res.success`, rerun with higher maxiter, report count |
| Report over 6 pages | — | move robustness and ε tables to the appendix |
| References unchecked | Nosofsky (1986), Rosch (1973), Shepard (1987) | verify before the report |

---

## 6. Q&A preparation (each person)

Be ready to answer, in one or two sentences each:
1. What is the hypothesis and what are the alternatives?
2. Why compare D-lang with D-cent, and not just D-focus with D-0?
3. Why is D-focus vs D-cent weaker evidence (circularity)?
4. What does the shrinkage penalty do, and why are intercepts unpenalised?
5. Why use language as the unit of inference?
6. Why two cross-validation schemes?
7. What can WCS *not* tell us (one response per chip, foci collected after naming, excluded chips)?
