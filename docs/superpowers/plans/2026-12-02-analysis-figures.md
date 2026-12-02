# Analysis, Figures and Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the stored full-run results (`outputs/cv/full`) into the pre-registered statistics (D4–D6), Table 1, Fig 1–4 (D8, D8b, D9), and an executed analysis notebook for the report appendix.

**Architecture:** Three new modules: `wcs_stats.py` (per-speaker Δ, language aggregation, two-stage bootstrap, sign-flip test, Holm, clear wins), `wcs_full_fit.py` (full predicted distributions at selected parameters, for Fig 1 and the model curves in Fig 4), and `wcs_graded.py` (language-level entropy, distances, mixed models, simulation). `wcs_figures.py` draws everything from saved tables. `notebooks/analysis.ipynb` only calls these modules and shows the outputs, as the course requires analyses in a Jupyter notebook.

**Tech Stack:** numpy, scipy, pandas, statsmodels 0.15 (MixedLM), matplotlib 3.11, nbformat/nbconvert. No new packages.

**Spec:** `docs/2026-12-02-design-decisions.md` (E1–E5, D1–D10), `docs/notes_models_evaluation_statistics.md`.

## Global Constraints

- Commit from the command line under Roy's git identity; no AI attribution lines; push only when Roy says so.
- At most 10 processes, `OMP_NUM_THREADS=1`.
- Decision rules (D4) are applied exactly as written. Primary scheme random (D5). Holm family = the 4 proposal comparisons per scheme (D6); learning-curve 20% and 60% form their own family of 2 (D4).
- Speaker filter: ≥ 100 scored chips in the model files of that scheme (D3). The same speakers enter every comparison within a scheme.
- Bootstrap: 10,000 draws, seed 0. Sign-flip: 10,000 permutations, seed 0, two-sided, p = (count + 1) / (n + 1).
- Every code cell in the notebook starts with `# Author: ` followed by nothing (Roy and David fill it in).
- No statistics are reported to Roy until Task 1 tests pass; the first report applies D4 verbatim.

## Review Focus

1. **Speakers missing a model file** (crash mid-run, or a model that failed): the Δ table must use only speakers that have both models, and report how many were dropped.
2. **Languages with one speaker after filtering**: the bootstrap's within-language resample must still work (resample of size 1).
3. **Holm with ties or p = 1**: adjusted p must be monotone and capped at 1.
4. **Fig 4 chips whose language has fewer than 5 included speakers**: entropy is noisy; exclude languages with < 5 speakers from the gradedness regression and say how many.
5. **Words with no language focus** (a word only one speaker used): distance-to-nearest-focus ignores them, not NaN.

---

### Task 1: Statistics

**Files:** Create `scripts/wcs_stats.py`, `tests/test_stats.py`.

**Interfaces:**
- `speaker_delta(run_dir, tag, a, b, min_scored=100) -> DataFrame[lnum, spkr, delta, se_paired, n]`: per speaker, mean over chips scored in both of (bits_a − bits_b), with `bits` from `wcs_store.part_bits`; `se_paired` = sd of per-chip differences / √n.
- `language_mean(df) -> Series` (mean of `delta` within each `lnum`).
- `cluster_bootstrap(df, n=10000, seed=0) -> (lo, hi)`: resample languages with replacement, then speakers within each with replacement, statistic = mean of language means.
- `signflip_p(df, n=10000, seed=0) -> float` on language means.
- `holm(pvals) -> ndarray` adjusted p.
- `compare(run_dir, tag, pairs) -> DataFrame[comparison, delta, lo, hi, p, p_holm, n_lang, n_spk, share_a_wins, share_b_wins]` where a "clear win" is |delta| > 2·se_paired.

- [ ] **Step 1: Tests:** `test_holm_known` (p = [.01, .04, .03, .5] → [.04, .09, .09, .5]); `test_bootstrap_ci_covers_known_mean` (synthetic: 50 languages × 5 speakers, delta ~ N(0.1, 0.05); CI contains 0.1 and excludes 0); `test_signflip_null` (symmetric zero-mean data → p > .2); `test_single_speaker_language` (one language with 1 speaker runs); `test_speaker_delta_pairs_chips` (two fake model files where model a = model b + 0.5 on every chip → delta 0.5, se 0).
- [ ] **Step 2:** Run, expect FAIL. **Step 3:** Implement. **Step 4:** Run, expect PASS. **Step 5:** Commit.

### Task 2: Full predicted distributions

**Files:** Create `scripts/wcs_full_fit.py`, `tests/test_full_fit.py`.

**Interfaces:**
- `select_and_fit(sp, spec, eps_grid, seed=0) -> (theta, eps, P)` where P is (n_chips, K) probabilities with lapse for all of the speaker's chips. Selection = the same inner procedure as E1 (random 5-fold over all of the speaker's chips, `wcs_cv.inner_splits` with train = all chips); then fit on all chips.
- `run_full_fit(models=("G-focus","E-kde","D-0","G-cent"... as needed), sample="all", out=Path) `: parallel (10 workers), writes `outputs/cv/fullfit/<model>/<lnum>_<spkr>.npz` with `cnum`, `P`, `theta`, `eps`, `words`.
- *Ruling to confirm with Roy at plan review:* parameters for these descriptive fits are reselected on all chips (not taken from one outer fold), because Fig 1 and Fig 4 describe the speaker's whole chart.

- [ ] Steps: tests `test_rows_sum_to_one`, `test_matches_cv_predict_when_same_theta` (P equals `spec.predict` + lapse at the returned theta); FAIL → implement → PASS → commit.

### Task 3: Gradedness (D8, D8b)

**Files:** Create `scripts/wcs_graded.py`, `tests/test_graded.py`.

**Interfaces:**
- `language_table(speakers, terms, foci, chips) -> DataFrame[lnum, cnum, entropy, n_resp, modal, d_focus, d_boundary]`: entropy of all non-blank responses of included speakers; language focus per word = mean of speakers' focus centroids (one vote each); `d_focus` = CIELAB distance to the nearest language focus of any word; `d_boundary` = distance to the nearest chip with a different modal word. Languages with < 5 included speakers are dropped (count reported).
- `fit_mixed(df, slopes=False)` → statsmodels MixedLM `entropy ~ d_focus + d_boundary`, groups = lnum; `slopes=True` adds random slopes for both (robustness, post hoc). Returns the fitted result; also report corr(d_focus, d_boundary).
- `simulate_entropy(lnum, fullfit_dir, model, reps=100, seed=0) -> Series[cnum -> mean entropy]`: each speaker draws one word per chip from P; entropy across speakers; mean over reps.

- [ ] Steps: tests `test_entropy_known` (responses [r,r,o,o] → 1 bit), `test_d_boundary_zero_neighbour` (toy 1-D chart), `test_simulated_entropy_deterministic_model` (P one-hot → entropy equals the one-hot labels' entropy); FAIL → implement → PASS → commit.

### Task 4: Figures and Table 1

**Files:** Create `scripts/wcs_figures.py`; outputs in `outputs/figures/` (PDF + PNG) and `outputs/tables/table1.csv` (both committed; small).

- `fig1(speaker_key)`: 4 WCS charts (real, G-focus, D-focus, E-kde), foci circled. Speaker: language 61 speaker 5 (same as the proposal appendix), unless Roy picks another.
- `fig2()`: panels (a) random and (b) blocked: language-level Δ ± 95% CI for the 4 Holm comparisons; (c) learning curve: D-lang − D-cent at 20/60/80% (random).
- `fig3()`: x = λ (log), y = mean gain over D-0 at the same λ (bits/chip), one line per target (cent, focus, lang), s chosen by inner CV at each λ — computed from stored `inner` and `outer`.
- `fig4()`: x = d_focus (binned), y = entropy; real data mean ± SE per bin; 3 model curves (G-focus, E-kde, D-0).
- `table1()`: per model, free parameters (count), mean bits (95% CI) random and blocked, % clear wins vs D-0, median ε.
- [ ] Steps: one smoke test per figure on a 3-speaker temp run (file exists, axes labelled); commit.

### Task 5: Analysis notebook

**Files:** Create `notebooks/analysis.ipynb` (built by `scripts/make_analysis_notebook.py` with nbformat), executed with nbconvert; export PDF for the appendix.

- Sections: data and inclusion counts → main statistics (D4 table printed verbatim with the rule applied) → Table 1 → Fig 1–4 → robustness (E-kde-mean, random-slope gradedness, blocked).
- [ ] Steps: build, execute (`jupyter nbconvert --execute --to notebook --inplace`), check no error cells, commit.
