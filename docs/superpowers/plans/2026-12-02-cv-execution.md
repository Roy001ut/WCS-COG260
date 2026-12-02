# CV Execution Machinery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the model-evaluation code so it does what Roy approved (E1–E4): nested 5-fold tuning with matching fold type, a Newton solver, widenable grids, per-chip storage for every grid value, and learning-curve runs. Then tune the grids on the 214 pilot speakers.

**Architecture:** Models become small "spec" objects (a grid plus a predict function that returns log-probabilities without lapse). A new CV module runs outer folds, inner 5-fold selection and storage for any list of specs. The lapse ε is applied afterwards: it only needs p(observed word), so we store log p(observed word) without lapse once per grid value and apply every ε later. A parallel runner writes one `.npz` file per speaker and scheme, and can resume. Statistics, figures and the notebook come in a later plan, once the open design questions are settled.

**Tech Stack:** Python 3.11 in `.venv` (numpy 2.4, scipy 1.17, pandas 3.1). No new packages. pytest is not installed, so tests are plain `test_*` functions in `tests/`, run by `tests/run_tests.py`.

**Spec:** `docs/2026-12-02-design-decisions.md` (E1–E4) plus the approved baseline `docs/notes_models_evaluation_statistics.md`. Background: `docs/HANDOFF-2026-12-01.md`.

## Global Constraints

- Git repo (remote `https://github.com/Roy001ut/WCS-COG260.git`). Commit from the command line only (`git add <files>` then `git commit -m "..."`), with the configured identity (Roy Jin). **No `Co-Authored-By` or any other AI attribution line in commit messages; no AI tool may appear as author or contributor.** Push only after Roy says so. Commit message style: `feat: ...`, `test: ...`, `fix: ...`.
- Results under `outputs/cv/` and the raw data are not committed (see `.gitignore`).
- At most 10 worker processes; set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` in each worker.
- No new packages and no package upgrades.
- Do not run the full sample. The only runs in this plan are tests, a timing run on 3 speakers, and the grid check on the 214 pilot speakers (Task 6). **Ask Roy before Task 6 runs.**
- Inner tuning: 5 folds, same fold type as the outer split (E1). A test chip, inner or outer, is scored only if its word has ≥ 3 training chips in that split.
- ε minimum is 1e-5 and ε is never 0. The "off" end of a grid (s = 0, which makes a target model equal to D-0) must be in the grid and never counts as a boundary hit (E2).
- Every speaker, scheme, model and grid value gets per-chip outer log2 p stored (E4).
- Learning curve: random scheme only, training share 20% and 60% of the speaker's chips (80% is the main run), word-stratified subsample, the same subsample for every model in a fold, fixed seed (E3).

## Review Focus

1. **Words missing from a training split** (a word has 0 chips in the inner train set, or no other-speaker focus for G-lang/D-lang): p(observed) may be 0. It must be stored as −inf and become finite after the lapse, never NaN. Tested in Task 1 and Task 3.
2. **Blocked inner folds near the hue wrap-around** (outer strip 0 or 9): the 5 inner strips must still be 5 distinct strips, none equal to the outer strip. Tested in Task 2.
3. **Tiny speakers** (K = 2 words, or few chips after the 20% subsample): inner folds may score no chips. Selection must skip those folds, not crash or divide by zero. Tested in Task 3.
4. **Newton at very small λ** (0.1) with a word that has 1–2 training chips: the solver must converge (max |gradient| < 1e-6), not blow up. Tested in Task 1.
5. **Resume after a crash:** rerunning the runner must skip speakers whose file already exists and is readable, and redo a half-written file. Tested in Task 5.

---

### Task 0: Repository setup

**Files:**
- Create: `.gitignore`

- [ ] **Step 1:** `git init -b main` in the project root; `git remote add origin https://github.com/Roy001ut/WCS-COG260.git`.
- [ ] **Step 2:** `.gitignore` (contents as approved by Roy): `.venv/`, `data/`, `outputs/cv/`, `backups/`, `scripts.zip`, `proposal$f.pdf`, `course_material/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.tmp.npz`.
- [ ] **Step 3:** Check `git status` lists no file over 5 MB and nothing from the ignored folders.
- [ ] **Step 4:** Initial commit of the current state (before any Task 1 edit), so the old code stays in history: `git add -A && git commit -m "chore: project state at proposal"` (no AI attribution). Do not push until Roy says so.

### Task 1: Newton solver and model specs

**Files:**
- Modify: `scripts/wcs_models.py`
- Create: `tests/run_tests.py`, `tests/test_models.py`

**Interfaces:**
- Produces:
  - `fit_softmax(X, y, K, T, lam, b_ridge=1e-4) -> (W: (K,3), b: (K,))`, same signature as now, Newton's method with backtracking line search, converged when max |gradient| < 1e-6 or after 100 iterations. Port it from `scripts/diagnostics_2026-12-01/matched_inner/newton.py::newton`, started at the target `T` (NaN rows → 0).
  - `@dataclass ModelSpec: name: str; grid: list[tuple]; predict: Callable[[tuple, Speaker, ndarray Xtr, ndarray ytr, ndarray Xte], ndarray]`. `predict` returns (n_te, K) natural-log probabilities **without lapse**, rows normalised, −inf allowed.
  - `make_specs(grids: Grids) -> dict[str, ModelSpec]` with keys `G-focus, G-lang, G-cent, E-kde, E-kde-mean, D-0, D-cent, D-focus, D-lang`.
  - `@dataclass Grids: sigma, h, lam, s, eps` (numpy arrays). `DEFAULT_GRIDS` starts as: sigma `[4,6,8,11,15,20,28,40,56,80]`; h `[2,3,4,6,8,11,15,20,28,40]`; lam `[0.1,1,10,100,1000,10000]`; s `[0, 1/160², 1/80², 1/40², 1/20², 1/10²]`; eps `[1e-5,1e-4,1e-3,1e-2,3e-2,0.1,0.2]`. Task 6 may change these values.
  - D-0's grid is `[(lam, 0.0) for lam in grids.lam]`; the other D models use every `(lam, s)`.
  - `E-kde-mean` = E-kde with each word's summed similarity divided by that word's number of training chips. This is the professor's normalisation question; which one is the main result is still Roy's decision.
  - Keep `with_lapse`, `picked`, `log_prior`, `class_centroids`, `build_speakers`, `consensus_table`, `r_cons_logp` unchanged. Remove `_select`, `_fit_and_predict`, `MODELS`, `evaluate_speaker` (replaced by Task 3). `run_pilot.py` will stop working; that is expected, since it is history.

- [ ] **Step 1: Write the tests** in `tests/test_models.py`:
  - `test_newton_matches_lbfgs`: on 5 speakers from `build_speakers()` with T = 0 and lam = 100, the probabilities from the new `fit_softmax` match a scipy L-BFGS fit of the same objective (keep the old L-BFGS code as a private helper `_fit_softmax_lbfgs` in the test file) within 1e-4.
  - `test_newton_converges_small_lambda`: lam = 0.1 on a speaker whose smallest word has ≤ 2 chips; max |gradient| at the solution < 1e-6. Expose the gradient by having `fit_softmax` accept `return_info=False` and return `(W, b, info)` with `info["grad_max"]` when it is True.
  - `test_specs_rows_normalised`: for every spec and its first and last grid value on one speaker, `logsumexp(predict(...), axis=1)` ≈ 0 within 1e-9.
  - `test_missing_word_minus_inf`: G-lang on a speaker where `lang_focus` has a NaN row gives −inf in that column, and `with_lapse(lp, 1e-5)` is finite everywhere.
  - `test_kde_mean_vs_sum`: on a toy case (word 0 has 1 training chip at x = 0, word 1 has 9 chips at x = 0, h = 5), for a test chip at x = 0, sum gives p(word 1) = 0.9 and mean gives 0.5.
  - `test_s_zero_equals_d0`: D-cent at `(lam, 0.0)` predicts the same as D-0 at `(lam, 0.0)` within 1e-8.
- [ ] **Step 2:** Write `tests/run_tests.py`: import each `tests/test_*.py`, call every function whose name starts with `test_`, print PASS/FAIL with the traceback, exit 1 if any fail. Optional argument: a module name to run only that file.
- [ ] **Step 3:** Run `.venv/Scripts/python.exe tests/run_tests.py test_models`. Expected: failures (names not defined).
- [ ] **Step 4:** Implement the changes in `scripts/wcs_models.py` as listed under Interfaces.
- [ ] **Step 5:** Run the tests again. Expected: all PASS.
- [ ] **Step 6:** Commit the task's files (`git add` the files listed under **Files**, then `git commit -m "<type>: <what>"`, no AI attribution).

### Task 2: Folds (outer, inner, learning-curve subsample)

**Files:**
- Create: `scripts/wcs_cv.py`, `tests/test_folds.py`

**Interfaces:**
- Produces, in `scripts/wcs_cv.py`:
  - `outer_folds(sp, scheme, chips, seed=0) -> ndarray[int]` (one label per chip). `"random"` = `wcs_models.random_folds(sp.y, 5, seed)`; `"blocked"` = `wcs_models.blocked_folds(sp.cnum, chips)`.
  - `inner_folds(sp, train_mask, scheme, outer_label, chips, seed) -> ndarray[int]` of length `train_mask.sum()`, values 0–4 for validation folds and −1 for "always train".
    - random: `random_folds(y_train, 5, seed + 1)`.
    - blocked, chromatic chips: the outer test strip is `outer_label`. The remaining strips in hue order are `[(outer_label + 1 + i) % 10 for i in range(9)]`; inner fold j is the strip at position 2j (positions 0, 2, 4, 6, 8). Chips in the other 4 strips get −1.
    - blocked, achromatic chips (col 0) in the training set: sort their row letters and give the k-th one inner fold `k % 5`.
  - `subsample_train(y, train_mask, n_target, seed) -> ndarray[bool]`: keeps `n_target` of the training chips, word-stratified (each word keeps `round(n_target * share)` chips, at least 1 if it had any; then trim or add at random so the total is exactly `n_target`).

- [ ] **Step 1: Write the tests:**
  - `test_blocked_inner_distinct`: for outer_label in 0..9, the 5 inner strips are distinct, exclude outer_label, and each of the 5 inner folds contains chips (use any speaker with ≥ 300 chips).
  - `test_inner_disjoint_from_test`: no chip appears both in the outer test set and in any inner fold.
  - `test_random_inner_covers_train`: under random, every training chip is in exactly one inner fold (no −1).
  - `test_subsample_size_and_strata`: on a speaker with 320 chips, `n_target = round(0.2 * 320)` gives exactly 64 chips, and every word with ≥ 5 training chips keeps ≥ 1.
  - `test_subsample_deterministic`: same seed → same mask.
- [ ] **Step 2:** Run `tests/run_tests.py test_folds`. Expected: FAIL.
- [ ] **Step 3:** Implement the three functions.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit the task's files (`git add` the files listed under **Files**, then `git commit -m "<type>: <what>"`, no AI attribution).

### Task 3: Evaluate one speaker (nested selection + full storage)

**Files:**
- Modify: `scripts/wcs_cv.py`
- Create: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `ModelSpec`, `Grids`, `with_lapse`, `r_cons_logp` (Task 1); fold functions (Task 2).
- Produces: `evaluate(sp, scheme, chips, specs: dict, eps_grid, seed=0, train_share=None, counts=None, own_terms=None) -> dict`. `train_share=None` means the normal run; 0.2 or 0.6 means the learning curve (random only; raise `ValueError` for blocked). Returns a dict of numpy arrays:
  - `cnum, y` (n,), `fold` (n,), `K` (scalar), `eps` (n_eps,)
  - `scored` (n,) bool: the chip's word has ≥ 3 training chips in its outer fold (after subsampling when `train_share` is set)
  - per model `m`: `m|theta` (n_theta, p) float; `m|outer` (n_theta, n) float32 = log2 p(observed word) **without lapse**, from a fit on the full outer training set (NaN for unscored chips); `m|inner` (n_folds, n_theta, n_eps) float64 = summed inner validation log-likelihood (nats, with lapse) over the 5 inner folds; `m|choice` (n_folds, 2) int = argmax index (theta, eps) of `m|inner` for each outer fold, ties → the lowest index.
  - `R-cons|outer` (n,) when `counts` is given (no grid, no lapse; its α = 0.5 smoothing stays as now).
- Inner scoring: an inner validation chip counts only if its word has ≥ 3 chips in that inner training set. An inner fold with no scored chip adds 0.

```
for each outer fold f:
    train = fold != f (then subsample_train if train_share)
    inner = inner_folds(...)
    for each model, each theta:
        for j in 0..4: lp = predict(theta, sp, X[train & inner!=j], y[...], X[inner==j]); add picked(with_lapse(lp, e)) over scored val chips, for every e
        lp = predict(theta, sp, X[train], y[train], X[test & scored]); store picked(lp)/log 2
    choice[f] = argmax over inner sums
```

- Also produce `chosen_bits(res, model) -> ndarray (n,)`: for each scored chip, log2 of the lapsed probability `(1−ε)·p + ε/K` at its fold's chosen (theta, ε), computed from `m|outer`. This is the per-chip score used everywhere afterwards.

- [ ] **Step 1: Write the tests:**
  - `test_shapes`: for one speaker under both schemes, every array has the shapes listed above.
  - `test_chosen_bits_matches_direct`: for one fold, refit at the chosen (theta, ε) and compute `picked(with_lapse(lp, eps))/log 2` directly; it equals `chosen_bits` within 1e-5.
  - `test_no_test_leak`: changing the observed words of the outer test chips (permute `y` on the test fold only) leaves `m|inner` and `m|choice` for that fold unchanged.
  - `test_unscored_are_nan`: `m|outer` is NaN exactly where `scored` is False.
  - `test_k2_speaker_runs`: a speaker with K = 2 runs under random with `train_share=0.2` without error, and `chosen_bits` is finite on scored chips.
  - `test_blocked_train_share_raises`.
- [ ] **Step 2:** Run `tests/run_tests.py test_evaluate`. Expected: FAIL.
- [ ] **Step 3:** Implement `evaluate` and `chosen_bits`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Timing: run `evaluate` on 3 speakers (median, largest and smallest K) for both schemes with all specs, print seconds per speaker, and extrapolate to 2,243 speakers on 10 processes (plus the learning-curve runs for 2 models). Report the estimate to Roy in the task summary. If the full run would exceed 16 hours, stop and tell Roy before going on.
- [ ] **Step 6:** Commit the task's files (`git add` the files listed under **Files**, then `git commit -m "<type>: <what>"`, no AI attribution).

### Task 4: Storage

**Files:**
- Create: `scripts/wcs_store.py`, `tests/test_store.py`

**Interfaces:**
- Consumes: the `evaluate` result dict (Task 3).
- Produces:
  - One file per speaker × scheme × model (Roy 2026-12-02, so a model added later runs alone without touching the others). `result_path(run_dir: Path, scheme_tag: str, model: str, lnum, spkr) -> Path` = `run_dir / scheme_tag / model / f"{lnum}_{spkr}.npz"`. Each file holds the shared arrays (`cnum, y, fold, K, eps, scored`) plus that model's `theta, outer, inner, choice` (without the `model|` prefix). `R-cons` is stored as its own model folder. `save_result` and `load_result` work on one such file; Task 3's `evaluate` result is split by model before saving. Scheme tags are `random`, `blocked`, `random_f20`, `random_f60`.
  - `save_result(path, res)`: writes with `np.savez_compressed` to `path.with_suffix(".tmp.npz")`, then renames to `path`, so a crash never leaves a half-written `path`. The `|` in keys is kept.
  - `load_result(path) -> dict`.
  - `is_done(path) -> bool`: the file exists and `np.load` opens it.
  - `summarize(run_dir, scheme_tag) -> DataFrame` reads every model folder under the tag, one row per speaker × model: `lnum, spkr, model, K, n_scored, bits` (mean `chosen_bits`), `se`, `theta_median`, `eps_median`. Also writes it to `run_dir / f"summary_{scheme_tag}.csv"`.

- [ ] **Step 1: Write the tests:** `test_roundtrip` (save then load gives equal arrays, including −inf and NaN); `test_split_by_model` (splitting one `evaluate` result writes one file per model and each has identical `fold` and `scored`); `test_tmp_not_done` (only a `.tmp.npz` present → `is_done` False); `test_summary_bits` (for one saved speaker, `summarize` bits equals `nanmean(chosen_bits)`).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit the task's files (`git add` the files listed under **Files**, then `git commit -m "<type>: <what>"`, no AI attribution).

### Task 5: Parallel runner

**Files:**
- Create: `scripts/run_cv.py`, `tests/test_runner.py`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: the CLI `python scripts/run_cv.py --sample {pilot,all,FILE.csv} --schemes random,blocked[,random_f20,random_f60] --models all|M1,M2 --out outputs/cv/<run_name> --workers 10`
  - `pilot` = the 214 `(lnum, spkr)` pairs in `outputs/pilot_results.csv`; `all` = every speaker from `build_speakers()`; a CSV = its `lnum,spkr` columns. Which sample the main run uses is still Roy's decision, so there is no default.
  - `--models` limits the specs. Learning-curve tags use only the models given and refuse `all` (E3: only the main-test pair).
  - The grids come from `outputs/cv/grids.json` if it exists (written by Task 6), else `DEFAULT_GRIDS`. A copy of the grids used is saved as `<out>/grids.json`.
  - Skips (speaker, scheme, model) triples where `is_done`; `evaluate` is called with only the models still missing for that speaker and scheme. The fold labels and subsamples depend only on the speaker and seed, never on which models run, so a model added later is paired with the old ones on identical splits. Prints progress every 50 speakers with the elapsed time and the estimated time left. Worker count is capped at 10.
  - At the end, runs `summarize` for each scheme tag.

- [ ] **Step 1: Write the tests:** `test_resume` (run 2 pilot speakers with `--models G-cent` into a temp dir; delete one file and add a fake `.tmp.npz` for it; rerun; only that speaker is recomputed, checked via file modification times); `test_add_model_later` (run 1 speaker with `--models G-cent`, then rerun with `--models G-cent,G-focus`: the G-cent file is untouched and the new G-focus file has the same `fold` array); `test_lc_requires_models` (the `random_f20` tag with `--models all` exits with an error).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS. Then run the whole suite `tests/run_tests.py`. Expected: all PASS.
- [ ] **Step 5:** Commit the task's files (`git add` the files listed under **Files**, then `git commit -m "<type>: <what>"`, no AI attribution).

### Task 6: Grid boundary check on the pilot (E2) — ask Roy first

**Files:**
- Create: `scripts/grid_check.py`

**Interfaces:**
- Consumes: the stored results (Task 4).
- Produces: `boundary_report(run_dir, scheme_tag, grids) -> DataFrame` with one row per model × parameter (sigma, h, lam, s, eps) × end (low/high): the share of (speaker, outer fold) choices at that end. Rows where the end is "off" (s = 0) are marked `off_end=True` and never count as a hit. The CLI prints the rows with share ≥ 5% and writes `run_dir/boundary_report.csv`.

- [ ] **Step 1:** Implement `grid_check.py`. Test it by hand on the Task 5 test output: the printed shares add up correctly for one model.
- [ ] **Step 2: Ask Roy** for the go-ahead to run the 214 pilot speakers with both schemes and all models (estimated time from Task 3 Step 5).
- [ ] **Step 3:** Run `run_cv.py --sample pilot --schemes random,blocked --models all --out outputs/cv/grid_tune_1`, then `grid_check.py outputs/cv/grid_tune_1`.
- [ ] **Step 4:** For each parameter end with share ≥ 5%, add one more value on that end (×√2 spacing for sigma and h; ×10 for lam; ÷2 in 1/σ units for s; ÷10 for eps, never below 1e-5) and rerun only the affected models into `grid_tune_2`, and so on until every share is < 5%, or until 3 rounds have run (then report to Roy). Only the 214 pilot speakers are used.
- [ ] **Step 5:** Write the final grids to `outputs/cv/grids.json` and add a short "final grids" table to `docs/2026-12-02-design-decisions.md` under E2. Report the grids and the boundary shares to Roy before they are frozen.
- [ ] **Step 6:** Commit the task's files (`git add` the files listed under **Files**, then `git commit -m "<type>: <what>"`, no AI attribution).

---

## Not in this plan (later plan, after Roy's design decisions)

Choice of the main-test control and which models run in the full sample; which E-kde normalisation is the main result; the sample (with or without the 214 pilot speakers) and the decision rules; the ≥ 100 scored chips per speaker filter (applied from `summary_*.csv` `n_scored`, so it needs no rerun); the full run; statistics (bootstrap, sign-flip, Holm); figures; gradedness; the analysis notebook that the course requires.
