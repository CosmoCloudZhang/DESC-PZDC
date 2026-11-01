# c09_augment: retire the old R1; R1 and R2, mock augmentation of empty SOM groups, compared with R0

## 1. Branch and worktree

- Branch `card/c09_augment`, from the `development` commit that adds this version of the card. It was written against `development` at `c875496`; if `development` has moved since, read `git log c875496..development` before starting. Record the actual base commit in the report.
- Worktree, created once by Claude (reuse it; never re-create, reset or remove it):

  ```bash
  git -C /pscratch/sd/y/yhzhang/DESC-PZDC/development worktree add /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c09_augment -b card/c09_augment development
  # every later command: cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c09_augment && . ./ENV.sh && <command>
  ```
- Other cards may run at the same time: `c07_mocks`, whose noisy mocks this card needs, and `c04_rehearsal`. Never touch their worktrees, branches, jobs or outputs; follow only your own job ids.

## 2. Goal

**First,** the retired SOM-resampling recipe (the old R1) leaves the main line. Its code is already kept at the tag `archive/r1-resampling` (`documents/archive/r1_resampling.md`).

**Then,** two new training recipes add noisy Diffsky and CosmoDC2 mock galaxies to the SOM groups that the training set leaves empty:
- **R1** fills the groups that hold no labelled training object;
- **R2** fills the groups that hold no spectroscopic label.

The original training rows are kept as they are, with no resampling. The mocks are resampled so that the filled groups carry the test sample's occupancy.

**Finally,** the card compares R1 and R2 with R0 on all 16 scenarios. It judges them on the validation fold, where the training set has data, and in a cross-mock test inside the filled groups, where the validation fold has none.

## 3. Context

- **User's decisions, 1 November 2026** (quoted):
  > So, it looks like the SOM-based resampling of the original training samples do not work that well as we expects, what about now if we directly run the R2 phase, for the augmentation, we will still do the weighted resampling for the Roman Rubin and CosmoDC2, before the augmentation, and then we just do the augmentation for empty cells, to compensate, see how things work. No more weighted resampling for the training samples.

  > My proposal is to remove R1 totally since I know it will never work, so we just do two variants of augmentation, so the new R1 is no training object, new R2 is no spectroscopic label, archive all historical R1 implementations and results.

- **The archive** (`documents/archive/r1_resampling.md`):
  - **Code:** the old R1's code stays at the annotated tag `archive/r1-resampling` (`9bded2d`). Never create, move or delete a tag.
  - **Records:** the old R1's runs (SOM `20261031-01`, comparisons `20261031-01` and `20261031-02`) stay in place on CFS and are listed in `$PZDC_OUTPUT/archive/r1_resampling/INDEX.json`.
  - **Names:** records up to run `20261031-02` use "R1" for the retired recipe. From this card's run `20261101-02` on, R1 and R2 are the augmentation recipes.
  - **Still active:** c06's SOM run `20261031-02`, whose 1,000 groups are the units of R1 and R2, and the R0 fits of c06's comparison run `20261031-02`, which are this card's R0 reference.
- **What c06 showed** (values only in its records on CFS):
  - Task set 2 has many groups with test objects but no training object. Task sets 3–4 have almost none, because their many-band labels reach the faint test objects, but many of their groups have no spectroscopic label. Task set 1 has neither kind of empty group.
  - The validation fold has no objects in most of those groups. So the effect of the mocks inside them cannot be measured on the validation fold; that is why step 4 has a cross-mock test.

  What this means for R1 and R2: R1 changes mainly task set 2, and R2 changes task sets 2–4. In task set 2 every training label is spectroscopic, so R2 equals R1 there. In task set 1 both equal R0.
- **AGENTS.md rules this card relies on** (quoted):
  - "Recipes and mocks are chosen only on the validation fold, by the pre-registered rule."
  - "Estimator hyper-parameters are tuned only on the inner-tuning split of the rows the model is trained on: fold 0 for research comparisons, folds 0 and 1 for the final models (decision D7), the whole public file in harness runs."
  - "Non-detections and faint values are filled by the one shared function, the same way for references, targets and mocks."
  - "The decision rule (metrics, thresholds, seeds, bootstrap) is fixed before any results. Report every run, failed and worse ones included."
- **Earlier products (read-only):**
  - Folds and validation files: `$PZDC_OUTPUT/data/folds/20261031-01/` and `$PZDC_OUTPUT/data/evaluation/20261031-01/` (c01).
  - SOMs with groups: `$PZDC_OUTPUT/data/som/20261031-02/` (c06), loaded with `pipeline.selection.som.load` and turned into the runtime dict with `runtime_som(som, group=group)`.
  - c06's comparison, for the R0 cross-check: `$PZDC_OUTPUT/data/comparison/20261031-02/`.
  - **Noisy mocks** from c07's run `20261101-01`: `$PZDC_OUTPUT/data/mocks/20261101-01/{diffsky,cosmodc2}_{1yr,10yr}.hdf5`. Each file holds `object_id`, `redshift`, `pixel`, `mag_{b}_lsst` and `mag_{b}_lsst_err` (NaN for non-detections, like the public files), 1,000,000 rows. Their record is `$PZDC_OUTPUT/records/mocks/20261101-01/record.json`. c07 may still be running when this card starts; step 6 waits for that record. Each noisy file must have the sha256 that the record lists for it. This card never imports c07's code (`pipeline/mocks/` is not on `development`); it reads the files with `runtime.read_catalog`.
- **Earlier code this card keeps and builds on** (on `development`):
  - **`runtime.py`:** `BANDS`, `FEATURE_NAMES`, `LABEL_POLICY`, `REDSHIFT_MAX`, `derive_seed`, `read_catalog`, `fill`, `features`, `infer_depth`, `infer_simulation`, `labels` (it returns the redshift and a mask; a training row is spectroscopic when its supplied `redshift` is finite, otherwise many-band), `duplicate_mask`, `groups`, `grouped_split`, `fzb_train`, `fzb_predict`, `som_assign`, `target_fraction`, `systematic`, `_validate_som` (grouped), `train`, `estimate`, `save_model`, `load_model`.
  - **`compare.py`:**
    - the version-2 metrics (`biweight_location`, `biweight_scale`, `sigma_clip`, `weighted_median`, `outlier_rate`, `pit_values`, `pit_ks`, `pit_cvm`, `metric_values_v2`), `bootstrap_counts` and `promotion`;
    - the weights through `reweight.importance_weights`;
    - `fit_scenario`, `verdict_from`, `check_files`, `_seed_table`, `prepare`, `fit`, `verdict`, `check`, `compare_r0`, `reproduce_r0`;
    - the launchers `scripts/comparison/{fit,verdict}.sh` (each takes the run id).
- **Denylist** (never list, read or use): the organisers' data area `/global/cfs/cdirs/lsst/groups/PZ/data`, `nz_reserved.tgz` and any reserved or hidden truth, the full Cardinal and Flagship truth catalogues, v1's quarantined holdout products, and `admin_utils.evaluate_submission`, `run_submission` and `cleanup_submission_files`. Holdout rows (fold 2) are never used.

## 4. Files

- **May create or change:**
  - `pipeline/submission/runtime.py` (step 2's removals and step 3's additions only), `pipeline/submission/template.py` (the entry recipe check only, step 2), `pipeline/evaluation/compare.py` (steps 2 and 4);
  - `tests/test_runtime_r1.py`, renamed to `tests/test_runtime_pins.py` (step 2); `tests/test_runtime_augment.py` (new); `tests/test_evaluation_compare.py`; `tests/test_selection_som.py` (step 2 only);
  - `scripts/comparison/fit.sh` (time limit only, step 5).
- **Always allowed:** section 10 of this card.
- **Must not change:** everything else, and always `ENV.sh`, `AGENTS.md`, `pyproject.toml`, `config/entries.toml` and `documents/archive/`. In particular `pipeline/selection/`, `pipeline/data/`, the other submission modules, and what R0 computes.

## 5. Steps

Style: AGENTS.md section 5 and the docstring format of `pipeline/paths.py` (`Arguments`, `Returns`, `Raises`); blank lines inside suites keep their indentation; never run a formatter; runnable modules keep `def main(argv: list[str] | None = None) -> int` and the `__main__` guard. Commit after each step with a clear message (no metric values). Every command starts with `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c09_augment && . ./ENV.sh && `. The comparison run id is `20261101-02`.

1. **Start checks.**
   - **Read:** `AGENTS.md`, `CURRENT.md`, this card, `documents/archive/r1_resampling.md`, c06's card and report (`documents/tasks/c06_som100.md`), and in full `pipeline/submission/runtime.py`, `pipeline/submission/template.py`, `pipeline/evaluation/compare.py` and `pipeline/selection/som.py`.
   - **Run, in one command:** `git merge-base --is-ancestor 9ccb5fd HEAD && test "$(git rev-parse archive/r1-resampling^{commit})" = "$(git rev-parse 9bded2d)" && "$PYTHON" -s -P -m pipeline.data.folds --verify 20261031-01 && "$PYTHON" -s -P -m pipeline.data.truth --verify 20261031-01 && "$PYTHON" -s -P -m pipeline.selection.som check --run 20261031-02 && "$PYTHON" -s -P -m pipeline.evaluation.compare check --run 20261031-02 && test ! -e "$PZDC_OUTPUT/data/comparison/20261101-02" && test ! -e "$PZDC_OUTPUT/records/comparison/20261101-02" && echo READY`.
   - **Expected:** the two git checks print nothing and succeed; `PASS` twice; `som check OK: 16 maps`; `comparison check OK: 16 scenarios, 96 fits` (the last check of c06's comparison under its own rule before that code is retired); `READY`.
   - **Baseline:** then `ruff check pipeline tests && "$PYTHON" -s -P -m pytest`; record the test count as the baseline.
2. **Retire the old R1.** One commit, message "Retire the R1 resampling recipe (archived at archive/r1-resampling)".
   - **`runtime.py`:**
     - remove `R1_CAP`, `R1_MANYBAND_WEIGHT`, `cap_weights`, `kish`, `r1_multiplicity` and `_r1_samples`, the R1 branch of `train`, and any other code that exists only for the old R1 (its `model["r1"]` entry, its checks in `save_model`, `load_model` or `_model_metadata`, if any);
     - `train` accepts only `recipe="R0"` until step 3, and its docstring says so;
     - keep `som_assign`, `target_fraction`, `systematic` and `_validate_som`;
     - R0 computes exactly what it computed before.
   - **`template.py`:** the entry recipe check accepts `"R0"`, `"R1"` and `"R2"` (the new meanings), with the message `entry recipe must be R0, R1 or R2`.
   - **`compare.py`:**
     - remove `RULES["20261031-01"]` and `RULES["20261031-02"]`, the version-1 `metric_values`, the `RECIPES` constant, and the code that exists only for the old R1 (its fit branches, its diagnostics and its checks);
     - keep everything listed in section 3, `EXPECTED` (the per-scenario counts and seeds that `_seed_table` reads), `reproduce_r0` and `compare_r0`. `compare_r0` reads only R0's estimate files, so it still works against run `20261031-02`;
     - `RULES` is empty until step 4.
   - **Tests:**
     - `git mv tests/test_runtime_r1.py tests/test_runtime_pins.py`, then keep only what `_r0_digest` and `test_r0_unchanged` need, with `R0_DIGEST` byte for byte as before;
     - remove the old R1 tests and the c05 and c06 rule tests and end-to-end cases from `tests/test_evaluation_compare.py`, keeping every test of a function that section 3 keeps;
     - in `tests/test_selection_som.py`, the test that validated a grouped `runtime_som` through an R1 training now validates it with `runtime._validate_som(som, depth)` directly;
     - `tests/test_submission_runtime.py` stays as it is (its unsupported-recipe case still raises `ValueError`).
   - **Checks, then commit:** ruff, the full suite and `"$PYTHON" -s -P -m pipeline.selection.som check --run 20261031-02` (still OK).
     - `git grep -n -E "r1_multiplicity|_r1_samples|cap_weights|R1_CAP|R1_MANYBAND|\bkish\b" -- pipeline tests` must print nothing, and `git grep -n -F '"20261031-0' -- pipeline/evaluation/compare.py` must print no `RULES` key.
     - `git show HEAD:tests/test_runtime_pins.py | grep -c "R0_DIGEST"` must find the same digest literal as `git show <base>:tests/test_runtime_r1.py`.
3. **R1 and R2 in `runtime.py`.** c02's runtime rules hold:
   - ASCII only; no module-level import or class; imports inside functions, standard library and numpy only for this code; no `assert`; the file ends with one newline;
   - R0 computes exactly what it computed before, guarded by `test_r0_unchanged`.

   The additions:
   - **`mock_digest(catalog) -> str`:** the sha256 hex digest of the C-ordered `<f8` bytes of `numpy.column_stack` of `mag_{b}_lsst` and `mag_{b}_lsst_err` for b in `BANDS`, then `redshift`.
   - **`_validate_mocks(mocks, depth) -> list[dict]`:** `mocks` is a list of one or two dicts, each holding `name` (str, unique), `depth` (equal to the inferred `depth`), `sha256` (equal to `mock_digest(catalog)`) and `catalog`. The catalogue holds the 12 Rubin columns and `redshift`, all one-dimensional, of one length of at least 1. Otherwise raise `ValueError`.
   - **`train(..., recipe, seed, *, entry, version, som=None, mocks=None)`:**
     - `recipe` is one of R0, R1, R2;
     - R0 takes neither `som` nor `mocks`;
     - R1 and R2 need a grouped `som` (validated by `_validate_som`, with `group` present) and `mocks`;
     - any other combination raises `ValueError`;
     - update the docstring and the guard. Everything up to `grouped_split` stays as it is.
   - **`_augment_samples(som, matrix, subset, test_catalog, depth, fit, tune, actual_seed, mocks, recipe, zmax)`** returns `(x, z, take_fit, take_tune, diagnostics)`. `x` and `z` stack the training rows (`matrix`, the selected redshifts) above the kept mock rows; `take_fit` and `take_tune` index into them. Its parts:
     - **Units.** `unit = group[som_assign(codebook, matrix)[0]]`; `test_unit` the same for the test catalogue; `K = n_groups`; `q = target_fraction(test_unit, K)`. A training row's source is 0 (spectroscopic, finite supplied `redshift`) or 1 (many-band).
     - **Mock rows.** For each mock in the given order, keep the rows with finite `redshift` and `0 < redshift <= zmax`. Their features are `features(mock catalogue, depth)[0]`, filled by the same shared function, and their unit is `group[som_assign(codebook, features)[0]]`.
     - **Per part P in (fit, tune), with its index array `idx`:**
       - `n_g = bincount(unit[idx], minlength=K)`, and `s_g` the same over the rows with source 0;
       - the eligible groups E are `q_g > 0` and, for R1, `n_g == 0`, or for R2, `s_g == 0`;
       - `Q = sum(q[E])` and `N_out = sum(n_g)` over the groups not in E. If `Q == 0`, no mocks are added in that part. If `Q >= 1` or `N_out == 0`, raise `ValueError`;
       - the target total is `T = N_out / (1 − Q)`, and the deficit is `d_g = max(q_g × T − n_g, 0)` for g in E;
       - a group of E is **fillable** when at least one mock has a kept row in it. The deficits of the other groups are dropped and reported as `unfilled_mass = sum(q_g)` over them.
     - **Mock draws (the weighted resampling of the mocks).** Let `M = round(sum of the fillable deficits)`.
       - **Per-group counts:** choose integer counts with `systematic` on the fillable deficits, with size `M` and seed `derive_seed("augment", recipe, actual_seed, P, "groups")`, giving `c_g` and `sum(c_g) = M`.
       - **Within group g:** draw `c_g` mock rows with replacement, with `numpy.random.default_rng(derive_seed("augment", recipe, actual_seed, P, "rows"))`, going through the groups in ascending order. Each mock that has rows in g gets probability `1 / (number of such mocks)`, and the rows of one mock are equally likely.
       - **The part:** the part's training rows plus its drawn mock rows, shuffled with `derive_seed("augment-shuffle", recipe, actual_seed, P)`.
     - **Diagnostics:**
       - per part: `n_train`, `n_eligible_groups`, `eligible_mass`, `unfilled_mass`, `n_fillable_groups`, `n_mock_rows`, `n_mock_rows_by_mock`, `n_unique_mock_rows`;
       - at the top: `recipe`, `eligible = "no training object"` (R1) or `"no spectroscopic label"` (R2), `scheme = "group fill v1"`, `units = "groups"`, `n_units = K`, `zmax`, and per mock `name`, `sha256` and `n_kept`.
   - **Training.** For R1 and R2, `fzb_train(x[take_fit], z[take_fit], x[take_tune], z[take_tune], x[take_all], z[take_all], FZB_CONFIG)` with `take_all = concatenate([take_fit, take_tune])`. The model gains `model["augment"] = diagnostics`. R0 models stay exactly as before.
   - **Tests** in `tests/test_runtime_augment.py`, on a synthetic task-set-3-like case (spectroscopic and many-band rows) with a grouped SOM dict and two small synthetic mock catalogues (`monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")` before training):
     - eligibility for R1 against R2 on a hand-built case;
     - the target counts against a hand computation of `T` and `d_g`;
     - `Q == 0` gives the same booster bytes and PDFs as R0;
     - unfilled groups and `unfilled_mass`;
     - the `zmax` filter;
     - both mocks drawn in a group they share, and only one mock where only it has rows;
     - identical results on a second call;
     - `ValueError` for each wrong recipe, SOM or mock combination, and for a bad `sha256`, wrong depth or wrong columns;
     - a save/load round trip;
     - the runtime module rules (the c02 tests must still pass).

   Run ruff and the full suite; commit.
4. **`compare.py`.**
   - **Rule.** `RULES["20261101-02"]`, exactly: `{"recipes": ["R0", "R1", "R2"], "baseline": "R0", "n_seeds": 3, "clip_sigma": 3.0, "biweight_location_c": 6.0, "biweight_scale_c": 9.0, "abs_outlier_threshold": 0.2, "n_bootstrap": 1000, "interval": [2.5, 97.5], "som_rows": 100, "som_columns": 100, "som_groups": 1000, "som_units": "groups", "mock_run": "20261101-01", "mocks": ["diffsky", "cosmodc2"], "cross_mock": {"seed_index": 0, "n_objects": 20000, "n_bootstrap": 1000}, "weightings": ["weighted", "unweighted"], "metrics": ["abs_bias", "scatter", "abs_outlier", "pit_ks"], "secondary_metrics": ["outlier_3sigma", "pit_cvm"], "task_set_aggregation": "mean over its scenarios", "promotion": "per recipe and task set: no primary metric worsens on the weighted validation fold, and in both cross-mock directions at least two of four primary metrics improve and none worsens"}`.
     - **Arrays:** a point array is `(n_recipes, n_seeds, 2, n_metrics)`, and deltas are taken for each recipe against `baseline`.
     - **Seeds and R0:** the seeds come from `_seed_table()` as for c05 and c06, so that R0 reproduces c06's R0 fits.
   - **Inputs.** `prepare --run 20261101-02 --folds-run 20261031-01 --evaluation-run 20261031-01 --som-run 20261031-02` requires two things:
     - `som.settings` of the SOM run must match the rule (100, 100 and 1,000 groups), and `som.check` of that run must pass;
     - the mock record of `mock_run` must exist, and every noisy file's sha256 must equal its entry in that record.

     It stores the four mock paths and digests in `plan.json`, with everything c06's `prepare` stored.
   - **Fits** (`fit --run 20261101-02 --index <i>`), per scenario:
     - **Main fits:** R0, R1 and R2 for the three seeds, on fold-0 rows as in c06. R1 and R2 get `som=runtime_som(som, group=group)` and both mocks of the scenario's depth, Diffsky first. Each mock dict holds `name`, `depth`, `sha256` (by `runtime.mock_digest`) and its `catalog` read with `runtime.read_catalog`.
     - **Cross-mock fits,** for seed index 0 and for each of R1 and R2 with eligible mass above 0 in the full fold-0 labelled set of that scenario: the recipe trained with Diffsky only (`X_D`) and with CosmoDC2 only (`X_C`).
     - **Saved:** each fit's estimates on the validation inputs as in c06, with the file names `<recipe>_s<k>.hdf5`. R0's names are therefore c06's (`R0_s<k>.hdf5`), so that `compare-r0` can read them. Each model's `augment` diagnostics go into the scenario's summary.
   - **Cross-mock evaluation sets.** These are built in the fit task of their scenario, so that the models need not be saved. X's cross fit and R0 at seed index 0 estimate them there, and the estimates go under `fits/<key>/cross_mock/`; the verdict job scores them. Per scenario, recipe X and direction:
     - X_D is scored on CosmoDC2 objects, and X_C on Diffsky objects;
     - **objects:** the evaluation mock's kept rows (`0 < redshift <= zmax`) that lie in the groups eligible for X in the full fold-0 labelled set;
     - **draw:** `n_objects` rows by systematic sampling, with replacement, with probability `q_g / (that mock's rows in g)` per row, with seed `derive_seed("cross-mock", key, X, direction)`;
     - **scoring:** the four primary metrics, unweighted;
     - **uncertainty:** paired bootstrap over the objects (`cross_mock.n_bootstrap` resamples, seed derived like the main bootstrap), delta = X − R0;
     - **not applicable:** a scenario whose eligible mass for X is 0 is marked `"not applicable"` for X.
   - **Verdict** per task set and recipe X in (R1, R2):
     - **validation part:** c06's weighted analysis of X against R0 (deltas, intervals, `improve`, `worsen` per metric), and `no_harm` = no primary metric worsens;
     - **cross-mock part:** per direction, the mean over the task set's applicable scenarios of the deltas and of their bootstrap replicates; per metric `improve` and `worsen` as for the validation; `cross_mock_gain` = in both directions at least two primary metrics improve and none worsens;
     - **promotion:** `promote = no_harm and cross_mock_gain`. A task set with no applicable scenario for X gets `promote = false` and the note `"no eligible groups"`;
     - **also reported:** per task set and X, the means of `eligible_mass`, `unfilled_mass` and `n_mock_rows` from the fit summaries, the per-scenario `coverage` as in c06, and the unweighted validation analysis (not used for promotion).
   - **Checks.** `check --run 20261101-02` checks everything c06's check checked (commits, seeds, counts, gates, files, 1,000 replicates, the record), plus:
     - three main recipes and the expected cross-mock fits per scenario;
     - `model["augment"]` present for R1 and R2, with `units == "groups"`, `n_units == 1000` and `scheme == "group fill v1"`;
     - the mock digests equal to the plan's;
     - task sets 1–4 in `verdict.json`, each with both recipes, both parts and `promote` consistent with the flags.
   - **`compare-r0 --run 20261101-02 --reference-run 20261031-02`** must print `R0 cross-check: 48/48 within atol 1e-6, ...`.
   - **Tests** in `tests/test_evaluation_compare.py`:
     - the rule's literal;
     - the point and delta shapes for three recipes;
     - the promotion truth table, including `"no eligible groups"`;
     - the cross-mock draw (group distribution follows q, deterministic);
     - a synthetic end-to-end run under `20261101-02` with tiny mocks and `n_bootstrap=20`, whose `check_files` returns no failure.

   Run ruff and the full suite; commit.
5. **Launcher.** `scripts/comparison/fit.sh`: only `--time=01:30:00` becomes `--time=03:00:00` (up to 13 fits per task). Run `bash -n scripts/comparison/fit.sh`, ruff and the full suite, then commit.
6. **Run.**
   - **Wait for c07's mocks.** If `$PZDC_OUTPUT/records/mocks/20261101-01/record.json` does not exist yet, check again every 10 minutes for at most 3 hours, then stop and report.
   - **Prepare and fit:** `git status --short --ignored && "$PYTHON" -s -P -m pipeline.evaluation.compare prepare --run 20261101-02 --folds-run 20261031-01 --evaluation-run 20261031-01 --som-run 20261031-02 && sbatch scripts/comparison/fit.sh 20261101-02`.
   - **Follow the array** with `sacct -X --array -j <jobid> --format=JobID%24,State%24,ExitCode,Elapsed -n -P`. When all 16 tasks are `COMPLETED` with exit code 0: `sbatch scripts/comparison/verdict.sh 20261101-02`.
   - **When the verdict job completes:** `"$PYTHON" -s -P -m pipeline.evaluation.compare check --run 20261101-02`, then `"$PYTHON" -s -P -m pipeline.evaluation.compare compare-r0 --run 20261101-02 --reference-run 20261031-02`. Report its line; a failure is reported for review, not a stop.
   - Do not open `verdict.json` or `metrics.json` beyond what `check` does; Claude reads them.
7. **Report.** Fill in section 10 after every job has finished, run the acceptance commands once more, and commit.

## 6. Acceptance

Each line is a command and its expected result; each starts with `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c09_augment && . ./ENV.sh && `.

- `ruff check pipeline tests` reports no errors.
- `"$PYTHON" -s -P -m pytest` passes.
- `"$PYTHON" -s -P -m pytest tests/test_runtime_pins.py -k r0_unchanged` passes, with `R0_DIGEST` unchanged from the base commit's `tests/test_runtime_r1.py`.
- `git log --reverse --format=%s "$(git merge-base development HEAD)"..HEAD -- pipeline/submission/runtime.py | head -1` prints `Retire the R1 resampling recipe (archived at archive/r1-resampling)`.
- `git grep -n -E "r1_multiplicity|_r1_samples|cap_weights|R1_CAP|R1_MANYBAND|\bkish\b" -- pipeline tests` prints nothing.
- `git diff --stat "$(git merge-base development HEAD)"..HEAD` lists only files from section 4 and `documents/tasks/c09_augment.md`.
- `"$PYTHON" -s -P -m pipeline.selection.som check --run 20261031-02` prints `som check OK: 16 maps`.
- `"$PYTHON" -s -P -m pipeline.evaluation.compare check --run 20261101-02` prints `comparison check OK: 16 scenarios, <n> fits`, with n the 144 main fits plus the cross-mock fits of the applicable scenarios (report n).
- `"$PYTHON" -s -P -m pipeline.evaluation.compare compare-r0 --run 20261101-02 --reference-run 20261031-02` prints its cross-check line (expected: 48/48 within atol 1e-6).
- `git status --short --ignored` shows only `!!` lines for `.ruff_cache/` and `__pycache__/` folders, and nothing uncommitted.

## 7. Outputs and compute

- **Output run folder, with its exact id** (new; this card creates it): `$PZDC_OUTPUT/data/comparison/20261101-02/` (`plan.json`, `fits/<key>/` with `cross_mock/`, `weights/`, `bootstrap/`, `metrics.json`, `verdict.json`) with its record `$PZDC_OUTPUT/records/comparison/20261101-02/record.json`. `$PZDC_OUTPUT` is `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC/output`.
- **Scratch:** `/pscratch/sd/y/yhzhang/DESC-PZDC/work/c09_augment/progress.log`; Slurm logs in `$PZDC_LOGS`.
- **Compute:** Slurm, QOS `shared`, at most 6.1 node-hours in the worst case of the time limits, with no resubmission. The fit array is 16 × 3 h × 32/256 = 6.0 node-hours, and the verdict 3 h × 4/256 ≈ 0.05. Expect about 2–3. Before each sbatch, add the charged node-hours already used by this card's jobs (Elapsed × max(AllocCPUS/256, ReqMem/512G), from `sacct -X --array -j <job ids> --format=JobID%24,Elapsed,AllocCPUS,ReqMem -n -P`) to the new job's worst case. If the sum exceeds 6.1, do not submit: stop. Tests, `prepare`, `check` and `compare-r0` run on the login node.

## 8. Card-specific rules

AGENTS.md section 4 always applies. In addition:
- **Data.**
  - Train only on fold-0 rows; judge on c01's validation files (fold 1; spectroscopic labels for task sets 3–4) and on the cross-mock sets. The public test files are used only for their photometry (q_g, duplicate exclusion inside `train`).
  - The mocks are used only as training rows and as cross-mock evaluation objects. Their labels are their own `redshift`. Never match them to test, training or validation objects.
- **Fixed choices.** The rule `RULES["20261101-02"]`, the eligibility definitions, the target formula, the draw scheme, the seeds, the SOM run, the mock run and the cross-mock sizes are fixed. Never change them after any result exists, and never rerun a fit with other settings. Every fit is reported.
- **Earlier runs are read-only:** the archived runs (SOM `20261031-01`, comparisons `20261031-01` and `20261031-02`), c06's SOM run `20261031-02`, c07's mock runs and c01's folds; never write into them. Never create, move or delete a git tag; `archive/r1-resampling` keeps the old R1's code.
- **Task set 4:** its test objects are blended and the mocks are not. This is accepted for this comparison and stated in the report.
- **Values.** No metric value, interval, verdict, eligible or unfilled mass, or count of mock rows in the repository, a commit message or the report; they stay on CFS.
- **Clean runs.** Every real run (`prepare`, `fit`, `verdict`) starts from a clean, committed tree. A rerun needs a new run id, which needs the user's approval.
- **Shipping is a later card.** Putting the mocks into an entry (the tarball and the harness's subtask 3) belongs to a later build card, not to this one.

## 9. Stop conditions

Stop, commit what you have, fill in the report and hand back when:
- `ENV.sh` prints a message, or a package is missing;
- an acceptance check fails and the fix is outside this card's files;
- a step needs a path that sections 3, 4 or 7 do not list, or anything on the denylist;
- the node-hour budget would be exceeded;
- SSH to Perlmutter is refused, or the certificate has less than 3 hours left before a long step (only when running from the Mac: `ssh-keygen -L -f ~/.ssh/nersc-cert.pub | grep Valid`);
- anything would be pushed, posted, uploaded, sent or deleted;
- a step-1 check fails, or the run folder already exists;
- `test_r0_unchanged` fails after a change, or `R0_DIGEST` would have to change;
- `som check --run 20261031-02` fails after a change;
- c07's mock record is still missing after the 3-hour wait of step 6, or a noisy file's sha256 differs from its record;
- a fit, gate or count check fails, or any Slurm task fails: never write again into an existing run folder;
- a fix would change R0's output, the rule or a fixed choice.

## 10. Report (filled in by the worker)

- **Status:** done / partial / blocked.
- **Base commit and commits:**
- **What changed:**
- **Commands run** (exact, in order):
- **Results:** the record paths, and pass or fail for each acceptance check. No metric values or figures: they stay in the records on CFS.
- **Deviations from the card, and why:**
- **Open questions for review:**
