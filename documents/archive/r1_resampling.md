# R1 SOM-occupancy resampling (retired)

The user retired this recipe on 1 November 2026, after reviewing the verdicts of cards c05 and c06. The names R1 and R2 now belong to the augmentation recipes of card c09 (see "Names in records" below).

## What it was

R1 resampled the labelled training rows so that their occupancy of a SOM, trained on the unlabelled test photometry, followed the test occupancy:
- **Target share:** each SOM unit (a cell, or a group of cells) got its target share `q_u` from the test photometry.
- **Quality weights:** within a unit, rows were weighted by label quality, 1 for spectroscopic labels and 0.5 for many-band labels.
- **Resampling:** systematic resampling to the part's size, with each row's multiplicity capped at 5. Target mass in units without training rows was dropped and reported.

It was built separately in the fit and tuning parts of the inner 75/25 split, and FlexZBoost (D5) was trained on the result. R0's code path was pinned and never changed.

## Where it was run

| Card | SOM | Comparison | Rule |
| --- | --- | --- | --- |
| `c05_r1_track` | 32 × 32 cells, run `20261031-01` | run `20261031-01` | `RULES["20261031-01"]` |
| `c06_som100` | 100 × 100, 1,000 contiguous groups, run `20261031-02` | run `20261031-02` | `RULES["20261031-02"]`, the organisers' point metrics |

The records are at `$PZDC_OUTPUT/records/{som,comparison}/<run>/record.json`. The verdicts are only in those records on CFS. `$PZDC_OUTPUT/archive/r1_resampling/INDEX.json` lists the archived runs with the sha256 of each record. Nothing was moved or deleted.

## Code

All of R1's code is kept at the annotated tag `archive/r1-resampling` (commit `9bded2d`):
- `pipeline/submission/runtime.py`: `R1_CAP`, `R1_MANYBAND_WEIGHT`, `cap_weights`, `kish`, `r1_multiplicity`, `_r1_samples` and the R1 branch of `train`;
- `pipeline/evaluation/compare.py`: `RULES["20261031-01"]` and `RULES["20261031-02"]`, the version-1 `metric_values` and the R1 fit and check code (`EXPECTED` and `_seed_table` stay, because every comparison derives its seeds from them);
- the tests in `tests/test_runtime_r1.py`, `tests/test_evaluation_compare.py` and `tests/test_selection_som.py`;
- the cards `documents/tasks/c05_r1_track.md` and `documents/tasks/c06_som100.md`.

Card c09 removes this code from the main line. To re-check an archived run, ask the user first. Then create a scratch worktree at the tag (`git worktree add <scratch folder> archive/r1-resampling`), source its `ENV.sh`, and run `"$PYTHON" -s -P -m pipeline.evaluation.compare check --run 20261031-01` or `--run 20261031-02`.

## Names in records

- **Up to run `20261031-02`:** records and products use "R1" for this retired resampling recipe.
- **From run `20261101-02` on:** R1 and R2 are the augmentation recipes. R1 adds noisy mock galaxies to the SOM groups without a training object; R2 adds them to the groups without a spectroscopic label. Neither resamples the training rows.

## What stays active

- **SOM run `20261031-02`:** its 1,000 groups are the units of the new R1 and R2.
- **The R0 fits of comparison run `20261031-02`:** the R0 reference for `compare-r0`.
- **Unchanged code:** `pipeline/selection/som.py` and `pipeline/selection/reweight.py`, and in `compare.py` the version-2 metrics, the weights, the bootstrap and the verdict machinery.
