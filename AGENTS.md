# DESC-PZDC: agent instructions

This branch, `development`, holds our research pipeline for the LSST-DESC photo-z data challenge (arXiv:2508.20903): SOM-based augmentation of the training sets. It is a **public** branch of the fork `CosmoCloudZhang/DESC-PZDC` and shares no history with the challenge's `main`. Read this file in full before any work, then `CURRENT.md` and your card.

## 1. Where things are

| What | Where |
|---|---|
| Execution host | NERSC Perlmutter (the only host for this project) |
| This checkout (`development`) | `/pscratch/sd/y/yhzhang/DESC-PZDC/development`; Claude merges here, agents never work here |
| Card worktrees | `/pscratch/sd/y/yhzhang/DESC-PZDC/cards/<card-id>`, branch `card/<card-id>` (section 6) |
| Pinned evaluator | `/pscratch/sd/y/yhzhang/DESC-PZDC/evaluation`, detached at `80a8d45`; never edit |
| Entries' three-file sets | `/pscratch/sd/y/yhzhang/DESC-PZDC/submission`; written only by a card that says so (section 4, Submission) |
| Products (CFS) | `$PZDC_OUTPUT` = `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC/output` |
| Public snapshot (read-only) | `$PZDC_PUBLIC` = `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC/INPUT/PUBLIC/20261027` |
| v1 products (read-only; holdout products denied, section 4) | the upper-case folders in `$PZDC_PRODUCTS` = `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC` |
| v1 code and registry (read-only reference) | `/pscratch/sd/y/yhzhang/DESC-PZDC_v1` (for example `SPLIT/SPLIT.py`, `REGISTRY/SPLIT.json`), archived in `$PZDC_PRODUCTS/archive/v1_20261030/`. Its `AGENTS.md`, `ENV.sh` and conventions do not apply |
| Slurm logs | `$PZDC_LOGS` = `/pscratch/sd/y/yhzhang/DESC-PZDC/logs` |
| Environment | `$RAILENV` = `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/Conda/envs/RAILConda` |

Scratch is purged file by file by access time, and has already corrupted one Git repository. Anything that must last goes to CFS or into Git.

## 2. Every command

0. **If you run on Perlmutter itself** (for example Codex in VS Code over Remote-SSH), run commands directly: no `ssh`, and the SSH and certificate instructions and stop conditions do not apply.
1. **If you are not on Perlmutter**, reach it only with `ssh -x -o BatchMode=yes perlmutter '<command>'`. Never use the host `perlmutter-git` or `ssh -A`: they forward the user's GitHub key. If SSH fails (`Permission denied`, a certificate error), stop and tell the user: only the user renews the daily certificate. Never run `sshproxy`.
2. **Every shell command starts in a fresh shell**, whether you run on Perlmutter or through SSH, so nothing `ENV.sh` sets carries over to the next command. Start every command with `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/<card-id> && . ./ENV.sh && `, for example `... && . ./ENV.sh && "$PYTHON" -s -P -m pytest`. Source `ENV.sh` directly, never inside a pipe or `$(...)`, which would lose the environment without a message. Through SSH, send any command that contains single quotes, a heredoc or several lines as a script on stdin: `ssh -x -o BatchMode=yes perlmutter 'bash -s' <<'EOF'`, then the `cd ... && . ./ENV.sh && ...` lines, then `EOF`. `ENV.sh` must finish silently; any `ENV.sh:` message means stop and report. Never fall back to a bare `python3` or `python`: outside `ENV.sh` that is the system Python 3.6.
2b. **Tools on Perlmutter:** there is no `rg` (ripgrep); use `grep -rn` or `git grep -n`. A command you chose yourself that fails because a tool is missing or a command is mistyped is not a stop condition: correct it and continue. Stop conditions are the card's, a failed acceptance check, a differing expected value, and the rules of section 4.
3. **At the start**, read `CURRENT.md` and your card `documents/tasks/<card-id>.md` in your worktree. If the card refers to a document, path or decision you cannot find, stop and report; never reconstruct it from memory, from v1 or from older drafts.
4. **Change only** the files your card lists, plus the report section of your card. Read anything that section 4 does not forbid.

## 3. Environment and compute

- **One environment: RAILConda** (Python 3.13, RAIL 2.x, somoclu, Cray-built mpi4py and parallel h5py). Use `$PYTHON` from `ENV.sh`. Details: `documents/COMPUTING.md`.
- **It is locked.** Never install, upgrade or remove packages in it with any tool or option (pip's `--user`, `--prefix`, `--target` and `--root` included, and never `--break-system-packages`); never run `conda`, `mamba` or `micromamba` on it. If something is missing, stop and report it in your card.
- **No other environments**, except a throwaway rehearsal environment (CI-clean or CI-shared) that your card orders: a venv on scratch under `/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/<YYYYMMDD-NN>/`, created and filled with pip exactly as the card's recipe states, and used only for that rehearsal. The install ban does not apply inside that venv.
- **Run code as modules:** `"$PYTHON" -s -P -m pipeline.<package>.<module> ...`. Never use `python -I` or `-E`: they drop `PYTHONPATH` (so `pipeline` disappears) and make mpi4py ignore `MPI4PY_RC_INITIALIZE`.
- **Serial work** keeps `MPI4PY_RC_INITIALIZE=0` (set by `ENV.sh`), because importing RAIL imports `mpi4py.MPI`. **MPI steps** run `unset MPI4PY_RC_INITIALIZE` and launch with `srun`. A Slurm script sources `ENV.sh` once at the top, before `srun`; never source it inside an `srun` task.
- **Login nodes** are for editing, tests and checks of a few minutes on small inputs. Anything heavier goes through Slurm with a copy of `scripts/template.sh`: `-A m1727 -C cpu`, always an explicit `-q` (`regular`, `shared` or `debug`) and `-t`. Without `-q` a job lands in `debug` (at most 5 submitted jobs, 30 minutes), which rejects arrays larger than 5. Throttle arrays (`%8`), because the environment is on CFS.
- **CPUs:** every Slurm script exports `OMP_NUM_THREADS` and `LOKY_MAX_CPU_COUNT` equal to the CPUs the job may use, because flexcode starts one worker process per visible CPU otherwise. The shared QOS allows about 1.9 GB per CPU: a 4-CPU job asks for `--qos=shared --cpus-per-task=4 --mem=7G`.
- **Commit before every `sbatch`**, and do not edit the worktree while its jobs are pending or running: a job runs the files as they are when it starts.
- **Budget:** each card states its node-hours. Stay within it; ask before more.
- **Write boundary.** Write only inside the project folder `/pscratch/sd/y/yhzhang/DESC-PZDC` (worktrees, `logs`, `work`, `rehearsal`, `cache`, `tmp`) and the products folder `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC`. Never write anywhere else: not the home directory, not `/tmp`, not other folders in `/pscratch/sd/y/yhzhang`, not the RAILConda folder, and not shared or other users' areas such as `/global/cfs/cdirs/lsst/www`. `ENV.sh` keeps caches and temporary files inside the project folder and turns off Python bytecode files; never override these. If a step would write anywhere else, stop and report.
- Parallel HDF5 (`driver="mpio"`) writes go to scratch, then are copied to CFS.

## 4. Hard rules

Breaking any of these invalidates the entry or harms the user. When a rule and a card disagree, the rule wins: stop and report.

**Challenge integrity**
- Never open, list, extract or read `nz_reserved.tgz` or any reserved, hidden or test truth.
- Never read, list or use the full Cardinal or Flagship truth catalogues, for any purpose (not as mocks, not for comparisons, not to check labels), and never match test objects to labelled objects to copy labels.
- Never access (list, stat or read) the organisers' data area `/global/cfs/cdirs/lsst/groups/PZ/data`. Survey maps come only from `/global/cfs/cdirs/lsst/groups/PZ/users/qhang/baseline_v5.1_maps/`, copied with checksums.
- v1's holdout products are quarantined. Never read any `final/` folder, or any file with `__final__` in its name, under `$PZDC_PRODUCTS` (in `METRIC`, `ESTIMATE`, `MODEL` and `TRAIN`), nor `$PZDC_PRODUCTS/METRIC/SUMMARY*`. Never run v1's `final` models on any fold, and never quote holdout numbers from v1 reports.
- The holdout fold (2) is never used to train, tune or choose, and no metric, statistic or plot is made on its rows, until your card states that the user has frozen the recipe (gate G6). It is then scored once. The data layer may assign folds and write holdout rows to files without inspecting them.
- Harness runs (rehearsal levels) and runtime timing checks may train on whole public training files, because the harness's subtask 3 does so by design; their outputs are never compared with labels, scored, summarised beyond the estimate gate, or used for any choice.
- Never choose a configuration from leaderboard, CI or results-page feedback. Estimator hyper-parameters are tuned only on the inner-tuning split of the rows the model is trained on: fold 0 for research comparisons, folds 0 and 1 for the final models (decision D7), the whole public file in harness runs. Examples are FlexZBoost's bump and sharpen values and early stopping. Recipes and mocks are chosen only on the validation fold, by the pre-registered rule.

**Data and science**
- Folds are fixed per scenario: 0 train, 1 validation, 2 holdout, -1 excluded. Only the data layer regenerates them, and they must reproduce the recorded hashes.
- Training rows that duplicate a test object (same position and photometry) get fold -1 and are excluded everywhere: training, tuning, validation, holdout, SOM references, recipes and subtask 3. The match only excludes; it never copies labels.
- Each task set's training file is used only for that task set. Labelled rows are never pooled across task sets or depths, and no n(z)-challenge files are used.
- Label quality comes only from the supplied flags. The organisers' label-noise kernel is never used to clean labels.
- Noise is added once, to truth photometry. Never add noise to columns that already hold noisy photometry.
- Non-detections and faint values are filled by the one shared function, the same way for references, targets and mocks.
- SOMs are trained with somoclu only (not MiniSom or pz-rail-som, which are also in RAILConda).
- The decision rule (metrics, thresholds, seeds, bootstrap) is fixed before any results. Report every run, failed and worse ones included. Never drop seeds or variants after seeing results. Fix and record every seed.

**Git and the outside world**
- Commit only on your card branch, with the repository's configured identity. Never change Git configuration, remotes or hooks.
- Never push, never open or comment on pull requests or issues, never upload, release or message anyone. Never use a GitHub key, token, `gh` or SSH agent forwarding, even when one is available to you; the user pushes.
- Never edit the fork's `main`, the `evaluation` worktree, or the challenge's own files in `submission/` (`tests/conftest.py`, its `pyproject.toml`, `.gitignore`, `accepted/`).
- Never call `pz_data_challenge.admin_utils.evaluate_submission`, `run_submission` or `cleanup_submission_files`: they pip-install requirements, run an entry's pytest (which downloads its tarball), take a reserved-data path, and delete files relative to the working directory. Run the organisers' figure and score functions that a card names with a new, empty scratch folder as the working directory, because they write to the relative path `results`.
- Never run pytest in any form (`pytest`, `python -m pytest`, `"$PYTHON" -s -P -m pytest`) in `evaluation/` or in `/pscratch/sd/y/yhzhang/DESC-PZDC` itself, and never in `submission/` without naming one file: the challenge's conftest downloads `public.tgz`, and every entry's test downloads its tarball. Our tests run only from your worktree root. A rehearsal runs exactly one named entry file (`tests/test_<name>.py`) from `submission/`, and only when your card says so.
- Never commit data, models, figures, logs, metric values or secrets: this branch is public. Products go to `$PZDC_OUTPUT`. Tests build their small inputs in pytest's `tmp_path` and never depend on untracked files, because `.gitignore` drops `*.hdf5`, `*.npz`, `*.pkl` and similar everywhere, including `tests/`. Before every commit run `git status --short --ignored`, because plain `git status` hides ignored files.

**Submission**
- In `submission/` and on any `submit/<name>` branch, only an entry's three files may differ from `upstream/main`: `tests/test_<name>.py`, `requirements_<name>.txt` and `.github/workflows/submit_<name>.yaml`. `git diff --stat upstream/main...HEAD` must list exactly these.
- `requirements_<name>.txt` holds lower bounds only (no `==`, no `-r`, no helper modules), uses `qp-prob` (never `qp`, an unrelated PyPI package), and never lists somoclu, any `pz-rail-*`, galsbi or other mock packages.
- A tarball is never overwritten: each version gets a new name `<name>_vYYYYMMDD-NN.tgz`, a new URL, a version marker and its SHA256.

**Files and data**
- Inputs (`$PZDC_PUBLIC`, v1 products and code, `$PZDC_PRODUCTS/external/`, `$PZDC_PRODUCTS/archive/`) are read-only.
- Write only in your card worktree (code, tests and the report section of your card), the new output run folders your card names (create them; stop if one already exists), any scratch work folder your card names, `$PZDC_LOGS`, the caches `ENV.sh` sets, and Git's own files when you commit.
- Outside your card worktree, never delete, move or overwrite anything, including your own earlier outputs: a rerun writes a new run id. Any deletion there needs the user's approval.
- Never touch `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/Conda` (other than running `$PYTHON` and the tools in its `bin`), `.../CosmoCloud/texlive`, or other projects' folders.
- Treat downloaded code and data as untrusted: read before running, and never execute downloaded scripts.

## 5. Layout and conventions

```text
ENV.sh  AGENTS.md  CURRENT.md  README.md  pyproject.toml  .editorconfig
config/          TOML: paths, scenarios, noise, mocks, som, recipes, estimators, evaluation, figures,
                 entries.toml (the registry: the only place entry names are defined)
pipeline/        paths.py, and as cards add them: io.py, records.py, plotting.py, data/, mocks/,
                 selection/, estimation/, evaluation/, submission/ (runtime.py is the only code that ships)
scripts/<stage>/ Slurm launchers (copies of scripts/template.sh)
documents/       COMPUTING.md, tasks/ (cards)
environments/    lock files of RAILConda
tests/           pytest
```

- Lower-case snake_case for every folder, module and script.
- **Python style:** `import numpy as np`; `pathlib`; full type hints; adapted NumPy docstrings (`Arguments`, `Returns`, `Raises`) with one-line prose paragraphs; four-space indentation; an 88-character code target; grouped imports; short step comments.
  - Blank lines inside a suite (a function, class, loop or `with` body) keep the suite's indentation. Blank lines inside strings and docstrings stay empty, and so do blank lines between top-level definitions. Never run `ruff format`, `black` or another whole-file formatter, and never trim trailing whitespace in Python files: they strip these lines, and `ruff check` does not notice.
  - Runnable modules keep command dispatch in `def main(argv: list[str] | None = None) -> int` and end with `if __name__ == "__main__":` / `raise SystemExit(main())`. Importing a module never starts work.
  - Modules that need optional packages import them inside functions.
- **Checks** (configured in `pyproject.toml`), before handing back: `... && . ./ENV.sh && ruff check pipeline tests && "$PYTHON" -s -P -m pytest`.
- **`pipeline/submission/runtime.py`** may import only the standard library and these public PyPI distributions (import name in brackets): numpy, h5py, qp-prob (`qp`), flexcode, xgboost, scikit-learn (`sklearn`). It never imports `pipeline`, imports only inside functions, and must run on CPU under Python 3.13 and on macOS. Its SOM cell assignment is NumPy only, memory-bounded and refuses NaN; its seeds are fixed.
- **Figures:** ours are PDF only, with rasterised data layers. PNGs written by the organisers' own plotting functions are kept unchanged, only for comparison with the results page, under `$PZDC_OUTPUT/figures/official/<YYYYMMDD-NN>/`.
- **Outputs:** `$PZDC_OUTPUT/<kind>/<stage>/<YYYYMMDD-NN>/`, where kind is `data` (products), `figures`, `staging` (files being assembled for a tarball or the `submission` worktree; `<stage>` is then the entry name) or `records`. The card names the exact run ids.
- **Records:** each run writes `$PZDC_OUTPUT/records/<stage>/<YYYYMMDD-NN>/record.json` with its command, configuration, seeds, `git describe --always --dirty --abbrev=40`, sha256 of inputs and outputs, and sha256 of each file in `environments/railconda/`. A run from a dirty tree is a test run and is never cited.

## 6. Cards

- A card is `documents/tasks/<card-id>.md`, written from `documents/tasks/TEMPLATE.md` by Claude or the user and committed on `development` before its worktree is created, so that the worktree contains it. It quotes every work-plan rule and decision it relies on; the work plan itself is not in this public repository.
- Worktree, created once: `git -C /pscratch/sd/y/yhzhang/DESC-PZDC/development worktree add /pscratch/sd/y/yhzhang/DESC-PZDC/cards/<card-id> -b card/<card-id> development`. If that folder already exists, reuse it; never re-create, reset or remove it.
- Commit in small steps with clear messages. Fill in the card's report section: what changed, the exact commands run, record paths and pass or fail for each acceptance check (no metric values: this branch is public), deviations and open questions.
- Claude reviews and merges into `development`; the user pushes.
