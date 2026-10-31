# c04_rehearsal: rehearse the som_augmentation entry (levels 1 and 2)

## 1. Branch and worktree

- Branch `card/c04_rehearsal`, from the `development` commit that adds this card. The card was written against `development` at `bcbf8ba`; if `development` has moved since, read `git log bcbf8ba..development` before starting. Record the actual base commit in the report. The base must contain the merged cards c01 and c02 (`git log --oneline development` shows both merges). c03 is not merged and need not be: this card uses only c01's and c02's code, and reads c03's report from branch `card/c03_r0_build` and c03's products from CFS and `submission/`.
- **Start condition.** This card may start in the same session directly after c03, without waiting for c03's review or merge, once step 1 has shown, read-only, that:
  - branch `card/c03_r0_build` exists, and its card, read on that branch with `git show card/c03_r0_build:documents/tasks/c03_r0_build.md`, has the section 10 status line `- **Status:** done.`;
  - c03's outputs exist and verify: the staging folder `$PZDC_OUTPUT/staging/som_augmentation/20261031-01/` with its 33 files; the tarball, whose sha256 equals its `.sha256` file and which `packaging.verify` accepts against that staging folder; c03's build and tarball records, neither from a `-dirty` tree; and the three entry files in `/pscratch/sd/y/yhzhang/DESC-PZDC/submission`, uncommitted, or committed by Claude on branch `submission` (the git state of section 9).

  Otherwise stop (section 9). Record `git rev-parse card/c03_r0_build` in the report.
- Worktree, created once (reuse it if it exists; never re-create, reset or remove it):

  ```bash
  git -C /pscratch/sd/y/yhzhang/DESC-PZDC/development worktree add /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal -b card/c04_rehearsal development
  # every later command: cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && <command>
  ```

- The card has **two phases**. Phase 1 (L1a, L1b, L2a) ends with a stop and a hand-back. Phase 2 (L2b, L2c, optional L2d, the record) starts only when section 8 says that gate G4 is done.

## 2. Goal

The R0 tarball `som_augmentation_v20261031-01.tgz` and the three entry files in `submission/` (uncommitted, or committed by Claude on branch `submission`) pass the challenge harness, run as CI and the organisers run it, at every level: RAILConda (L1a, L1b), a clean virtual environment with a `file://` URL (L2a), the real portal URL (L2b), a 4-core timing run (L2c) and optionally the organisers' shared pins (L2d). These runs are the evidence reported in the pull request.

## 3. Context

- **Work plan:** the rules and design choices this card relies on, quoted here in full. The work plan is not in this repository; do not look for it elsewhere.
  - Entry `som_augmentation`, version `20261031-01` (never reused). The test file holds `SUBMISSION_NAME: str = "som_augmentation"`, `SUBMISSION_VERSION: str = "20261031-01"` and `SUBMISSION_URL: str = os.environ.get("SOM_AUGMENTATION_SUBMISSION_URL", "https://portal.nersc.gov/cfs/lsst/yhzhang/DESC-PZDC/som_augmentation_v20261031-01.tgz")` (c02 writes this call over four lines), with the template's `SUBMIT_DIR: str = f"submissions/{SUBMISSION_NAME}"` and `PUBLIC_AREA: str = "tests/public"`. Its fixture downloads only when `submissions/som_augmentation/VERSION`, stripped, differs from `SUBMISSION_VERSION`.
  - The tarball is flat: 33 regular files, namely 16 `pz_challenge_taskset_{t}_{sim}_pz_estimate_{scenario}.hdf5`, 16 `pz_challenge_taskset_{t}_{sim}_pz_model_{scenario}.pkl` and `VERSION` holding `20261031-01` plus a newline (t in 1–4, sim in cardinal and flagship, scenario in 1yr and 10yr). No `LICENSE` or `ATTRIBUTION`.
  - `requirements_som_augmentation.txt` is exactly six lines: `numpy>=2.0`, `h5py>=3.8`, `qp-prob>=1.0.0`, `flexcode>=0.2.3`, `xgboost>=3.3.0`, `scikit-learn>=1.3`. The workflow file is `$PZDC_EVALUATION/templates/submit_template.yaml` with `__SUBMISSION_NAME__` replaced by `som_augmentation`, nothing else. CI runs Python 3.13, `pip install --upgrade pip`, `pip install wheel`, `pip install .`, `pip install .[dev]`, `pip install -r requirements_som_augmentation.txt`, then `python -m pytest tests/test_som_augmentation.py`, with a 6 h job cap on 4 vCPU and 16 GB.
  - **Estimate gate** (one malformed premade file can zero the whole entry): validator flags 1–7; 20,000 rows; `object_id` int64 and equal, element by element, to the test file's; `zmode` of shape (20000,), finite and on the grid (z 0–3, 301 points); PDFs finite, non-negative and positive in every row; a finite CDF at `zmode`; each `outputs_2` file equal to its premade file (`object_id` exactly; PDFs and `zmode` within atol 1e-6, rtol 0).
  - Gates G3, G4 and G5 are the user's. In G4 the user creates `/global/cfs/cdirs/lsst/www/yhzhang/DESC-PZDC`, installs the tarball there and checks its sha256 from outside NERSC. A CI switch is considered only if L2c takes more than 4.5 h; that decision is not this card's.
- **The harness** (evaluator `80a8d4506e16fc96a66cad90bad49d578d39ec4a`, read-only at `$PZDC_EVALUATION`):
  - It runs from the repository root with relative paths. The challenge conftest downloads `public.tgz` only if `tests/public` is missing.
  - `submit_utils.download_and_extract_tar(url, SUBMIT_DIR)` makes one attempt with a 30 s socket timeout, writes a temporary file in `$RUNNER_TEMP` (else the system temp folder) and deletes it after extraction, and extracts with `tarfile.open(..., "r:*")` and `extractall(filter="data")`. `file://` URLs work. It verifies nothing.
  - For each task set t and key `{sim}_{scenario}`: `_1` checks the premade file; `_time_2` and `_2` run estimation-only into `outputs_2/`; `_time_3` and `_3` run training-and-estimation into `outputs_3/`. Each check value is the list of passed flags, `[1, 2, 3, 4, 5, 6, 7]` when all pass. `stats_taskset{t}.yaml` is written after the loop. `check_manifest_dict` only demands flag 7, and task sets 1–2 swallow subtask-2 exceptions (the key is then silently missing), so the stats files are the real test.
  - `SKIP_TASKS_23=1`: only `_1` keys. `SHORT_TASKS_23=1`: task sets 1–3 run subtasks 2–3 for `cardinal_10yr` only; task set 4 ignores it and runs all four.
  - Only the premade files are scored. Never set `ALLOW_DOWNLOAD_FAIL`, `SKIP_TASKSETS_34`, `PZDC_PUBLIC_URL` or `DESCPZDC_CI_MAX_TRAIN`.
- **Earlier cards and their outputs** (record paths):
  - c01: `pipeline/records.py`: `write_record(stage, run, *, command, config, seeds, inputs, outputs, extra=None) -> Path` writes `$PZDC_OUTPUT/records/<stage>/<run>/record.json` with exactly the keys `stage`, `run`, `command`, `config`, `seeds`, `git` (`git describe --always --dirty --abbrev=40` of `$PZDC_CODE`), `started`, `finished` (UTC ISO 8601), `host`, `python`, `inputs` and `outputs` (path to sha256), `environment` (sha256 of each of the 5 files in `environments/railconda/`) and `extra`, refuses to overwrite (mode `"x"`) and raises `FileNotFoundError` before writing if an input or output is missing; `git_describe(code) -> str`; `sha256_file(path) -> str`. Every CLI that writes a real run refuses to start when `git describe` ends in `-dirty`.
  - c02 (merged): `pipeline/submission/checks.py` (constants `TASKSETS`, `SIMULATIONS`, `DEPTHS` and `FLAGS = [1, 2, 3, 4, 5, 6, 7]`; no function raises on a bad or missing file, each reports it in `problems`):
    - `check_estimate(estimate_file, test_file, *, expected_rows=20000) -> dict` gives `{"flags", "problems", "ok"}` for the estimate gate other than the `outputs_2` equality; `flags` is the organisers' validator result (`[]` if it raised);
    - `check_pair(premade_file, output_file, *, atol=1e-6) -> dict` gives `{"ok", "bitwise", "problems"}`: `object_id` exact and PDFs and `zmode` within atol with rtol 0, both files read back with `qp.read` (qp renormalises interp PDFs on write and on read); `bitwise` is the exact equality of the PDFs;
    - `check_stats(submit_dir, *, skip_tasks_23=False) -> dict` gives `{"ok", "problems"}`: every `{sim}_{depth}_{1,2,3}` value (only `_1` with `skip_tasks_23=True`) must equal `FLAGS` and, in full mode, every `{sim}_{depth}_time_{2,3}` must be a finite real number ≥ 0. It ignores extra keys, accepts a time of 0 and has no SHORT mode, so `rehearsal.py` keeps its own exact-key and positive-time checks and checks l2d's stats itself;
    - `check_submission(submit_dir, public_dir, *, skip_tasks_23=False) -> dict` gives `{"ok", "problems", "checks"}`, with `checks` keyed by each premade estimate name, `outputs_2/<name>`, `outputs_3/<name>`, `pair/<name>` and `stats` (skip mode: the 16 premade names and `stats`). It has no SHORT mode, so `rehearsal.py` does not call it.
    `pipeline/submission/packaging.py`: `member_names() -> list[str]` (the 33 names, sorted), `tarball_name(name, version) -> str`, `portal_url(name, version) -> str`, `verify(tarball, staging) -> None` (raises `ValueError` if the members' names, order or sha256 differ from staging). `pipeline/submission/runtime.py` is inlined in the test file; `runtime.write_estimate(path, pdfs, object_id)` writes a qp interp file on the fixed grid, replacing an existing file. c02's record is `$PZDC_OUTPUT/records/runtime_check/20261031-01/record.json`.
  - c03 (on branch `card/c03_r0_build`, not merged; read its card there with `git show card/c03_r0_build:documents/tasks/c03_r0_build.md`, because the copy in this worktree's `documents/tasks/` has an empty section 10): staging `$PZDC_OUTPUT/staging/som_augmentation/20261031-01/` (the 33 files); tarball `$PZDC_OUTPUT/data/tarball/20261031-01/som_augmentation_v20261031-01.tgz` with `som_augmentation_v20261031-01.tgz.sha256` (`sha256sum` format); the three entry files, uncommitted (or committed by Claude on branch `submission`), in `/pscratch/sd/y/yhzhang/DESC-PZDC/submission`. Its records are `$PZDC_OUTPUT/records/build/20261031-01/record.json` (`outputs`: the 33 staging files) and `$PZDC_OUTPUT/records/tarball/20261031-01/record.json` (`outputs`: the tarball and its `.sha256`); `outputs` maps absolute paths to sha256. Its section 10 lists the `sha256sum` of the three entry files; `/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01/entry_files.sha256` (step 6) must equal those values, otherwise stop.
- **Inputs** (read-only): the public snapshot `$PZDC_PUBLIC/extracted/public/` (32 files), checksummed in `$PZDC_PUBLIC/PROVENANCE/SHA256_EXTRACTED.txt` (lines `<sha256>  public/<file>`; that file's own sha256 is `d94dac14344eeb46bc1bba777ee02363bd57b6130bc555d880264ba6b78617b4`); the staging folder, tarball, `.sha256` and c03's two records above; branch `card/c03_r0_build` (read only with `git log`, `git rev-parse` and `git show`); `$PZDC_EVALUATION/templates/`; the RAILConda interpreter `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/Conda/envs/RAILConda/bin/python` (Python 3.13.18, with `pz-data-challenge` 0.3.0 from `80a8d45` installed).
- **Denylist** (never list, read or use): the organisers' data area, `nz_reserved.tgz` and any reserved or hidden truth, the full Cardinal and Flagship truth catalogues, v1's quarantined holdout products, and `admin_utils.evaluate_submission`, `run_submission` and `cleanup_submission_files`. Never run `scripts/prepare_submission.py` (it downloads `public.tgz`).

## 4. Files

- **May create or change** (card worktree): `pipeline/submission/rehearsal.py`, `tests/test_rehearsal.py`, `scripts/rehearsal/run_level.sh`, `scripts/rehearsal/build_venv.sh`, and the Slurm launchers `scripts/rehearsal/l1b.sh`, `l2a.sh`, `l2b.sh`, `l2c.sh`, `l2d.sh`.
- **May create outside Git** (ignored by the challenge's `.gitignore`): `submission/tests/public/` (a real folder of 32 copied files); `submission/submissions/som_augmentation/` (staged or downloaded entry, harness outputs); the by-products of `pip install .` in `submission/` (`build/`, `src/*.egg-info/`, `src/pz_data_challenge/_version.py`); the folders of section 7.
- **Always allowed:** section 10 of this card.
- **Must not change:** everything else, and always `ENV.sh`, `AGENTS.md`, `pyproject.toml`, `config/entries.toml`, the other `pipeline/submission/*.py` modules, the three entry files and every tracked file in `submission/`, the staging folder and the tarball.

## 5. Steps

Below, `$R` is `/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01`. Through SSH, send any command with single quotes, a heredoc or several lines as a script on stdin (`ssh -x -o BatchMode=yes perlmutter 'bash -s' <<'EOF'`, AGENTS.md section 2).

**Phase 1**

1. Read `AGENTS.md`, `CURRENT.md`, this card and the section 10 report of c02 in `documents/tasks/` (it must say `done`), and c03's whole card on its branch: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && git log --oneline -5 card/c03_r0_build && git show card/c03_r0_build:documents/tasks/c03_r0_build.md`. Then check the start condition of section 1, read-only:

   ```bash
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && git rev-parse card/c03_r0_build && git show card/c03_r0_build:documents/tasks/c03_r0_build.md | grep -E -c "^- [*][*]Status:[*][*] done[.]?$"
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && S="$PZDC_OUTPUT/staging/som_augmentation/20261031-01" && T="$PZDC_OUTPUT/data/tarball/20261031-01" && ls "$S" | wc -l && (cd "$T" && sha256sum -c som_augmentation_v20261031-01.tgz.sha256) && "$PYTHON" -s -P -c "import sys; from pipeline.submission import packaging as p; p.verify(sys.argv[1], sys.argv[2]); print(\"packaging.verify: OK\")" "$T/som_augmentation_v20261031-01.tgz" "$S"
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -c "import json, sys; [print(r[\"stage\"], r[\"run\"], r[\"git\"].endswith(\"-dirty\")) for r in [json.load(open(f)) for f in sys.argv[1:]]]" "$PZDC_OUTPUT/records/build/20261031-01/record.json" "$PZDC_OUTPUT/records/tarball/20261031-01/record.json"
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && cd "$PZDC_SUBMISSION" && ls tests/test_som_augmentation.py requirements_som_augmentation.txt .github/workflows/submit_som_augmentation.yaml && git --no-optional-locks status --porcelain --untracked-files=all && git diff --name-only 80a8d4506e16fc96a66cad90bad49d578d39ec4a HEAD
   ```

   Expected, in order: c03's branch commit and `1`; `33`, `som_augmentation_v20261031-01.tgz: OK` and `packaging.verify: OK`; `build 20261031-01 False` and `tarball 20261031-01 False`; the three entry files, then either the three `?? ` lines and an empty diff (uncommitted) or no status line and exactly the three paths (committed by Claude). Anything else: stop. Then read `pipeline/records.py`, `pipeline/submission/checks.py` and `packaging.py`, and print the interfaces of section 3: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -c "import inspect; from pipeline import records as r; from pipeline.submission import checks as c, packaging as p; [print(f.__name__, inspect.signature(f)) for f in (r.write_record, r.git_describe, c.check_estimate, c.check_pair, c.check_stats, c.check_submission, p.member_names, p.tarball_name, p.portal_url, p.verify)]"`. If any is missing or differs from section 3, stop: the fix belongs to c01 or c02.
2. Write `pipeline/submission/rehearsal.py` in AGENTS.md section 5 style (adapted NumPy docstrings with `Arguments`, `Returns`, `Raises`; blank lines inside suites keep their indentation; no formatter; `def main(argv: list[str] | None = None) -> int` and the `__main__` guard; paths from `pipeline.paths`). Constants: those of sections 3 and 7, `LEVELS = {"l1a": "skip", "l1b": "full", "l2a": "full", "l2b": "full", "l2c": "full", "l2d": "short"}` (a level may carry one repeat suffix `-r2`), `FLAGS = [1, 2, 3, 4, 5, 6, 7]`, `ATOL = 1.0e-6`, `TIME_TARGET_SECONDS = 16200`, `TIME_CAP_SECONDS = 21600`, `SHARED_PINS = {"numpy": "2.4.4", "scikit-learn": "1.9.0", "h5py": "3.16.0", "qp-prob": "1.1.0", "tables-io": "1.1.0"}`. Use `checks.check_estimate`, `checks.check_pair` and `checks.check_stats` of section 3 for the gate, the premade comparison and the stats check; never copy, re-implement or edit them. Sub-commands:
   - `preflight` (read-only), exit 0 only if:
     - (a) the staging names equal `packaging.member_names()` and `VERSION` is `b"20261031-01\n"`;
     - (b) the tarball's sha256 equals its `.sha256` file and `packaging.verify(tarball, staging)` returns without raising; c03's two records exist with `stage` `build` and `tarball`, `run` `20261031-01` and a `git` value not ending in `-dirty`, and their `outputs` give the 33 staging files (build record) and the tarball and its `.sha256` (tarball record) their current sha256 (match the absolute-path keys by file name);
     - (c) parsed with `ast`, the test file imports at module level only `os`, `pathlib`, `pytest` and `pz_data_challenge…`, holds the constants of section 3 as module-level annotated assignments (`ast.AnnAssign`; strings compared with `ast.literal_eval`, the URL as the two string arguments of the `os.environ.get` call, and `SUBMIT_DIR`, an f-string that `ast.literal_eval` rejects, by its source text `f"submissions/{SUBMISSION_NAME}"` from `ast.get_source_segment`), and defines `run_taskset_{1..4}_estimation_only`, `run_taskset_{1..4}_training_and_estimation` and `test_example_taskset_{1..4}`; the requirements file is the six lines; the workflow file equals the substituted template byte for byte;
     - (d) `git -C "$PZDC_SUBMISSION" --no-optional-locks status --porcelain --untracked-files=all` shows only the three entry files as `?? ` lines (or nothing), and HEAD is `80a8d4506e16fc96a66cad90bad49d578d39ec4a` or a descendant whose diff from it is exactly these three paths;
     - (e) `$PZDC_OUTPUT/data/rehearsal/20261031-01`, `$PZDC_OUTPUT/records/rehearsal/20261031-01`, `$R`, `submission/tests/public` and `submission/submissions/som_augmentation` do not exist.
   - `public`: `submission/tests/public` is a folder, not a link, and holds exactly the 32 names, each with the sha256 listed in `SHA256_EXTRACTED.txt`, whose own sha256 is the one in section 3.
   - `check --level <level> [--recheck]` exits 1 without writing if `git status --porcelain` of the card worktree prints anything or `records.git_describe(paths.code())` ends in `-dirty`; it takes the mode from `LEVELS` and records each check as pass or fail with its reason:
     - `$R/<level>/exit_code` is 0; `environment.txt` as in section 6; `public` passes;
     - the entry files match `$R/entry_files.sha256` and the git state of (d);
     - `VERSION` holds `20261031-01`; the 32 premade and model files have the staging sha256; the entry folder holds only those 33 files, `outputs_2/`, `outputs_3/` and `stats_taskset{1..4}.yaml`; the output folders hold exactly the expected names (both empty in skip mode);
     - the stats keys are exactly those of the mode, every check value equals `FLAGS`, every `_time_` value is finite and positive. Check keys are `{sim}_{depth}_{1,2,3}`, time keys `{sim}_{depth}_time_{2,3}`: skip mode has only the 16 `_1` keys (4 per task set); full mode all 48 check keys (12 per task set) and 32 time keys; short mode has, in each of task sets 1–3, the four `_1` keys plus the `_2`, `_3`, `_time_2` and `_time_3` keys of `cardinal_10yr` only, and task set 4 as in full mode (30 check keys, 14 time keys). In full mode `checks.check_stats(submit_dir)` and in skip mode `checks.check_stats(submit_dir, skip_tasks_23=True)` also return `ok` true; `check_stats` has no short mode;
     - `checks.check_estimate(estimate_file, test_file)` is `ok` for every premade, `outputs_2` and `outputs_3` file (48 files in full mode, 16 in skip mode, 30 in short mode), with the test file from `submission/tests/public`, and `checks.check_pair(premade_file, output_file, atol=ATOL)` is `ok` for every `outputs_2` file (16, 0 and 7);
     - level 2: `pyvenv.cfg` has `include-system-site-packages = false`; the freeze lists `pz-data-challenge`, `numpy`, `h5py`, `qp-prob`, `flexcode`, `xgboost`, `scikit-learn` and `pytest` (L2d: the five `SHARED_PINS` exactly; names compared after PEP 503 normalisation). Freeze lines are either `name==version` or `name @ url`; the local install appears as `pz-data-challenge @ file:///pscratch/sd/y/yhzhang/DESC-PZDC/submission`. Parse both forms and compare names after PEP 503 normalisation (`tables_io` equals `tables-io`).

     It creates `$PZDC_OUTPUT/data/rehearsal/20261031-01/<level>/` (refusing an existing one; `--recheck` writes a new `recheck-<k>/` inside it) with `check.json` (the results, `git describe --always --dirty --abbrev=40` of the worktree, the submission HEAD, job id, exit code, wall seconds, `counts` (the numbers of `status`), each `check_estimate` and `check_pair` result as returned, `bitwise` included, and `slurm_log`), and copies of the stats files, `pytest.log`, `environment.txt`, the Slurm log `$PZDC_LOGS/pzdc_rehearsal_*_<job id>.out` (Slurm levels only: `l1a` runs on a login node with `job_id` `login`, has no Slurm log, records `"slurm_log": null` and does not fail for it) and, for level 2, the venv's freeze and `pip check` output. It exits 0 only if every check passes. `--recheck` is only for a defect in `rehearsal.py` itself, fixed in a commit and explained in the report.
   - `status`: one line per level folder found, in order (`l1a`, `l1b`, `l1b-r2`, `l2a`, ...), from its newest check: `<level> <pass|fail> exit=<code> wall=<seconds> passed=<n> keys=<n> times=<n> gated=<n> pairs=<n> staging=<n>/32 cpus=<n>`. The fields are: `passed` is the count in the final `<n> passed` summary of `pytest.log`; `keys` and `times` are the check keys and `_time_` keys over the four stats files; `gated` is the files that pass the gate; `pairs` is the `outputs_2` files equal to their premade files; `staging` is the premade and model files equal to staging; `cpus` is the `cpus=` line of `environment.txt`. `check.json` stores the same numbers under `counts`.
   - `record` exits 1 without writing if `records.git_describe(paths.code())` ends in `-dirty`; otherwise `records.write_record("rehearsal", "20261031-01", ...)` with `config` (`LEVELS`, `SHARED_PINS`, `ATOL`, the tarball name, the portal URL and the submission HEAD), `seeds={}` (the harness's seeds are fixed inside `runtime.py`), every level's newest verdict and `counts` in `extra` (failed ones included), the 39 inputs (the tarball, its `.sha256`, the 33 staging files, the 3 entry files and `SHA256_EXTRACTED.txt`), and every file under `$PZDC_OUTPUT/data/rehearsal/20261031-01/` as outputs. Run it only as the last step of the card.
3. Write `tests/test_rehearsal.py` (synthetic data in `tmp_path` only): level parsing (`l1b-r2` is full; `l3`, `l1b-r3` and `L1A` raise); the key counts of step 2 per mode; a stats file with a missing key, an extra key, a value `[1, 2, 3, 4, 5, 6]` or a non-numeric time fails; two small qp interp files, both written with `runtime.write_estimate`, equal within 5e-7 pass, at 2e-6 fail, and with two `object_id` values swapped fail; a minimal synthetic test file with the section 3 constants (`SUBMIT_DIR` as the f-string) and the twelve functions passes the static check of the test file, and the same file with a module-level `import numpy` fails it; `check` refuses an existing level folder; `check` on a level whose `job_id` is `login` needs no Slurm log; the freeze parser reads both `name==version` and `name @ url` lines and treats `tables_io` as `tables-io`; `check` and `record` exit 1 and write nothing when `records.git_describe` is monkeypatched to return a `-dirty` value; `status` prints the line format above from a synthetic `check.json`.
4. Write the scripts. `scripts/rehearsal/run_level.sh` (comments may be reworded; the logic stays):

   ```bash
   #!/bin/bash
   # One rehearsal level of som_augmentation, run in the submission worktree. From the card worktree root after
   # ". ./ENV.sh": bash scripts/rehearsal/run_level.sh <level>   (l1a l1b l2a l2b l2c l2d, or a repeat such as l1b-r2)
   set -u
   level="${1:?usage: run_level.sh <level>}"
   R=/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01
   TARBALL=/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC/output/data/tarball/20261031-01/som_augmentation_v20261031-01.tgz
   venv=""
   case "${level%-r2}" in
       l1a) extra=(SKIP_TASKS_23=1) ;;
       l1b) extra=() ;;
       l2a) venv="${R}/venv"; extra=(SOM_AUGMENTATION_SUBMISSION_URL="file://${TARBALL}") ;;
       l2b|l2c) venv="${R}/venv"; extra=() ;;
       l2d) venv="${R}/venv_shared"; extra=(SHORT_TASKS_23=1) ;;
       *) echo "run_level.sh: unknown level ${level}" >&2; exit 2 ;;
   esac
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/submission || exit 1
   [ -d tests/public ] && [ ! -L tests/public ] || { echo "run_level.sh: tests/public is not a real folder" >&2; exit 3; }
   for f in tests/test_som_augmentation.py requirements_som_augmentation.txt .github/workflows/submit_som_augmentation.yaml; do
       [ -f "${f}" ] || { echo "run_level.sh: ${f} is missing" >&2; exit 3; }
   done
   if [ -z "${venv}" ]; then   # level 1 needs the staged entry
       [ "$(cat submissions/som_augmentation/VERSION 2>/dev/null)" = 20261031-01 ] || { echo "run_level.sh: entry not staged" >&2; exit 3; }
   else                        # level 2 needs an absent entry folder, so that the fixture downloads
       [ ! -e submissions/som_augmentation ] && [ -x "${venv}/bin/python" ] || { echo "run_level.sh: level-2 precondition" >&2; exit 3; }
   fi
   work="${R}/${level}"
   mkdir "${work}" "${work}/tmp" || exit 1    # a level folder is never reused
   echo "${SLURM_JOB_ID:-login}" > "${work}/job_id"
   if [ -z "${venv}" ]; then   # level 1: RAILConda from ENV.sh, without PYTHONPATH (proves pipeline is not needed)
       run=(env -u PYTHONPATH NO_TEARDOWN=1 RUNNER_TEMP="${work}/tmp" "${extra[@]}" "${PYTHON:?}" -s -P)
   else                        # level 2: clean room; only the launcher's two CPU limits (AGENTS.md section 3) pass in
       run=(env -i HOME="${R}/home" USER="${USER}" LOGNAME="${USER}" LANG=C.UTF-8 PATH=/usr/bin:/bin
            TMPDIR="${work}/tmp" RUNNER_TEMP="${work}/tmp" PYTHONNOUSERSITE=1 HDF5_USE_FILE_LOCKING=FALSE
            OMP_NUM_THREADS="${OMP_NUM_THREADS:?}" LOKY_MAX_CPU_COUNT="${LOKY_MAX_CPU_COUNT:?}"
            NO_TEARDOWN=1 "${extra[@]}" "${venv}/bin/python")
   fi
   "${run[@]}" - > "${work}/environment.txt" 2>&1 <<'EOF'
   import importlib.util
   import os
   import sys
   
   names = ("HOME", "PATH", "PYTHONPATH", "PYTHONNOUSERSITE", "NO_TEARDOWN", "SKIP_TASKS_23", "SHORT_TASKS_23",
            "SOM_AUGMENTATION_SUBMISSION_URL", "ALLOW_DOWNLOAD_FAIL", "SKIP_TASKSETS_34", "PZDC_PUBLIC_URL",
            "DESCPZDC_CI_MAX_TRAIN", "RUNNER_TEMP", "HDF5_USE_FILE_LOCKING", "OMP_NUM_THREADS", "LOKY_MAX_CPU_COUNT")
   for name in names:
       print(f"{name}={os.environ.get(name, '<unset>')}")
   print(f"cpus={len(os.sched_getaffinity(0))}")
   print(f"sys.prefix={os.path.realpath(sys.prefix)}")
   print(f"pipeline_importable={importlib.util.find_spec('pipeline') is not None}")
   EOF
   start=$(date +%s)
   "${run[@]}" -m pytest -s -p no:cacheprovider tests/test_som_augmentation.py > "${work}/pytest.log" 2>&1
   code=$?
   echo $(( $(date +%s) - start )) > "${work}/wall_seconds"
   echo "${code}" > "${work}/exit_code"
   exit "${code}"
   ```

   `scripts/rehearsal/build_venv.sh` (it mirrors the CI install, in the same clean room):

   ```bash
   #!/bin/bash
   # Throwaway level-2 virtual environment (card c04_rehearsal). From the card worktree root after ". ./ENV.sh":
   # bash scripts/rehearsal/build_venv.sh venv|venv_shared. Nothing from ENV.sh reaches pip.
   set -u
   name="${1:?usage: build_venv.sh venv|venv_shared}"
   R=/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01
   RAILPY=/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/Conda/envs/RAILConda/bin/python
   case "${name}" in venv|venv_shared) ;; *) echo "build_venv.sh: unknown name ${name}" >&2; exit 2 ;; esac
   [ ! -e "${R}/${name}" ] || { echo "build_venv.sh: ${R}/${name} exists" >&2; exit 1; }
   pins=()
   if [ "${name}" = venv_shared ]; then        # the organisers' shared-environment pins
       printf '%s\n' numpy==2.4.4 scikit-learn==1.9.0 h5py==3.16.0 qp-prob==1.1.0 tables-io==1.1.0 > "${R}/venv_shared.constraints.txt"
       pins=(-c "${R}/venv_shared.constraints.txt")
   fi
   clean=(env -i HOME="${R}/home" USER="${USER}" LOGNAME="${USER}" LANG=C.UTF-8 PATH=/usr/bin:/bin
          TMPDIR="${R}/tmp" PYTHONNOUSERSITE=1 PIP_CACHE_DIR=/pscratch/sd/y/yhzhang/DESC-PZDC/cache/pip)
   py="${R}/${name}/bin/python"
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/submission || exit 1
   {
       "${clean[@]}" "${RAILPY}" -m venv "${R}/${name}" &&
       "${clean[@]}" "${py}" -m pip install -U pip wheel &&
       "${clean[@]}" "${py}" -m pip install "${pins[@]}" . &&
       "${clean[@]}" "${py}" -m pip install "${pins[@]}" '.[dev]' &&
       "${clean[@]}" "${py}" -m pip install "${pins[@]}" -r requirements_som_augmentation.txt
   } > "${R}/${name}.build.log" 2>&1 || { echo "build_venv.sh: failed, see ${R}/${name}.build.log" >&2; exit 1; }
   "${clean[@]}" "${py}" -m pip freeze > "${R}/${name}.pip-freeze.txt"
   "${clean[@]}" "${py}" -m pip check > "${R}/${name}.pip-check.txt" 2>&1
   echo "build_venv.sh: ${R}/${name} built"
   ```

   The five launchers are copies of `scripts/template.sh` (no arrays): keep `--account=m1727`, `--constraint=cpu` and the template's `--output`; set `--job-name=pzdc_rehearsal_<level>`, the QOS, size and time below, a header comment naming the level, the CPU export below in place of the template's `export` line (flexcode wraps its boosters in `MultiOutputRegressor(n_jobs=-1)`, which would otherwise start one loky worker per logical CPU; `run_level.sh` passes both values into the level-2 clean room, and on L2c they equal what loky detects on the 4-vCPU runner), and, after the template's `. ./ENV.sh || exit 1`, that export and the job line, the single command `bash scripts/rehearsal/run_level.sh "${1:-<level>}"` (so `sbatch scripts/rehearsal/l1b.sh l1b-r2` runs a repeat).

   | Launcher | QOS and size | CPU export | Time |
   |---|---|---|---|
   | `l1b.sh`, `l2a.sh`, `l2b.sh`, `l2d.sh` | `--qos=regular`, `--nodes=1` | `export OMP_NUM_THREADS=32 LOKY_MAX_CPU_COUNT=32` | `--time=02:00:00` |
   | `l2c.sh` | `--qos=shared`, `--ntasks=1`, `--cpus-per-task=4`, `--mem=7G` (the shared QOS allows at most about 1.9 GB per CPU; a larger `--mem` makes Slurm allocate and bind more CPUs; no `--nodes`) | `export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" LOKY_MAX_CPU_COUNT="${SLURM_CPUS_PER_TASK}"` (4) | `--time=06:00:00` |

5. Check, commit, then run the read-only preflight (exit 0, else stop):

   ```bash
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && ruff check pipeline tests && "$PYTHON" -s -P -m pytest && git status --short --ignored
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal preflight
   ```

6. Rehearsal folder, entry-file hashes, and `tests/public` as a real folder (a symbolic link would not work: the challenge's `.gitignore` pattern `public/` matches folders only). Expect `OK` for the manifest and no other output:

   ```bash
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && R=/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01 && mkdir -p /pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal && mkdir "$R" "$R/home" "$R/tmp" && cd "$PZDC_SUBMISSION" && sha256sum tests/test_som_augmentation.py requirements_som_augmentation.txt .github/workflows/submit_som_augmentation.yaml > "$R/entry_files.sha256" && mkdir tests/public && cp --preserve=mode,timestamps "$PZDC_PUBLIC"/extracted/public/pz_challenge_taskset_*_{training,test}_{1yr,10yr}.hdf5 tests/public/ && cd tests && echo "d94dac14344eeb46bc1bba777ee02363bd57b6130bc555d880264ba6b78617b4  $PZDC_PUBLIC/PROVENANCE/SHA256_EXTRACTED.txt" | sha256sum -c - && sha256sum -c --strict --quiet "$PZDC_PUBLIC/PROVENANCE/SHA256_EXTRACTED.txt"
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal public
   ```

   **Resuming after the 31 October stop in this step.** The resumed run of 31 October created `$R` with `home/`, `tmp/` and `entry_files.sha256`, and copied the 32 files into `submission/tests/public/`. Its `cp -p` then exited 1, because the copies on scratch cannot take the `lsst` group of the originals on CFS (the contents were copied; `cp --preserve=mode,timestamps` above avoids this from now on). Keep those folders and files: do not re-create, delete or re-copy them, and do not run `preflight` again (it ran once, before step 6, and passed; the stop condition on folders it requires to be absent refers to that run). Run only the rest of this step:

   ```bash
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && cd "$PZDC_SUBMISSION/tests" && echo "d94dac14344eeb46bc1bba777ee02363bd57b6130bc555d880264ba6b78617b4  $PZDC_PUBLIC/PROVENANCE/SHA256_EXTRACTED.txt" | sha256sum -c - && sha256sum -c --strict --quiet "$PZDC_PUBLIC/PROVENANCE/SHA256_EXTRACTED.txt"
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal public
   ```

   Then compare the existing `$R/entry_files.sha256` as below. A checksum that fails is a stop.

   The three hashes in `$R/entry_files.sha256` must equal the `sha256sum` values in c03's section 10 report on branch `card/c03_r0_build` (read in step 1); otherwise stop.

7. **L1a** (login node, about 10 min; premade files only), then its check; record the result in section 10 and commit:

   ```bash
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && mkdir -p "$PZDC_SUBMISSION/submissions" && mkdir "$PZDC_SUBMISSION/submissions/som_augmentation" && cp --preserve=mode,timestamps "$PZDC_OUTPUT"/staging/som_augmentation/20261031-01/* "$PZDC_SUBMISSION/submissions/som_augmentation/" && bash scripts/rehearsal/run_level.sh l1a; echo "exit $?"
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal check --level l1a
   ```

8. **L1b** (full harness, RAILConda, re-staged from staging). While it runs, build the clean venv on the login node without editing the worktree. Follow the job, then check it; section 10; commit:

   ```bash
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && test -z "$(git status --porcelain)" && rm -rf "$PZDC_SUBMISSION/submissions/som_augmentation" && mkdir "$PZDC_SUBMISSION/submissions/som_augmentation" && cp --preserve=mode,timestamps "$PZDC_OUTPUT"/staging/som_augmentation/20261031-01/* "$PZDC_SUBMISSION/submissions/som_augmentation/" && sbatch scripts/rehearsal/l1b.sh
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && bash scripts/rehearsal/build_venv.sh venv
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && squeue -u yhzhang -h -o "%i %j %T %M" && sacct -j <job id> -X -o JobID,JobName,State,Elapsed,ExitCode
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal check --level l1b
   ```

9. **L2a** (clean venv, `file://` URL, regular node), only after `l1b` passes; then `check --level l2a` as above:

   ```bash
   cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && test -z "$(git status --porcelain)" && rm -rf "$PZDC_SUBMISSION/submissions/som_augmentation" && sbatch scripts/rehearsal/l2a.sh
   ```

10. **Stop.** Run the status below, fill in section 10 for phase 1, commit, and hand back for the user's G4. Do not wait for G4 in the session.

    ```bash
    cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal status
    ```

**Phase 2** (only when section 8 says G4 is done; first run `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && git log -3 --oneline -- documents/tasks/c04_rehearsal.md` and read this card again)

11. Portal check, without downloading: HTTP success, and the last `content-length` equals the local size.

    ```bash
    cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && curl -sSfIL https://portal.nersc.gov/cfs/lsst/yhzhang/DESC-PZDC/som_augmentation_v20261031-01.tgz | tr -d "\r" | grep -i "^content-length"; stat -c %s "$PZDC_OUTPUT/data/tarball/20261031-01/som_augmentation_v20261031-01.tgz"
    ```

12. **L2b** (real URL, regular node), then its check; section 10; commit:

    ```bash
    cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && test -z "$(git status --porcelain)" && rm -rf "$PZDC_SUBMISSION/submissions/som_augmentation" && sbatch scripts/rehearsal/l2b.sh
    cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal check --level l2b
    ```

13. **L2c** (timing: shared, 4 CPUs, 7 GB, 6 h), only after `l2b` passes, then its check. Report the wall seconds against the 4.5 h target (16200 s); a miss is a finding for review, not a fix for this card:

    ```bash
    cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && test -z "$(git status --porcelain)" && rm -rf "$PZDC_SUBMISSION/submissions/som_augmentation" && sbatch scripts/rehearsal/l2c.sh
    cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal check --level l2c
    ```

14. **L2d** (optional; only if section 8 requests it). Build the pinned venv (it may run while L2c runs); submit only after L2c has ended and been checked. If pip cannot resolve the pins, keep the build log, skip L2d and report:

    ```bash
    cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && bash scripts/rehearsal/build_venv.sh venv_shared
    cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && test -z "$(git status --porcelain)" && rm -rf "$PZDC_SUBMISSION/submissions/som_augmentation" && sbatch scripts/rehearsal/l2d.sh
    cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal check --level l2d
    ```

15. Write the record and the final status, then the final section 10, and commit:

    ```bash
    cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal record && "$PYTHON" -s -P -m pipeline.submission.rehearsal status
    ```

## 6. Acceptance

Each line is a command and its expected result.

- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && ruff check pipeline tests` reports no errors.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pytest` passes (from the card worktree only).
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && git status --short --ignored` shows only `!!` lines for `.ruff_cache/` and `__pycache__/` folders, and nothing uncommitted.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal preflight` exits 0 (once, before step 6).
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && cd "$PZDC_SUBMISSION/tests" && test -d public && test ! -L public && ls public | wc -l && sha256sum -c --strict --quiet "$PZDC_PUBLIC/PROVENANCE/SHA256_EXTRACTED.txt"` prints `32` and exits 0; `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal public` exits 0.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.submission.rehearsal status` prints, in order: `l1a pass exit=0 wall=<s> passed=4 keys=16 times=0 gated=16 pairs=0 staging=32/32 cpus=<n>`; `l1b pass exit=0 wall=<s> passed=4 keys=48 times=32 gated=48 pairs=16 staging=32/32 cpus=<n>`; `l2a` with the same full-mode counts (end of phase 1); then `l2b` with the full-mode counts; `l2c pass exit=0 wall=<s, below 21600> passed=4 keys=48 times=32 gated=48 pairs=16 staging=32/32 cpus=4`; and, if requested, `l2d pass exit=0 wall=<s> passed=4 keys=30 times=14 gated=30 pairs=7 staging=32/32 cpus=<n>`. A level repeated under section 8 shows its failed attempt, then `<level>-r2 pass ...` with the same counts.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && R=/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01 && for l in l1a l1b l2a l2b l2c; do echo "== $l"; grep -E "^(PYTHONPATH|NO_TEARDOWN|SKIP_TASKS_23|SHORT_TASKS_23|SOM_AUGMENTATION_SUBMISSION_URL|ALLOW_DOWNLOAD_FAIL|SKIP_TASKSETS_34|PZDC_PUBLIC_URL|DESCPZDC_CI_MAX_TRAIN|PATH|HOME|OMP_NUM_THREADS|LOKY_MAX_CPU_COUNT|cpus|sys.prefix|pipeline_importable)=" "$R/$l/environment.txt"; done` (add `l2d` and any `-r2` level when they ran) shows, for every level, `PYTHONPATH=<unset>`, `NO_TEARDOWN=1`, `ALLOW_DOWNLOAD_FAIL=<unset>`, `SKIP_TASKSETS_34=<unset>`, `PZDC_PUBLIC_URL=<unset>`, `DESCPZDC_CI_MAX_TRAIN=<unset>` and `pipeline_importable=False`. `SKIP_TASKS_23=1` appears only for l1a, `SHORT_TASKS_23=1` only for l2d, and `SOM_AUGMENTATION_SUBMISSION_URL=file:///global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC/output/data/tarball/20261031-01/som_augmentation_v20261031-01.tgz` only for l2a. Level 1 shows `sys.prefix=/global/cfs/cdirs/desc-mcp/CosmoCloud/Conda/envs/RAILConda` (the real path of `$RAILENV`). Level 2 shows `PATH=/usr/bin:/bin`, `HOME=/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01/home` and `sys.prefix` equal to the real path of `$R/venv` (`$R/venv_shared` for l2d). l1b, l2a, l2b and l2d show `OMP_NUM_THREADS=32` and `LOKY_MAX_CPU_COUNT=32`; l2c shows `OMP_NUM_THREADS=4`, `LOKY_MAX_CPU_COUNT=4` and `cpus=4`.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && R=/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01 && sacct -X -j "$(cat "$R"/l1b/job_id "$R"/l2a/job_id "$R"/l2b/job_id "$R"/l2c/job_id | paste -sd,)" -o JobID,JobName%24,State,ExitCode,Elapsed,AllocCPUS,ReqMem` shows every job `COMPLETED` `0:0`, and the `pzdc_rehearsal_l2c` job has `AllocCPUS` 4 and `ReqMem` 7G. In phase 1 use l1b and l2a only; add l2d and any `-r2` job ids when they ran.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && git -C "$PZDC_SUBMISSION" --no-optional-locks status --porcelain --untracked-files=all` prints exactly `?? .github/workflows/submit_som_augmentation.yaml`, `?? requirements_som_augmentation.txt` and `?? tests/test_som_augmentation.py`, or nothing if Claude has committed them on `submission` (then `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && git -C "$PZDC_SUBMISSION" diff --name-only 80a8d4506e16fc96a66cad90bad49d578d39ec4a HEAD` prints exactly these three paths).
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && R=/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01 && cd "$PZDC_SUBMISSION" && sha256sum -c "$R/entry_files.sha256"` prints 3 `OK`.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && R=/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01 && grep -x "include-system-site-packages = false" "$R/venv/pyvenv.cfg"` matches; for L2d, `$R/venv_shared.pip-freeze.txt` holds the five pins exactly.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && R=/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01 && cat "$R/l2c/wall_seconds"` is below 21600 (the CI cap; required); it is reported against 16200 (the target).
- After step 15: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c04_rehearsal && . ./ENV.sh && "$PYTHON" -s -P -c "import json, sys; r = json.load(open(sys.argv[1])); print(r[\"stage\"], r[\"run\"], r[\"git\"].endswith(\"-dirty\"), len(r[\"inputs\"]), len(r[\"environment\"]))" "$PZDC_OUTPUT/records/rehearsal/20261031-01/record.json"` prints `rehearsal 20261031-01 False 39 5`. The 39 inputs are the tarball, its `.sha256`, the 33 staging files, the 3 entry files and `SHA256_EXTRACTED.txt`.

## 7. Outputs and compute

- **Output run folders, with exact ids** (new; this card creates them): `$PZDC_OUTPUT/data/rehearsal/20261031-01/` (one subfolder per level, written by `check`). The run's record `$PZDC_OUTPUT/records/rehearsal/20261031-01/record.json` is written once, by `record`, at the end of the card.
- **Scratch work folders:** `$R` = `/pscratch/sd/y/yhzhang/DESC-PZDC/rehearsal/20261031-01/` (`home/`, `tmp/`, `venv/`, `venv_shared/`, one folder per level, `entry_files.sha256`, build logs and freezes); `submission/tests/public/`; `submission/submissions/som_augmentation/`; Slurm logs in `$PZDC_LOGS`.
- **Compute:** L1a on a login node; L1b, L2a, L2b and L2d each one `regular` node for at most 2 h; L2c one `shared` allocation of 4 CPUs and 7 GB for at most 6 h; at most one repeat per level (section 8), so at most 8 `regular` jobs and 2 L2c jobs. Budget: at most 28 node-hours, the worst case of these limits (8 × 2 h = 16, plus 2 × 6 h = 12 even if each L2c job were charged as a whole node; the shared QOS charges only the job's share of a node, far less). Before each `sbatch`, check that this level has at most one earlier job; ask before more.

## 8. Card-specific rules

AGENTS.md section 4 always applies. In addition:

**Phase 2 gate** (Claude updates this block with a commit on `card/c04_rehearsal` after the user's G4; until it says done, phase 2 must not start):
- G4 (tarball installed on the portal, its sha256 checked by the user from outside NERSC): **not done**.
- Portal URL: `https://portal.nersc.gov/cfs/lsst/yhzhang/DESC-PZDC/som_augmentation_v20261031-01.tgz`. If this line ever names another URL, stop: the test file would no longer match.
- L2d: **not requested**.
- Card ends after phase 1 (then run only step 15 and hand back): **no**.

Rules:
- **pytest in `submission/`** runs only through `run_level.sh`, always naming `tests/test_som_augmentation.py`. Never a bare pytest there, never pytest in `evaluation/` or in `/pscratch/sd/y/yhzhang/DESC-PZDC`, never `scripts/prepare_submission.py`.
- **Never commit, stage, stash, check out, reset or switch branches in `submission/`**, and never edit its tracked files or the three entry files. If an entry file needs a change, stop: it belongs to c02 or c03.
- **c03 is read, never changed.** Use `card/c03_r0_build` only with `git log`, `git rev-parse` and `git show`; never merge, cherry-pick, rebase or check it out, and never write in its worktree `/pscratch/sd/y/yhzhang/DESC-PZDC/cards/c03_r0_build` or its work folder `/pscratch/sd/y/yhzhang/DESC-PZDC/work/c03_r0_build/`. If c03's report or products need a change, stop: it belongs to c03.
- **Deletions the user approves through this card**, and no others: `rm -rf "$PZDC_SUBMISSION/submissions/som_augmentation"` immediately before L1b, L2a, L2b, L2c and L2d (and before an allowed repeat). Never delete `tests/public`, anything under `$R`, the staging folder, the tarball or any output.
- **Environments:** RAILConda only through `$PYTHON`, never installed into. `pip` runs only inside `build_venv.sh`, only into `$R/venv` or `$R/venv_shared`, never with `--user`. Level-2 builds and runs use the `env -i` clean room exactly as written; never add variables to it. Never pass `PYTHONPATH` to the harness.
- **Never write to `/global/cfs/cdirs/lsst/www`**, never create the portal folder, never upload, copy or download the tarball yourself: G4 is the user's.
- **Subtask 3 and the holdout rule.** In L1b and L2a–L2d the harness's subtask 3 trains on each whole public training file, holdout-fold rows included, by the challenge's design. This AGENTS.md section 4 rule allows it: "Harness runs (rehearsal levels) and runtime timing checks may train on whole public training files, because the harness's subtask 3 does so by design; their outputs are never compared with labels, scored, summarised beyond the estimate gate, or used for any choice." Its bump and sharpen are tuned inside `runtime.train` on the inner-tuning split of that file, as the section 4 rule requires: "Estimator hyper-parameters are tuned only on the inner-tuning split of the rows the model is trained on: fold 0 for research comparisons, folds 0 and 1 for the final models (decision D7), the whole public file in harness runs." The `outputs_3` models are never saved. The gate (flags, row count, `object_id`, `zmode` on the grid, finite PDFs and CDF) and the `outputs_2`-vs-premade equality are the only computations on `outputs_2` and `outputs_3`. Never compare them with any truth, score, plot or summarise them, never copy them to staging, never run the organisers' metric or scoring functions, and record or report nothing computed from them beyond pass or fail.
- **Repeats** (`<level>-r2`, at most one per level) only when the logs show a cause outside our code: node failure, Slurm preemption, or a portal download failure in L2b–L2d (wait 10 min first). Never repeat after a code, data or check failure. Report every attempt.
- **Order:** one level at a time (they share `submissions/som_augmentation`); run `check` for a level before deleting its entry folder; never edit the worktree while a job is pending or running; commit before every `sbatch`.
- **Reporting:** pass or fail per check, record paths, job ids and wall times may go into section 10; no metric values.

## 9. Stop conditions

Stop, commit what you have, fill in the report and hand back when:
- `ENV.sh` prints a message, or a package is missing;
- the start condition of section 1 fails: `card/c03_r0_build` is missing, c03's section 10 status is not `done`, or a check of step 1 on c03's outputs or the `submission` state gives anything other than the expected output;
- an acceptance check fails and the fix is outside this card's files;
- a step needs a path that sections 3, 4 or 7 do not list, or anything on the denylist;
- the node-hour budget would be exceeded;
- SSH to Perlmutter is refused, or the certificate has less than 3 hours left before a long step (only when running from the Mac, local check: `ssh-keygen -L -f ~/.ssh/nersc-cert.pub | grep Valid`; not applicable when Codex runs on Perlmutter itself);
- anything would be pushed, posted, uploaded, sent or deleted (other than the deletions in section 8);
- `preflight` fails, or a folder it requires to be absent exists;
- pytest exits non-zero, or `check` fails, at any level: do not start the next level;
- the entry files' hashes change during the card, or the `submission` git state changes in any way other than Claude committing exactly the three entry files on branch `submission` (allowed at any time; afterwards `git -C "$PZDC_SUBMISSION" --no-optional-locks status --porcelain --untracked-files=all` prints nothing and `git -C "$PZDC_SUBMISSION" diff --name-only 80a8d4506e16fc96a66cad90bad49d578d39ec4a HEAD` prints exactly the three paths), or you learn that `upstream/main` has moved past `80a8d45`;
- a level-2 build cannot install the entry's requirements (for L2d: skip it and report instead);
- L2c is killed at 6 h or its wall time reaches 21600 s;
- L2c's `sacct` shows `AllocCPUS` other than 4, its `cpus=` line is not 4, or it fails for memory: report `MaxRSS`, and never raise `--mem` above 7G without asking;
- phase 1 is complete (step 10), or phase 2 would start while section 8 says G4 is not done.

## 10. Report (filled in by the worker)

- **Status:** done / partial / blocked.
- **Base commit and commits:**
- **What changed:**
- **Commands run** (exact, in order):
- **Results:** the record paths, and pass or fail for each acceptance check. No metric values or figures: they stay in the records on CFS.
- **Deviations from the card, and why:**
- **Open questions for review:**
