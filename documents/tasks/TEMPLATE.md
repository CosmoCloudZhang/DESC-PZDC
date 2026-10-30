# <card-id>: <title>

Copy this file to `documents/tasks/<card-id>.md`. A card id is lower-case, for example `c01_data_layer`. Sections 1 to 9 are written before the card starts, and the card is committed on `development` before its worktree is created. Section 10 is filled in by whoever does the work. This branch is public: no metric values, figures or private notes in a card.

## 1. Branch and worktree

- Branch `card/<card-id>`, from the `development` commit that adds this card. The card was written against `development` at `<hash>`; if `development` has moved since, read `git log <hash>..development` before starting. Record the actual base commit in the report.
- Worktree, created once (reuse it if it exists; never re-create, reset or remove it):

  ```bash
  git -C /pscratch/sd/y/yhzhang/DESC-PZDC/development worktree add /pscratch/sd/y/yhzhang/DESC-PZDC/cards/<card-id> -b card/<card-id> development
  # every later command: cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/<card-id> && . ./ENV.sh && <command>
  ```

## 2. Goal

One or two sentences: what exists when this card is done, and why it matters for the entry.

## 3. Context

- **Work plan:** the rules and design choices this card relies on, quoted here in full. The work plan is not in this repository; do not look for it elsewhere.
- **Earlier cards and their outputs** (record paths):
- **Inputs** (read-only), with paths and checksums:
- **Denylist** (never list, read or use): the organisers' data area, `nz_reserved.tgz` and any reserved or hidden truth, the full Cardinal and Flagship truth catalogues, v1's quarantined holdout products, and `admin_utils.evaluate_submission`, `run_submission` and `cleanup_submission_files`.

## 4. Files

- **May create or change:**
- **Always allowed:** section 10 of this card.
- **Must not change:** everything else, and always `ENV.sh`, `AGENTS.md`, `pyproject.toml` and `config/entries.toml` unless listed above.

## 5. Steps

1.
2.
3.

## 6. Acceptance

Each line is a command and its expected result.

- `... && . ./ENV.sh && ruff check pipeline tests` reports no errors.
- `... && . ./ENV.sh && "$PYTHON" -s -P -m pytest` passes.
- `git status --short --ignored` shows only the expected ignored files, and nothing uncommitted.
-

## 7. Outputs and compute

- **Output run folders, with exact ids** (new; this card creates them): `$PZDC_OUTPUT/<kind>/<stage>/<YYYYMMDD-NN>/`. Each run's record: `$PZDC_OUTPUT/records/<stage>/<YYYYMMDD-NN>/record.json`.
- **Scratch work folders** (if any):
- **Compute:** login only / Slurm, at most `<n>` node-hours, QOS `<qos>`.

## 8. Card-specific rules

AGENTS.md section 4 always applies. Add anything specific here, for example which folds may be read.

## 9. Stop conditions

Stop, commit what you have, fill in the report and hand back when:
- `ENV.sh` prints a message, or a package is missing;
- an acceptance check fails and the fix is outside this card's files;
- a step needs a path that sections 3, 4 or 7 do not list, or anything on the denylist;
- the node-hour budget would be exceeded;
- SSH to Perlmutter is refused, or the certificate has less than 3 hours left before a long step;
- anything would be pushed, posted, uploaded, sent or deleted.

## 10. Report (filled in by the worker)

- **Status:** done / partial / blocked.
- **Base commit and commits:**
- **What changed:**
- **Commands run** (exact, in order):
- **Results:** the record paths, and pass or fail for each acceptance check. No metric values or figures: they stay in the records on CFS.
- **Deviations from the card, and why:**
- **Open questions for review:**
