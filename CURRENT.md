# Current state

Updated 30 October 2026.

## Done

- Phase S (set-up) on NERSC Perlmutter:
  - the fork `CosmoCloudZhang/DESC-PZDC`, with `main` mirroring upstream at `80a8d45`;
  - the worktrees `development`, `submission` and `evaluation` in `/pscratch/sd/y/yhzhang/DESC-PZDC`;
  - v1 archived on CFS (`DESC-PZDC/archive/v1_20261030`);
  - RAILConda built, validated on compute nodes and locked (`documents/COMPUTING.md`);
  - this skeleton, the first commit on `development`.

## Next

1. Work plan v4 (kept outside this public repository) and the step-by-step cards for the first entry (deadline: 31 October 2026).
2. The data layer, folds and harness-layout truth files.
3. The runtime module, the entry template and the first entry.

## Open

- CI-clean rehearsal environment: a recipe, built at each rehearsal.
- MockConda, CosmoConda and TensorConda: later.
- SOMZCloud on the new RAILConda: checked when that project resumes.
- v1's holdout products are denied by rule (AGENTS.md section 4); moving them into a quarantine folder waits for the user's approval.
