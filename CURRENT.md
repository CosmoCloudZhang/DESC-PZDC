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

Cards in `documents/tasks/` (deadline: 31 October 2026):
1. `c01_data_layer` and `c02_runtime_template`, in parallel.
2. `c03_r0_build`, then `c04_rehearsal`: the R0 entry `som_augmentation`.
3. `c05_r1_track`, in parallel with c03 and c04: R1 against R0 under the pre-registered rule.

## Open

- CI-clean rehearsal environment: a recipe, built at each rehearsal.
- MockConda, CosmoConda and TensorConda: later.
- SOMZCloud on the new RAILConda: checked when that project resumes.
- v1's holdout products are denied by rule (AGENTS.md section 4); moving them into a quarantine folder waits for the user's approval.
