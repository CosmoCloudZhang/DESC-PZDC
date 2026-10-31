# Current state

Updated 31 October 2026.

## Done

- Phase S (set-up) on NERSC Perlmutter: the fork, the worktrees `development`, `submission` and `evaluation`, v1 archived on CFS, RAILConda built, validated and locked (`documents/COMPUTING.md`), the skeleton.
- c01 (data layer), c02 (shipped runtime and gates), c03 (the R0 entry `som_augmentation`, version `20261031-01`: tarball on CFS, three entry files uncommitted in `submission/`) and c05 (32 x 32 SOMs, R1, the R0 against R1 comparison; verdict in the records on CFS): merged.

## Paused

- c04_rehearsal stopped in step 1: its clean room seemed to conflict with the rule against overriding ENV.sh's temporary and cache settings. The user has decided that the card's clean room, run as written, is allowed; c04 waits for the user to restart it. The R0 submission waits for c04 and the user's gates.

## Next

- c06_som100: 100 x 100 SOMs with 1,000 contiguous cell groups, and R0 against R1 again under the organisers' point metrics (run ids `20261031-02`).
- c07_mocks: Diffsky (roman_rubin_2023 v1.1.3) and CosmoDC2 (v1.1.4) mock samples with the challenge's survey noise, identified from the public test files (run id `20261031-03`); the input of R2. GalSBI is deferred.

## Open

- AGENTS.md section 3 does not yet state the clean-room exception.
- The validation fold covers only part of the faint test population in task sets 2-4; labelled mocks for R2 start with c07.
- CI-clean rehearsal environment: a recipe, built at each rehearsal.
- MockConda, CosmoConda and TensorConda: later.
- SOMZCloud on the new RAILConda: checked when that project resumes.
- v1's holdout products are denied by rule (AGENTS.md section 4); moving them into a quarantine folder waits for the user's approval.
