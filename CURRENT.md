# Current state

Updated 1 November 2026.

## Done

- Phase S (set-up) on NERSC Perlmutter: the fork, the worktrees `development`, `submission` and `evaluation`, v1 archived on CFS, RAILConda built, validated and locked (`documents/COMPUTING.md`), the skeleton.
- c01 (data layer), c02 (shipped runtime and gates), c03 (the R0 entry `som_augmentation`, version `20261031-01`: tarball on CFS, three entry files uncommitted in `submission/`), c05 and c06 (the SOM-resampling recipe then called R1, at 32 x 32 and at 100 x 100 with 1,000 groups): merged. Their verdicts are in the records on CFS.
- The SOM-resampling recipe is retired (the user's decision, 1 November 2026). Its code is kept at the tag `archive/r1-resampling` and its runs stay in place, listed in `documents/archive/r1_resampling.md` and `$PZDC_OUTPUT/archive/r1_resampling/INDEX.json`. c06's SOMs (run `20261031-02`) stay active as the units of the augmentation.

## In progress

- c04_rehearsal: phase 1 is done (L1a, L1b and L2a passed). Phase 2 (L2b and the 4-core timing L2c) waits for the user's G4 and Claude's section-8 gate commit.
- c07_mocks: the Diffsky (roman_rubin_2023 v1.1.3) and CosmoDC2 (v1.1.4) noiseless samples and the copied survey maps are done (run `20261031-03`). The first noise identification rejected its point-source and `auto` candidates. The amended card identifies GAaP extended-source noise, the type that RAIL's truth-to-observed LSST error model uses, and adds it under run `20261101-01`; the input of R2. GalSBI is deferred.

## Next

- c08 (to write): the Last Journey Diffsky mock `sdss_feniks_hizels_261013_10_14_2026` (`/global/cfs/cdirs/hacc/OpenCosmo/LastJourney/synthetic_galaxies/`), read with opencosmo, with c07's noise, under a new run id.
- c09_augment (card committed, worktree ready): first removes the retired recipe's code; then adds the augmentation recipes R1 (mocks in the SOM groups without a training object) and R2 (mocks in the groups without a spectroscopic label), with c07's noisy mocks resampled to the test occupancy and no resampling of the training rows. Compared with R0 on the validation fold and in a cross-mock test (run id `20261101-02`). Its runs start once c07's noisy mocks exist.

## Open

- Recipe names in records: up to run `20261031-02`, "R1" is the retired SOM resampling; from run `20261101-02` on, R1 and R2 are the augmentation recipes.
- AGENTS.md does not yet state two exceptions that the user approved: the c04 clean room, and the opencosmo environment `/pscratch/sd/y/yhzhang/DESC-PZDC/work/opencosmo_env` (opencosmo and hdf5plugin, only for reading Last Journey mocks).
- On the shared queue, 8 CPUs take at most 14 GB and 4 CPUs 7 GB; more memory raises the CPU count.
- Tests and checks run with the `ENV.sh` of the checkout they test: `PZDC_CODE` decides which `pipeline` is imported.
- The validation fold covers only part of the faint test population in task sets 2-4; labelled mocks for R2 start with c07.
- TPZ and GPz: the challenge allows `pz-rail-*` requirements, AGENTS.md does not; to be decided after R2.
- CI-clean rehearsal environment: a recipe, built at each rehearsal.
- MockConda, CosmoConda and TensorConda: later.
- SOMZCloud on the new RAILConda: checked when that project resumes.
- v1's holdout products are denied by rule (AGENTS.md section 4); moving them into a quarantine folder waits for the user's approval.
