# Computing

## Environment

There is one environment, **RAILConda**, at `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/Conda/envs/RAILConda`. It was built on 30 October 2026, validated on CPU compute nodes and then locked.

- Python 3.13.18, numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, astropy-base 8.0.2, matplotlib-base 3.11.2, scikit-learn 1.9.1, jax 0.12 (CPU), xgboost 3.4.2 (CPU), somoclu 1.7.6.
- **Cray builds:** mpi4py 4.1.2 against cray-mpich/9.1.0, and h5py 3.16.0 with parallel HDF5 against cray-hdf5-parallel/1.14.3.9. Both are CPU-only.
- PyTables 3.11.1 (PyPI wheel with its own HDF5 1.14.6).
- RAIL 2.x: pz-rail-base 2.0.11, som, tpz, gpz-v1, flexzboost, projects and pipelines; qp-prob 1.1.4, tables-io 1.1.3, ceci 2.7.2.
- pz-data-challenge 0.3.0 from the pinned evaluator at `80a8d45` (a normal install, not editable).

**Locked:** pip refuses ordinary installs (`externally-managed-environment`), but not with `--user`, `--prefix`, `--target` or `--root`; conda refuses changes (`conda-meta/frozen`); a pip constraints file pins every version; and the files stay writable by the `lsst` group. The lock is therefore a guard against accidents, not a barrier: AGENTS.md forbids every install. mamba ignores the conda lock, so it must never be used on this environment. A change means a rebuild, by Claude or the user.

**Name:** `conda activate RAILConda` opens this environment. Scripts use the full path through `ENV.sh` (`$PYTHON`).

**Records:**
- lock files: `environments/railconda/`;
- full provenance (build logs, library checks, the stage scripts and every compute-test output): `$RAILENV/etc/railconda/`;
- specs with checksums: `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/Conda/specs/20261030-085210/RAILConda`.

## Run-time rules

`ENV.sh` applies all of these. They come from the build and its compute-node tests.

1. **CPU MPI only.** `module load cpu`, or `MPICH_GPU_SUPPORT_ENABLED=0`. With the login default of 1, MPI_Init aborts: "GPU_SUPPORT_ENABLED is requested, but GTL library is not linked".
2. **libfabric.** `libfabric.so.1`, which Cray MPI needs, is not in the system library cache. It comes from the default `libfabric` module (kept by `module load cpu`), or from `/opt/cray/libfabric/default/lib64` on `LD_LIBRARY_PATH`. Everything else (libmpi, PMI, PALS, cxi) is in the cache, and h5py finds Cray HDF5 through its built-in library path, so no `cray-mpich` or `cray-hdf5-parallel` module is needed at run time.
3. **Serial work: `MPI4PY_RC_INITIALIZE=0`.** Importing RAIL imports pz-rail-tpz, which imports `mpi4py.MPI` and would otherwise call MPI_Init. **MPI steps:** `unset MPI4PY_RC_INITIALIZE` and launch with `srun`. Source `ENV.sh` once in the batch script, before `srun`; `srun` passes that environment to every task. Never source it inside an `srun` task (for example `srun bash -c '. ./ENV.sh && ...'`): that sets `MPI4PY_RC_INITIALIZE=0` again and leaves MPI uninitialised in every rank.
4. **Every command sources `ENV.sh`.** An agent's shell (and every `ssh perlmutter '...'`) is fresh for each command, so start each one with `cd <worktree> && . ./ENV.sh && `.
5. **Never `python -I` or `-E`.** mpi4py then ignores `MPI4PY_RC_INITIALIZE`, and `PYTHONPATH` (which provides `pipeline`) is dropped. Use `-s -P`.
6. **`HDF5_USE_FILE_LOCKING=FALSE`**, because CFS (DVS) has no file locking. Parallel HDF5 writes go to scratch.
7. **`PATH` starts with `$RAILENV/bin`**, because ceci starts each stage as `python3` and rail.projects calls `ceci`. For ceci MPI stages, set the site's `mpi_command` to `env -u MPI4PY_RC_INITIALIZE srun -u -n`.
8. **`PYTHONNOUSERSITE=1`.** Caches (`$PZDC_ROOT/cache`) and temporary files (`TMPDIR=$PZDC_ROOT/tmp`) stay inside the project folder, and `PYTHONDONTWRITEBYTECODE=1` keeps bytecode out of the sources and the environment. Nothing is written outside `/pscratch/sd/y/yhzhang/DESC-PZDC` and `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC`.

## Slurm

- Account `m1727`, constraint `cpu`. Always give `--qos` and `--time`.
  - `debug`: at most 5 submitted and 2 running jobs, 30 minutes, 8 nodes. Arrays larger than 5 are rejected.
  - `regular`: up to 48 hours.
  - `shared`: part of a node; set `--cpus-per-task` and `--mem`, at most about 1.9 GB per CPU (4 CPUs: `--mem=7G`).
- Export `OMP_NUM_THREADS` and `LOKY_MAX_CPU_COUNT` equal to the job's CPUs: flexcode wraps its boosters in a joblib pool that otherwise starts one process per visible CPU (256 on a node). `ENV.sh` defaults `LOKY_MAX_CPU_COUNT` to `SLURM_CPUS_PER_TASK`, or 8.
- Throttle arrays (`%8`). NERSC counts concurrent jobs that read software from CFS as one job of about 10 nodes.
- The first RAIL import on a fresh node takes 1 to 3 minutes, because CFS is cold. Later imports take about 10 seconds.
- Template: `scripts/template.sh`.

## Validation of 30 October 2026

- **Login node:**
  - all 11 `rail.*` packages import strictly;
  - somoclu trains a small SOM;
  - h5py and PyTables read each other's files;
  - pz_data_challenge's metrics and scoring import.
- **Compute nodes:**
  - MPI over 2 nodes (8 ranks);
  - a collective parallel-HDF5 write by 4 ranks on 2 nodes, read back exactly, with one libmpi loaded;
  - the same without the `cray-mpich` and `cray-hdf5-parallel` modules;
  - strict RAIL imports on 4 ranks;
  - a serial task with `MPI4PY_RC_INITIALIZE=0` leaves MPI uninitialised;
  - a single task without `srun` initialises MPI;
  - the GPU setting aborts as expected.
