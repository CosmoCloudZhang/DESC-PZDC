# DESC-PZDC

SOM-based augmentation of photo-z training sets for the LSST-DESC photo-z data challenge (arXiv:2508.20903).

This is the `development` branch of `CosmoCloudZhang/DESC-PZDC`, a fork of [LSSTDESC/pz_data_challenge](https://github.com/LSSTDESC/pz_data_challenge). It holds the research pipeline only and shares no history with the challenge's `main`. Each challenge entry is one line in `config/entries.toml`; the pipeline generates that entry's three files (`tests/test_<name>.py`, `requirements_<name>.txt`, `.github/workflows/submit_<name>.yaml`), which go to the organisers from a `submit/<name>` branch cut from upstream `main`.

## Use (NERSC Perlmutter)

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/development
. ./ENV.sh
"$PYTHON" -s -P -m pytest
```

`ENV.sh` selects the project environment (RAILConda: Python 3.13, RAIL 2.x, Cray mpi4py and parallel h5py), applies its run-time rules, checks its versions and exports the project paths. See `documents/COMPUTING.md`.

## Contents

- `AGENTS.md`: rules for coding agents and for anyone running the pipeline.
- `CURRENT.md`: the current state and next steps.
- `config/`: configuration (TOML), including the entry registry.
- `pipeline/`: the Python package.
- `scripts/`: Slurm launchers.
- `documents/`: computing notes and task cards.
- `environments/`: lock files of the environment.
- `tests/`: tests.
