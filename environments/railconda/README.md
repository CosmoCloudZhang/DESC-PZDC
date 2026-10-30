# RAILConda lock files

Snapshot of the environment built and locked on 30 October 2026 (`documents/COMPUTING.md`). The copies with checksums are in `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/Conda/specs/20261030-085210/RAILConda`.

- `conda-explicit-md5.txt`: `conda list --explicit --md5`, the conda layer.
- `pip-list-freeze.txt`: `pip list --format=freeze`, every distribution.
- `pip-constraints.txt`: the constraints file the locked environment uses (`$RAILENV/pip.conf`).
- `build-info.txt`: the build host, compilers and the Cray builds' versions.

mpi4py 4.1.2 and h5py 3.16.0 are source builds against Cray MPICH 9.1.0 and Cray parallel HDF5 1.14.3.9. They cannot be reproduced from these files alone; the rebuild procedure is in the build record kept with the environment (`$RAILENV/etc/railconda/`).
