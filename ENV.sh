# DESC-PZDC run-time environment. SOURCE this file from a checkout (". ./ENV.sh"); never execute it.
# It selects the one conda environment (RAILConda on CFS: Python 3.13, RAIL 2.x, Cray mpi4py and
# parallel h5py), applies the Cray run-time rules found when that environment was built
# (documents/COMPUTING.md), puts caches on scratch and exports the project paths.

if ! (return 0 2>/dev/null); then
    echo "ENV.sh: source this file ('. ./ENV.sh'); do not execute it" >&2
    exit 1
fi

# Project paths
PZDC_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"                 # this checkout or card worktree
export PZDC_CODE
export PZDC_ROOT="/pscratch/sd/y/yhzhang/DESC-PZDC"                             # development/, submission/, evaluation/, cards/, logs/
export PZDC_EVALUATION="${PZDC_ROOT}/evaluation"                                # pinned evaluator at 80a8d45; never edit
export PZDC_SUBMISSION="${PZDC_ROOT}/submission"                                # entries' three-file sets
export PZDC_LOGS="${PZDC_ROOT}/logs"                                            # Slurm output
export PZDC_PRODUCTS="/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC"   # CFS; v1's upper-case folders are read-only
export PZDC_OUTPUT="${PZDC_PRODUCTS}/output"                                    # new runs: data/, records/, figures/, staging/
export PZDC_PUBLIC="${PZDC_PRODUCTS}/INPUT/PUBLIC/20261027"                     # SHA-verified public snapshot; read-only
export PZDC_ACCOUNT="m1727"

# Write boundary: everything this file sends anywhere stays inside the project folder ($PZDC_ROOT)
# or the products folder on CFS ($PZDC_PRODUCTS); see AGENTS.md section 4
export PZDC_CACHE="${PZDC_ROOT}/cache"
export PZDC_TMP="${PZDC_ROOT}/tmp"
export XDG_CACHE_HOME="${PZDC_CACHE}"
export MPLCONFIGDIR="${PZDC_CACHE}/matplotlib"
export PIP_CACHE_DIR="${PZDC_CACHE}/pip"
export ASTROPY_CACHE_DIR="${PZDC_CACHE}/astropy"
export NUMBA_CACHE_DIR="${PZDC_CACHE}/numba"
export TMPDIR="${PZDC_TMP}"            # Python tempfile, pytest tmp_path, pip builds
export PYTHONDONTWRITEBYTECODE=1       # no __pycache__ next to sources or inside the environment
mkdir -p "${MPLCONFIGDIR}" "${PIP_CACHE_DIR}" "${ASTROPY_CACHE_DIR}" "${NUMBA_CACHE_DIR}" "${PZDC_TMP}" "${PZDC_LOGS}"

# The one environment: RAILConda on CFS, locked (pip and conda refuse ordinary changes; documents/COMPUTING.md)
export RAILENV="/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/Conda/envs/RAILConda"
export PYTHON="${RAILENV}/bin/python"

# Cray run-time rules
if type module >/dev/null 2>&1; then
    module load cpu >/dev/null 2>&1 || echo "ENV.sh: 'module load cpu' failed" >&2
fi
export MPICH_GPU_SUPPORT_ENABLED=0     # CPU-built MPI: a value of 1 aborts MPI_Init (GTL library not linked)
case ":${LD_LIBRARY_PATH:-}:" in
    *:/opt/cray/libfabric/*) ;;         # the default libfabric module is loaded
    *) export LD_LIBRARY_PATH="/opt/cray/libfabric/default/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
esac
export MPI4PY_RC_INITIALIZE=0          # serial default: importing RAIL imports mpi4py.MPI; unset it for srun MPI steps
export PYTHONNOUSERSITE=1
export HDF5_USE_FILE_LOCKING=FALSE     # DVS (CFS) has no file locking
case "${PATH:-}" in
    "${RAILENV}/bin" | "${RAILENV}/bin:"*) ;;
    *) export PATH="${RAILENV}/bin${PATH:+:${PATH}}" ;;    # first: ceci starts stages as 'python3'
esac

# PYTHONPATH: this checkout first, and no other DESC-PZDC checkout (pipeline is not installed in the env)
_pzdc_path="${PZDC_CODE}"
_pzdc_rest="${PYTHONPATH:-}"
while [ -n "${_pzdc_rest}" ]; do
    _pzdc_item="${_pzdc_rest%%:*}"
    case "${_pzdc_rest}" in *:*) _pzdc_rest="${_pzdc_rest#*:}" ;; *) _pzdc_rest="" ;; esac
    case "${_pzdc_item}" in
        "" | "${PZDC_ROOT}" | "${PZDC_ROOT}"/*) ;;
        *) _pzdc_path="${_pzdc_path}:${_pzdc_item}" ;;
    esac
done
export PYTHONPATH="${_pzdc_path}"
unset _pzdc_path _pzdc_rest _pzdc_item

export MPLBACKEND="Agg"
export LOKY_MAX_CPU_COUNT="${SLURM_CPUS_PER_TASK:-8}"   # flexcode/joblib: one worker per visible CPU otherwise
export JAX_PLATFORMS="cpu"
# Version guard: fail loudly on a wrong or changed environment
"${PYTHON}" -s -P - "${RAILENV}" <<'EOF' || { echo "ENV.sh: environment check failed; see documents/COMPUTING.md" >&2; return 1; }
import importlib.metadata as metadata
import os
import sys

environment = os.path.realpath(sys.argv[1])
problems = []
if os.path.realpath(sys.prefix) != environment:
    problems.append(f"python prefix {sys.prefix} is not {environment}")
if sys.version_info < (3, 13):
    problems.append(f"Python {sys.version.split()[0]} is older than 3.13")
expected = {"mpi4py": "4.1.2", "h5py": "3.16.0"}
for name, version in expected.items():
    try:
        found = metadata.version(name)
    except metadata.PackageNotFoundError:
        found = None
    if found != version:
        problems.append(f"{name} {found} is not the Cray build {version}")
try:
    rail = int(metadata.version("pz-rail-base").split(".")[0])
except metadata.PackageNotFoundError:
    rail = 0
if rail < 2:
    problems.append("pz-rail-base 2.x is missing")
if not os.path.exists(os.path.join(environment, "conda-meta", "frozen")):
    problems.append("the environment is no longer locked (conda-meta/frozen is missing)")
for problem in problems:
    print(f"ENV.sh: {problem}", file=sys.stderr)
raise SystemExit(1 if problems else 0)
EOF
