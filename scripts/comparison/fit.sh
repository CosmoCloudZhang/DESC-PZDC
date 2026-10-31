#!/bin/bash
#SBATCH --account=m1727
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --array=0-15%8
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=pzdc_comparison_fit
#SBATCH --output=/pscratch/sd/y/yhzhang/DESC-PZDC/logs/%x_%A_%a.out
# Slurm template. Copy it to scripts/<stage>/<name>.sh, then edit the job name, QOS, time and command.
# Commit first, then submit from the worktree root, so that ENV.sh and pipeline come from it:
#     sbatch scripts/<stage>/<name>.sh
# Always set --qos and --time: without --qos the job lands in debug (at most 5 submitted jobs,
# 30 minutes), which rejects arrays larger than 5. Throttle arrays, e.g. --array=0-99%8.
# A serial array on part of a node: --qos=shared --cpus-per-task=<n> --mem=<x>G.

cd "${SLURM_SUBMIT_DIR}" || exit 1
. ./ENV.sh || exit 1
run="${1:?usage: sbatch <script> <run>}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" LOKY_MAX_CPU_COUNT="${SLURM_CPUS_PER_TASK:-8}"   # set --cpus-per-task, or the CPUs used
echo "job ${SLURM_JOB_ID:-} on $(hostname) | code ${PZDC_CODE} | commit $(git -C "${PZDC_CODE}" describe --always --dirty --abbrev=12)"

# Serial task (MPI4PY_RC_INITIALIZE=0 from ENV.sh). The template's own command checks the
# environment on the compute node; replace it with the stage's command.
"${PYTHON}" -s -P -m pipeline.evaluation.compare fit --run "${run}" --index "${SLURM_ARRAY_TASK_ID}"

# MPI step instead (ENV.sh above already reaches every srun task; never source it inside one):
#     unset MPI4PY_RC_INITIALIZE
#     srun -n <ranks> -c 2 --cpu-bind=cores "${PYTHON}" -s -P -m pipeline.<package>.<module> ...
