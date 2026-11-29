#!/bin/bash
#SBATCH --nodes=12
#SBATCH --ntasks-per-node=192
#SBATCH --partition=compute
#SBATCH --time=24:00:00
#SBATCH --account=rrg-essick
#SBATCH --job-name=reconnection
#SBATCH --output=reconnection-%j.out
#SBATCH --export=NONE
#SBATCH --no-requeue
# Submit from a fresh run directory, with absolute executable and input paths.
# sbatch trillium.slurm /path/to/athena /path/to/input.athinput [checkpoint.rst]
# This is a direct launcher, not the campaign's monitoring/stop wrapper.
set -euo pipefail
athena=${1:?Supply the executable path}
input=${2:?Supply the input path}
restart=${3:-}
[[ -x "$athena" && -f "$input" ]]
# The site environment script may assume unset shell variables are allowed.
set +u
source /home/jbeattie/.env/athenak_env
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UCX_VFS_ENABLE=n
args=(-i "$input")
if [[ -n "$restart" ]]; then
  [[ -f "$restart" ]]
  args=(-r "$restart")  # Preserve checkpoint parameters and controller state.
fi
# Native final-output deadline, 20 minutes before the 24-hour allocation ends.
# Match this to the allocation if you change --time.
command mpirun --mca io romio321 --mca fs_ufs_lock_algorithm 1 \
  -x LD_VAST_PATHFILE=/scinet/vast/vast-preload-lib/vastpreload.paths \
  -x LD_PRELOAD=/usr/lib64/libvastpreload.so -x UCX_VFS_ENABLE \
  -np "$SLURM_NTASKS" --map-by ppr:192:node --bind-to core \
  "$athena" "${args[@]}" -t 23:40:00
