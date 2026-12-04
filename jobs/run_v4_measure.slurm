#!/bin/bash
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --exclusive
#SBATCH --exclude=a01r4n05

set -euo pipefail
ROOT=/public/home/zhangkewei/zr
export PYTHONDONTWRITEBYTECODE=1

CONFIG="${1:?--config required}"
MODE="${2:?--mode required}"

cleanup_shm() {
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        rm -f /dev/shm/rocfft_v4_rtc_${SLURM_JOB_ID}_* 2>/dev/null || true
    fi
}
trap cleanup_shm EXIT

cd "$ROOT"
srun --exclusive --nodes=1 --ntasks=1 \
    --cpus-per-task="${SLURM_CPUS_PER_TASK:?CPU request missing}" --gres=dcu:1 \
    /public/software/apps/anaconda3/2023.09/bin/python "$ROOT/tools/fft_measurement/run_chunked_v4.py" \
    --config "$CONFIG" --mode "$MODE"
