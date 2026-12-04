#!/bin/bash
#SBATCH --job-name=fft_exp131_plots
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
ROOT=/public/home/zhangkewei/zr
export PYTHONDONTWRITEBYTECODE=1
cd "$ROOT"
exec /public/software/apps/anaconda3/2023.09/bin/python "$ROOT/experiments/EXP-131/scripts/plot_official_full.py" --run "$1" --out "$2" --font "$3"
