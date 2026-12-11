#!/bin/bash
#SBATCH --job-name=EXP147-relval
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --exclude=a01r4n05
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/zhangkewei/zr/experiments/EXP-147/runs/EXP-147-stable-release-full-validate-20261211/slurm-%j.out
#SBATCH --error=/public/home/zhangkewei/zr/experiments/EXP-147/runs/EXP-147-stable-release-full-validate-20261211/slurm-%j.err

set -euo pipefail
mkdir -p /public/home/zhangkewei/zr/experiments/EXP-147/runs/EXP-147-stable-release-full-validate-20261211

srun --nodes=1 --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:?CPU request missing}" --gres=dcu:1 \
  /public/software/apps/anaconda3/2023.09/bin/python \
  /public/home/zhangkewei/zr/experiments/EXP-147/scripts/validate_full_release.py \
  --run-dir /public/home/zhangkewei/zr/experiments/EXP-147/runs/EXP-147-stable-release-full-validate-20261211
