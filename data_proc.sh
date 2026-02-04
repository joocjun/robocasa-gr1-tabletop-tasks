#!/bin/bash
#SBATCH --job-name=convert_vitra_lerobot
#SBATCH --partition=rlwrld,sejune
#SBATCH --gpus=1
#SBATCH --output=slurm-logs/%A_%a_stdout.log
#SBATCH --error=slurm-logs/%A_%a_stderr.log

# ./runner/pretrain/generate_stats.sh --force /rlwrld1/home/sejune/gr00t-n16/runner/pretrain/vitra_gr1_dataset.yaml
./runner/pretrain/generate_rel_stats.sh --force /rlwrld1/home/sejune/gr00t-n16/runner/pretrain/vitra_gr1_dataset.yaml
# ./runner/pretrain/generate_rel_stats.sh --force /rlwrld1/home/sejune/gr00t-n16/runner/pretrain/egodex_gr1_dataset.yaml