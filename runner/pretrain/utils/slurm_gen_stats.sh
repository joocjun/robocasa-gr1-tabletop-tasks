#!/bin/bash
#SBATCH --job-name=gen_stats
#SBATCH --partition=cpu-compute
#SBATCH --cpus-per-task=16
#SBATCH --array=0-5
#SBATCH --output=slurm-logs/gen_stats/%A_%a-gen_stats.out
#SBATCH --error=slurm-logs/gen_stats/%A_%a-gen_stats.err

BASE_DIR=/fsx/rlwrld/sejune/gr00t-n16

DATASET_NAME_LIST=(
    "runner/pretrain/configs/vitra_gr1_dataset.yaml"
    "runner/pretrain/configs/egodex_gr1_dataset.yaml"
    "runner/pretrain/configs/vitra_allex_dataset.yaml"
    "runner/pretrain/configs/egodex_allex_dataset.yaml"
    "runner/pretrain/configs/vitra_allex_relative_dataset.yaml"
    "runner/pretrain/configs/egodex_allex_relative_dataset.yaml"
)

DATASET_NAME=${DATASET_NAME_LIST[$SLURM_ARRAY_TASK_ID]}

# $BASE_DIR/runner/pretrain/utils/generate_stats.sh --force $BASE_DIR/$DATASET_NAME
$BASE_DIR/runner/pretrain/utils/generate_stats.sh $BASE_DIR/$DATASET_NAME

