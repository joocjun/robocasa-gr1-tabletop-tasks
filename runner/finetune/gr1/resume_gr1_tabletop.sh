#!/bin/bash
#SBATCH --job-name "gr1_tabletop N1.6 resume"
#SBATCH --output=slurm-logs/finetune_gr1_tabletop/%A_%a-gr1_tabletop_N1.6_resume.out
#SBATCH --error=slurm-logs/finetune_gr1_tabletop/%A_%a-gr1_tabletop_N1.6_resume.err
#SBATCH --partition=h100
#SBATCH --gpus-per-node=8
#SBATCH --nodes=1

# Resume a died training run from its saved config.yaml.
# The config already contains the correct output_dir, experiment_name, etc.
# The HuggingFace Trainer will auto-detect the latest checkpoint and resume.
#
# NOTE: finetune_gr1_tabletop.sh now auto-resubmits on timeout (exit code != 0),
# passing --resume-output-dir to preserve the output directory across resubmits.
# WandB runs are also automatically resumed via wandb_config.json.
# This script is for manually resuming runs that failed for other reasons
# (e.g., node failures, OOM) or when you want to resume from a specific config.
#
# Usage:
#   sbatch runner/finetune/gr1/resume_gr1_tabletop.sh <path_to_config.yaml> [<path_to_config2.yaml> ...]
#
# Example:
#   sbatch runner/finetune/gr1/resume_gr1_tabletop.sh \
#       /path/to/run1/experiment_cfg/config.yaml \
#       /path/to/run2/experiment_cfg/config.yaml

# Check GPUs
nvidia-smi
echo "Number of CPUs: $(nproc)"
NUM_GPUS=${SLURM_GPUS_PER_NODE}
echo "Number of GPUs: $NUM_GPUS"

export MKL_NUM_THREADS=8
export OMP_NUM_THREADS=8

# Activate the virtual environment
VENV_PATH=/rlwrld1/home/sejune/gr00t-n16/.venv
if [ -f "$VENV_PATH/bin/activate" ]; then
    source $VENV_PATH/bin/activate
fi

BASE_PATH=/rlwrld1/home/sejune/gr00t-n16

CONFIG_PATHS=("$@")
if [ ${#CONFIG_PATHS[@]} -eq 0 ]; then
    echo "ERROR: No config paths provided"
    echo "Usage: sbatch resume_gr1_tabletop.sh <config.yaml> [<config2.yaml> ...]"
    exit 1
fi

# If using SLURM array, pick the config by array index
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    CONFIG_PATH=${CONFIG_PATHS[$SLURM_ARRAY_TASK_ID]}
else
    CONFIG_PATH=${CONFIG_PATHS[0]}
fi

if [ ! -f "$CONFIG_PATH" ]; then
    echo "ERROR: Config file does not exist: $CONFIG_PATH"
    exit 1
fi

echo "Resuming training from config: $CONFIG_PATH"

MASTER_PORT=$((29500 + RANDOM % 1000))
echo "Using MASTER_PORT=$MASTER_PORT"

# Load both modality configs so embodiment tags (GR1, NEW_EMBODIMENT) are registered
# in the global MODALITY_CONFIGS registry (needed by generate_rel_stats).
uv run torchrun --nproc_per_node=$NUM_GPUS --rdzv_endpoint=localhost:$MASTER_PORT \
    gr00t/experiment/launch_train.py \
    --load-config-path $CONFIG_PATH \
    --training.num-gpus $NUM_GPUS \
    --data.modality-config-paths ${BASE_PATH}/configs/gr1_tabletop_config.py ${BASE_PATH}/configs/gr1_tabletop_abs_config.py
