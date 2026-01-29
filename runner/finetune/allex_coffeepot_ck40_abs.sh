#!/bin/bash
#SBATCH --job-name "RLWRLD allex_coffeepot_ck40_abs"
#SBATCH --output=slurm-logs/%A_%a-finetune_allex_coffeepot_ck40_abs.out
#SBATCH --error=slurm-logs/%A_%a-finetune_allex_coffeepot_ck40_abs.err
#SBATCH --partition=h100,sejune
#SBATCH --exclude=worker-node1001
#SBATCH --gpus-per-node=2
#SBATCH --nodes=1

# Activate the virtual environment
source /rlwrld1/home/sejune/gr00t-n16/.venv/bin/activate

# Check GPUs
nvidia-smi
echo "Number of CPUs: $(nproc)"

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

# Dataset path
DATASET_PATH=/workspace/project/datasets/real_allex/20251231_113115_aws_coffeepot_new_lerobot

# Modality config path
MODALITY_CONFIG=/rlwrld1/home/sejune/gr00t-n16/configs/allex_egostereo_ck40_config_absolute.py

# Output directory
OUTPUT_DIR=/rlwrld1/home/sejune/gr00t-n16/checkpoints/allex_coffeepot_ck40_abs
NUM_GPUS=2

# Run finetuning
uv run torchrun --nproc_per_node=$NUM_GPUS gr00t/experiment/launch_finetune.py \
    --base-model-path nvidia/GR00T-N1.6-3B \
    --dataset-path $DATASET_PATH \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path $MODALITY_CONFIG \
    --num-gpus $NUM_GPUS \
    --output-dir $OUTPUT_DIR \
    --global-batch-size 128 \
    --learning-rate 1e-4 \
    --max-steps 30000 \
    --save-steps 10000 \
    --save-total-limit 5 \
    --dataloader-num-workers 8 \
    --use-wandb \
    --color-jitter-params brightness 0.2 contrast 0.2 saturation 0.2 hue 0.1
