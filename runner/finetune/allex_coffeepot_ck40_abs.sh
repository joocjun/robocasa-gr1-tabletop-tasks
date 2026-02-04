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
NUM_GPUS=2

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

# Dataset path
BASE_MODEL_PATH=nvidia/GR00T-N1.6-3B

BASE_PATH=/rlwrld1/home/sejune/gr00t-n16
OUTPUT_DIR=${BASE_PATH}/finetune_checkpoints/vitra_relative_pretrain${SLURM_JOB_ID}

DATASET_PATH=/workspace/project/datasets/real_allex/20251231_113115_aws_coffeepot_new_lerobot


# Dataset path (modify this to your dataset)

# Modality config path
MODALITY_CONFIG=/rlwrld1/home/sejune/gr00t-n16/configs/allex_egostereo_ck40_config_absolute.py

# Output directory
OUTPUT_DIR=/rlwrld1/home/sejune/gr00t-n16/checkpoints/allex_coffeepot_ck40_abs

# Run finetuning
uv run torchrun --nproc_per_node=$NUM_GPUS gr00t/experiment/launch_finetune.py \
    --base-model-path $BASE_MODEL_PATH \
    --dataset-path $DATASET_PATH \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path $MODALITY_CONFIG \
    --num-gpus $NUM_GPUS \
    --output-dir $OUTPUT_DIR \
    --global-batch-size 128 \
    --learning-rate 1e-4 \
    --max-steps 30000 \
    --save-steps 5000 \
    --save-total-limit 5 \
    --dataloader-num-workers 8 \
    --use-wandb \
    --color-jitter-params brightness 0.2 contrast 0.2 saturation 0.2 hue 0.1
