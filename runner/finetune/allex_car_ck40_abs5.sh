#!/bin/bash
#SBATCH --job-name "car_catch"
#SBATCH --output=slurm-logs/human_data/%A_%a-finetune_car_catch.out
#SBATCH --error=slurm-logs/human_data/%A_%a-finetune_car_catch.err
#SBATCH --partition=rlwrld-gpu
#SBATCH --exclude=rlwrld-gpu-st-p5en-48xl-[1-2]
#SBATCH --gpus-per-node=2
#SBATCH --nodes=1

# Activate the virtual environment
source /fsx/rlwrld/sejune/gr00t-n16/.venv/bin/activate

# Check GPUs
nvidia-smi
echo "Number of CPUs: $(nproc)"
export NUM_GPUS=2

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

# Dataset path
BASE_MODEL_PATH=nvidia/GR00T-N1.6-3B

BASE_PATH=/fsx/rlwrld/sejune/gr00t-n16

DATASET_PATH=/fsx/ns1/datasets/car_catch/260211_refined_scaled_15fps/sim_render_retargeted_offset_kinematic_delay12/lerobot
DROP_PROB=0.3
OUTPUT_DIR=${BASE_PATH}/finetune_checkpoints/car_catch_aug/15fps_kin_delay12_${DROP_PROB}_${SLURM_JOB_ID}


# Dataset path (modify this to your dataset)

##NOTE(SJ): Changed from allex_egostereo_ck40_config_absolute.py to unified_allex_config.py
## and from NEW_EMBODIMENT to ALLEX_HUMAN so all ALLEX data shares the same
## embodiment slot for cross-dataset transfer.
MODALITY_CONFIG=/fsx/rlwrld/sejune/gr00t-n16/configs/allex_egostereo_ck40_config_absolute.py


# Run finetuning
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
echo "Using MASTER_PORT=$MASTER_PORT"

# Run finetuning
uv run torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT gr00t/experiment/launch_finetune.py \
    --base-model-path $BASE_MODEL_PATH \
    --dataset-path $DATASET_PATH \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path $MODALITY_CONFIG \
    --num-gpus $NUM_GPUS \
    --output-dir $OUTPUT_DIR \
    --global-batch-size 128 \
    --learning-rate 1e-4 \
    --max-steps 30000 \
    --save-steps 10000 \
    --save-total-limit 3 \
    --dataloader-num-workers 8 \
    --use-wandb \
    --color-jitter-params brightness 0.2 contrast 0.2 saturation 0.2 hue 0.1 \
    --wandb-project "car_catch" \
    --experiment-name "15fps_kin_delay12_${DROP_PROB}" \
    --state_dropout_prob ${DROP_PROB}