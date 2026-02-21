#!/bin/bash
#SBATCH --job-name "gr00t-n16 finetune_human_for_eval"
#SBATCH --output=slurm-logs/%A_%a-finetune_human_for_eval.out
#SBATCH --error=slurm-logs/%A_%a-finetune_human_for_eval.err
#SBATCH --partition=h100,sejune
#SBATCH --exclude=worker-node1001
#SBATCH --gpus-per-node=4
#SBATCH --array=0-1
#SBATCH --nodes=1
NUM_GPUS=4

# Activate the virtual environment
source /rlwrld1/home/sejune/gr00t-n16/.venv/bin/activate

# Check GPUs
nvidia-smi
echo "Number of CPUs: $(nproc)"

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
DATASET_PATH=/fsx/ns1/datasets/v4_cube_box_5cm_left_100_old
TASK_NAME="v4_cube_box_5cm_left_100_old"

# Dataset path

BASE_PATH=/rlwrld1/home/sejune/gr00t-n16

# BASE_MODEL_PATH=/rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/egodex_and_vitra_relative_human_pretrain/170137/checkpoint-120000
BASE_MODEL_PATH=nvidia/GR00T-N1.6-3B
SLURM_ARRAY_ID=${SLURM_ARRAY_TASK_ID}
# Dataset path (modify this to your dataset)


if [ $SLURM_ARRAY_ID -eq 0 ]; then
    MODALITY_CONFIG=/rlwrld1/home/sejune/gr00t-n16/configs/allex_egostereo_ck40_config.py
    SUFFIX="rel"
    EMBODIMENT_TAG="EGODEX"
else
    MODALITY_CONFIG=/rlwrld1/home/sejune/gr00t-n16/configs/allex_egostereo_ck40_config.py
    SUFFIX="rel"
    EMBODIMENT_TAG="NEW_EMBODIMENT"
fi


OUTPUT_DIR=${BASE_PATH}/finetune_checkpoints/groot/${TASK_NAME}/${EMBODIMENT_TAG}/${SUFFIX}



# Run finetuning
uv run torchrun --nproc_per_node=$NUM_GPUS gr00t/experiment/launch_finetune.py \
    --base-model-path $BASE_MODEL_PATH \
    --dataset-path $DATASET_PATH \
    --embodiment-tag $EMBODIMENT_TAG \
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
    --color-jitter-params brightness 0.2 contrast 0.2 saturation 0.2 hue 0.1 \
    --allow-padding


