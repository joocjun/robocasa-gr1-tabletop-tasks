#!/bin/bash
#SBATCH --job-name "gr1_tabletop N1.6 from_pretrain"
#SBATCH --output=slurm-logs/finetune_gr1_tabletop_from_pretrain/%A_%a-gr1_tabletop_N1.6_from_pretrain.out
#SBATCH --error=slurm-logs/finetune_gr1_tabletop_from_pretrain/%A_%a-gr1_tabletop_N1.6_from_pretrain.err
#SBATCH --partition=h100,sejune
#SBATCH --exclude=worker-node1001
#SBATCH --gpus-per-node=8
#SBATCH --array=0-5
#SBATCH --nodes=1

: '
# Short name: egodex_and_vitra_allex
sbatch runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_dataset.yaml \
    --base-path /rlwrld1/home/sejune/gr00t-n16 \
    --dataset-path /workspace/project/heeseung_datasets/gr1_mg_gr00t_2400 \
    --venv-path /rlwrld1/home/sejune/gr00t-n16/.venv

# Short name: egodex_and_vitra_gr1
sbatch runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_gr1_dataset.yaml \
    --base-path /rlwrld1/home/sejune/gr00t-n16 \
    --dataset-path /workspace/project/heeseung_datasets/gr1_mg_gr00t_2400 \
    --venv-path /rlwrld1/home/sejune/gr00t-n16/.venv

# Short name: vitra_allex_and_gr1
sbatch runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAvitra_allex_and_gr1_dataset.yaml \
    --base-path /rlwrld1/home/sejune/gr00t-n16 \
    --dataset-path /workspace/project/heeseung_datasets/gr1_mg_gr00t_2400 \
    --venv-path /rlwrld1/home/sejune/gr00t-n16/.venv
'

# Check GPUs
nvidia-smi
echo "Number of CPUs: $(nproc)"
NUM_GPUS=${SLURM_GPUS_PER_NODE}
echo "Number of GPUs: $NUM_GPUS"

export MKL_NUM_THREADS=8
export OMP_NUM_THREADS=8

# Parse command line arguments
PRETRAIN_MODEL_PATH=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --pretrain-model-path)
      PRETRAIN_MODEL_PATH="$2"
      shift; shift
      ;;
    --base-path)
      BASE_PATH="$2"
      shift; shift
      ;;
    --dataset-path)
      DATASET_PATH="$2"
      shift; shift
      ;;
    --venv-path)
      VENV_PATH="$2"
      shift; shift
      ;;
    *)
      echo "Unknown argument: $1"
      shift
      ;;
  esac
done

# Validate pretrain model path
if [ -z "$PRETRAIN_MODEL_PATH" ]; then
    echo "Error: --pretrain-model-path is required"
    exit 1
fi
if [ ! -d "$PRETRAIN_MODEL_PATH" ]; then
    echo "Error: Pretrain model path does not exist: $PRETRAIN_MODEL_PATH"
    exit 1
fi

# Resolve pretrain checkpoint: find latest checkpoint inside the pretrain model dir
if [ -f "${PRETRAIN_MODEL_PATH}/latest" ]; then
    CKPT_NAME=$(cat "${PRETRAIN_MODEL_PATH}/latest" | tr -d '[:space:]')
    BASE_MODEL_PATH="${PRETRAIN_MODEL_PATH}/${CKPT_NAME}"
    echo "Resolved checkpoint from 'latest' file: $BASE_MODEL_PATH"
else
    BASE_MODEL_PATH=$(find "${PRETRAIN_MODEL_PATH}" -type d -name 'checkpoint-*' 2>/dev/null | sort -t'-' -k2 -n | tail -1)
    echo "Resolved checkpoint by largest step: $BASE_MODEL_PATH"
fi

if [ -z "$BASE_MODEL_PATH" ] || [ ! -d "$BASE_MODEL_PATH" ]; then
    echo "Error: Could not find a valid checkpoint inside $PRETRAIN_MODEL_PATH"
    exit 1
fi
echo "Using pretrain checkpoint: $BASE_MODEL_PATH"

# Extract pretrain short name from dir name: parse DATA{short_name}_dataset.yaml pattern
PRETRAIN_DIR_NAME=$(basename "$PRETRAIN_MODEL_PATH")
PRETRAIN_SHORT_NAME=$(echo "$PRETRAIN_DIR_NAME" | sed 's/.*_DATA\(.*\)_dataset\.yaml/\1/')
if [ -z "$PRETRAIN_SHORT_NAME" ] || [ "$PRETRAIN_SHORT_NAME" = "$PRETRAIN_DIR_NAME" ]; then
    # Fallback: use the full dir name
    PRETRAIN_SHORT_NAME="$PRETRAIN_DIR_NAME"
fi
echo "Pretrain short name: $PRETRAIN_SHORT_NAME"

if [ -z "$BASE_PATH" ]; then
    BASE_PATH=$(pwd)
    echo "BASE_PATH not set, defaulting to current directory: $BASE_PATH"
fi

# Activate the virtual environment
if [ -z "$VENV_PATH" ]; then
    VENV_PATH=${BASE_PATH}/.venv
fi
if [ -f "$VENV_PATH/bin/activate" ]; then
    source $VENV_PATH/bin/activate
else
    echo "Warning: Virtual environment not found at $VENV_PATH"
fi

# Dataset path
if [ -z "$DATASET_PATH" ]; then
    DATASET_PATH=/workspace/project/heeseung_datasets/gr1_mg_gr00t_2400
    echo "DATASET_PATH not set, defaulting to: $DATASET_PATH"
fi

## Training Configs
GLOBAL_BATCH_SIZE=384
GRADIENT_ACCUMULATION_STEPS=4
LEARNING_RATE=3e-5
MAX_STEPS=60000
SAVE_STEPS=10000
SAVE_TOTAL_LIMIT=5
DATALOADER_NUM_WORKERS=8
TUNE_VISUAL=true
TUNE_VISUAL_FLAG=""

OVERRIDE_PRETRAINING_STATISTICS=false
OVERRIDE_PRETRAINING_STATISTICS_FLAG=""

SLURM_ARRAY_ID=${SLURM_ARRAY_TASK_ID}

# 6 ablation variants (no random diffusion)
# Idx 0 (orig 0): GR1, tune_visual=yes, override_stats=no,  LR=3e-5
# Idx 1 (orig 1): GR1, tune_visual=no,  override_stats=no,  LR=3e-5
# Idx 2 (orig 3): GR1, tune_visual=yes, override_stats=yes, LR=3e-5
# Idx 3 (orig 4): NEW_EMBODIMENT, tune_visual=yes, override_stats=no, LR=1e-4
# Idx 4 (orig 6): NEW_EMBODIMENT, tune_visual=yes, override_stats=no, LR=3e-5
# Idx 5 (orig 7): GR1, tune_visual=yes, override_stats=no,  LR=1e-4

if [ $SLURM_ARRAY_ID -eq 0 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    LEARNING_RATE=3e-5
elif [ $SLURM_ARRAY_ID -eq 1 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=false
    OVERRIDE_PRETRAINING_STATISTICS=false
    LEARNING_RATE=3e-5
elif [ $SLURM_ARRAY_ID -eq 2 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=true
    LEARNING_RATE=3e-5
elif [ $SLURM_ARRAY_ID -eq 3 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    LEARNING_RATE=1e-4
elif [ $SLURM_ARRAY_ID -eq 4 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    LEARNING_RATE=3e-5
elif [ $SLURM_ARRAY_ID -eq 5 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    LEARNING_RATE=1e-4
fi

if [ "$TUNE_VISUAL" = true ]; then
    TUNE_VISUAL_FLAG="--tune-visual"
fi

if [ "$OVERRIDE_PRETRAINING_STATISTICS" = true ]; then
    OVERRIDE_PRETRAINING_STATISTICS_FLAG="--override-pretraining-statistics"
fi

## Experiment naming
BASE_MODEL_NAME=$(basename "$BASE_MODEL_PATH")
TRUE_BATCH_SIZE=$((GLOBAL_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
EXPERIMENT_NAME=${BASE_MODEL_NAME}_BS${TRUE_BATCH_SIZE}_LR${LEARNING_RATE}_MAX${MAX_STEPS}_RDfalse_TV${TUNE_VISUAL}_ET${EMBODIMENT_TAG}_OP${OVERRIDE_PRETRAINING_STATISTICS}
OUTPUT_DIR=${BASE_PATH}/finetune_from_pretrain_checkpoints/gr1_tabletop/${PRETRAIN_SHORT_NAME}/${EXPERIMENT_NAME}/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}

MASTER_PORT=$((29500 + SLURM_ARRAY_TASK_ID))
echo "Using MASTER_PORT=$MASTER_PORT"

echo "=== Dry-run summary ==="
echo "BASE_MODEL_PATH: $BASE_MODEL_PATH"
echo "PRETRAIN_SHORT_NAME: $PRETRAIN_SHORT_NAME"
echo "DATASET_PATH: $DATASET_PATH"
echo "EXPERIMENT_NAME: $EXPERIMENT_NAME"
echo "OUTPUT_DIR: $OUTPUT_DIR"
echo "EMBODIMENT_TAG: $EMBODIMENT_TAG"
echo "LEARNING_RATE: $LEARNING_RATE"
echo "TUNE_VISUAL: $TUNE_VISUAL"
echo "OVERRIDE_PRETRAINING_STATISTICS: $OVERRIDE_PRETRAINING_STATISTICS"
echo "======================="

# Run finetuning
uv run torchrun --nproc_per_node=$NUM_GPUS --rdzv_endpoint=localhost:$MASTER_PORT gr00t/experiment/launch_finetune.py \
    --base-model-path $BASE_MODEL_PATH \
    --dataset-path $DATASET_PATH \
    --embodiment-tag $EMBODIMENT_TAG \
    --modality-config-path $MODALITY_CONFIG \
    --num-gpus $NUM_GPUS \
    --output-dir $OUTPUT_DIR \
    --global-batch-size $GLOBAL_BATCH_SIZE \
    --gradient-accumulation-steps $GRADIENT_ACCUMULATION_STEPS \
    --learning-rate $LEARNING_RATE \
    --max-steps $MAX_STEPS \
    --save-steps $SAVE_STEPS \
    --save-total-limit $SAVE_TOTAL_LIMIT \
    --dataloader-num-workers $DATALOADER_NUM_WORKERS \
    --use-wandb \
    --wandb-project "finetune-gr00t-n1d6-gr1-tabletop" \
    --experiment-name ${EXPERIMENT_NAME}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID} \
    --color-jitter-params brightness 0.2 contrast 0.2 saturation 0.2 hue 0.1 \
    $OVERRIDE_PRETRAINING_STATISTICS_FLAG \
    $TUNE_VISUAL_FLAG

## Launch evaluation for all checkpoints
RET_CODE=$?
REPEATS=1

RESULT_BASE_DIR="${BASE_PATH}/examples/robocasa-gr1-tabletop-tasks/results/${PRETRAIN_SHORT_NAME}"

if [ $RET_CODE -eq 0 ]; then
    echo "Finetuning finished successfully."

    CHECKPOINTS=$(find ${OUTPUT_DIR} -maxdepth 2 -type d -name 'checkpoint-*' 2>/dev/null | sort -V)

    if [ -n "$CHECKPOINTS" ]; then
        echo "Found checkpoints:"
        echo "$CHECKPOINTS"

        for CHECKPOINT in $CHECKPOINTS; do
            echo "Launching evaluation for: $CHECKPOINT"
            for i in $(seq 1 $REPEATS); do
                bash examples/robocasa-gr1-tabletop-tasks/launch_eval.sh \
                    --checkpoint "$CHECKPOINT" \
                    --base-path "$BASE_PATH" \
                    --venv-path "$VENV_PATH" \
                    --result-base-dir "$RESULT_BASE_DIR"
            done
        done
    else
        echo "No checkpoint found in $OUTPUT_DIR"
    fi
else
    echo "Finetuning failed with error code $RET_CODE"
    exit $RET_CODE
fi
