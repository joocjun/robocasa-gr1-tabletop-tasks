#!/bin/bash
#SBATCH --job-name "gr1_tabletop N1.6 from_pretrain"
#SBATCH --output=slurm-logs/finetune_gr1_tabletop_from_pretrain/%A_%a-gr1_tabletop_N1.6_from_pretrain.out
#SBATCH --error=slurm-logs/finetune_gr1_tabletop_from_pretrain/%A_%a-gr1_tabletop_N1.6_from_pretrain.err
#SBATCH --partition=rlwrld-gpu
#SBATCH --gpus-per-node=8
#SBATCH --exclude=rlwrld-gpu-st-p5en-48xl-[1,2]
#SBATCH --array=6
#SBATCH --nodes=1

: '
### For AWS ###
# Short name: egodex_and_vitra_allex
sbatch --partition=rlwrld-gpu -x rlwrld-gpu-st-p5en-48xl-[1,2,3] --gpus-per-node=8 runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS1024_LR1e-4_MAX80000_RDtrue_TVfalse_DATAbsz1024_egodex_and_vitra_gr1_dataset.yaml/16865_/GR00T-N1.6-3B_BS1024_LR1e-4_MAX80000_RDtrue_TVfalse_DATAbsz1024_egodex_and_vitra_gr1_dataset.yaml_16865_ \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

sbatch --partition=rlwrld-gpu -x rlwrld-gpu-st-p5en-48xl-[1,2,3] --gpus-per-node=4 runner/pretrain/resume_pretrain.sh "/fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS1024_LR1e-4_MAX160000_RDtrue_TVfalse_DATAbsz1024_egodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml/11811_/GR00T-N1.6-3B_BS1024_LR1e-4_MAX160000_RDtrue_TVfalse_DATAbsz1024_egodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml_11811_" runner/pretrain/configs/bsz1024_egodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml

# Short name: egodex_and_vitra_allex
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

# Short name: egodex_and_vitra_allexrel
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_allexrel_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

# Short name: egodex_and_vitra_gr1
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_gr1_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

# Short name: vitra_allex_and_gr1
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAvitra_allex_and_gr1_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

# Short name: vitra_allexrel_and_gr1
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAvitra_allexrel_and_gr1_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

# Short name: egodex_allex_and_gr1
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_allex_and_gr1_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

# Short name: egodex_allexabs_and_gr1
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_allexabs_and_gr1_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

# Short name: egodex_and_vitra_allex_and_gr1_and_tabletop
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

# Short name: egodex_and_vitra_allex_and_gr1
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_and_gr1_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

# Short name: egodex_and_vitra_allexabs_and_gr1_and_tabletop
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allexabs_and_gr1_and_tabletop_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

# Short name: egodex_and_vitra_allexabs_and_gr1
sbatch --partition=rlwrld-gpu runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path /fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allexabs_and_gr1_dataset.yaml \
    --base-path /fsx/rlwrld/sejune/gr00t-n16 \
    --dataset-path /fsx/ns1/datasets/gr1_mg_gr00t_2400 \
    --venv-path /fsx/rlwrld/sejune/gr00t-n16/.venv 

### For on-prem ###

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
AUTO_EVAL=true
EXTRA_TAG=""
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
    --no-auto-eval)
      AUTO_EVAL=false
      shift
      ;;
    --tag)
      EXTRA_TAG="_$2"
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

##NOTE(SJ): All variants now use GR1 embodiment tag via unified_gr1_config.py.
## Previously idx 3,4 used NEW_EMBODIMENT — changed to GR1 since all GR1 data
## should share the same embodiment slot for cross-dataset transfer.
# Idx 0: GR1, tune_visual=yes, override_stats=no,  LR=3e-5
# Idx 1: GR1, tune_visual=no,  override_stats=no,  LR=3e-5
# Idx 2: GR1, tune_visual=yes, override_stats=yes, LR=3e-5
# Idx 3: GR1, tune_visual=yes, override_stats=no,  LR=1e-4
# Idx 4: GR1, tune_visual=yes, override_stats=no,  LR=3e-5
# Idx 5: GR1, tune_visual=yes, override_stats=no,  LR=1e-4
# Idx 6: GR1, tune_visual=yes, override_stats=yes, LR=1e-4
# Idx 7: GR1, tune_visual=yes, override_stats=yes, LR=1e-4, BS=1024/GA=1 (match pretrain)

if [ $SLURM_ARRAY_ID -eq 0 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/unified_gr1_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    LEARNING_RATE=3e-5
elif [ $SLURM_ARRAY_ID -eq 1 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/unified_gr1_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=false
    OVERRIDE_PRETRAINING_STATISTICS=false
    LEARNING_RATE=3e-5
elif [ $SLURM_ARRAY_ID -eq 2 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/unified_gr1_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=true
    LEARNING_RATE=3e-5
elif [ $SLURM_ARRAY_ID -eq 3 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/unified_gr1_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    LEARNING_RATE=1e-4
elif [ $SLURM_ARRAY_ID -eq 4 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/unified_gr1_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    LEARNING_RATE=3e-5
elif [ $SLURM_ARRAY_ID -eq 5 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/unified_gr1_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    LEARNING_RATE=1e-4
elif [ $SLURM_ARRAY_ID -eq 6 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/unified_gr1_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=true
    LEARNING_RATE=1e-4
elif [ $SLURM_ARRAY_ID -eq 7 ]; then
    MODALITY_CONFIG=${BASE_PATH}/configs/unified_gr1_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=true
    LEARNING_RATE=1e-4
    GLOBAL_BATCH_SIZE=1024
    GRADIENT_ACCUMULATION_STEPS=1
fi

if [ "$TUNE_VISUAL" = true ]; then
    TUNE_VISUAL_FLAG="--tune-visual"
fi

if [ "$OVERRIDE_PRETRAINING_STATISTICS" = true ]; then
    OVERRIDE_PRETRAINING_STATISTICS_FLAG="--override-pretraining-statistics"
fi

## Experiment naming
# Extract pretrain hyperparams from pretrain dir name
# Format: GR00T-N1.6-3B_BS{bs}_LR{lr}_MAX{max}_RD{rd}_TV{tv}_DATA{data}_dataset.yaml
PRETRAIN_BS=$(echo "$PRETRAIN_DIR_NAME" | sed 's/.*_BS\([^_]*\)_.*/\1/')
PRETRAIN_LR=$(echo "$PRETRAIN_DIR_NAME" | sed 's/.*_LR\([^_]*\)_.*/\1/')
PRETRAIN_MAX=$(echo "$PRETRAIN_DIR_NAME" | sed 's/.*_MAX\([^_]*\)_.*/\1/')

TRUE_BATCH_SIZE=$((GLOBAL_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
PRETRAIN_TAG="PT[${PRETRAIN_SHORT_NAME}_BS${PRETRAIN_BS}_LR${PRETRAIN_LR}_MAX${PRETRAIN_MAX}]"
FINETUNE_TAG="FT[BS${TRUE_BATCH_SIZE}_LR${LEARNING_RATE}_MAX${MAX_STEPS}_TV${TUNE_VISUAL}_ET${EMBODIMENT_TAG}_OP${OVERRIDE_PRETRAINING_STATISTICS}${EXTRA_TAG}]"
EXPERIMENT_NAME="${PRETRAIN_TAG}__${FINETUNE_TAG}"
OUTPUT_DIR=${BASE_PATH}/finetune_from_pretrain_checkpoints/gr1_tabletop/${EXPERIMENT_NAME}/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}

MASTER_PORT=$((29500 + SLURM_ARRAY_TASK_ID))
echo "Using MASTER_PORT=$MASTER_PORT"

echo "=== Dry-run summary ==="
echo "BASE_MODEL_PATH: $BASE_MODEL_PATH"
echo "PRETRAIN_TAG: $PRETRAIN_TAG"
echo "FINETUNE_TAG: $FINETUNE_TAG"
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

if [ $RET_CODE -ne 0 ]; then
    echo "Finetuning failed with error code $RET_CODE"
    exit $RET_CODE
fi

echo "Finetuning finished successfully."

if [ "$AUTO_EVAL" = false ]; then
    echo "Auto-eval disabled (--no-auto-eval). Skipping evaluation."
    exit 0
fi

REPEATS=1
RESULT_BASE_DIR="${BASE_PATH}/examples/robocasa-gr1-tabletop-tasks/results"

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
