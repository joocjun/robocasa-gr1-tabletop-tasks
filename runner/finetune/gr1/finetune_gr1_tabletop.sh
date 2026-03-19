#!/bin/bash
#SBATCH --job-name "gr1_tabletop N1.6 ablation"
#SBATCH --output=slurm-logs/finetune_gr1_tabletop/%A_%a-gr1_tabletop_N1.6_ablation.out
#SBATCH --error=slurm-logs/finetune_gr1_tabletop/%A_%a-gr1_tabletop_N1.6_ablation.err
#SBATCH --partition=rlwrld_h100,rlwrld
#SBATCH --exclude=worker-node1001
#SBATCH --gpus-per-node=4 #8
#SBATCH --array=31 #0-31
#SBATCH --nodes=1
#SBATCH --time=47:00:00

'''
sbatch runner/finetune/gr1/finetune_gr1_tabletop.sh \
    --base-path /rlwrld1/home/sejune/gr00t-n16 \
    --dataset-path /workspace/project/heeseung_datasets/gr1_mg_gr00t_2400 \
    --venv-path /rlwrld1/home/sejune/gr00t-n16/.venv
'''

# Check GPUs
nvidia-smi
echo "Number of CPUs: $(nproc)"
NUM_GPUS=${SLURM_GPUS_PER_NODE}
echo "Number of GPUs: $NUM_GPUS"

export MKL_NUM_THREADS=8
export OMP_NUM_THREADS=8

# Parse command line arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --base-path)
      BASE_PATH="$2"
      shift # past argument
      shift # past value
      ;;
    --dataset-path)
      DATASET_PATH="$2"
      DATASET_PATH_FROM_CLI=1
      shift # past argument
      shift # past value
      ;;
    --venv-path)
      VENV_PATH="$2"
      shift # past argument
      shift # past value
      ;;
    --resume-output-dir)
      RESUME_OUTPUT_DIR="$2"
      shift # past argument
      shift # past value
      ;;
    *)
      # unknowns causes an error or can be ignored/passed through
      # For now, let's ignore or print warning
      echo "Unknown argument: $1"
      shift
      ;;
  esac
done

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
    # Default: all subdirectories under ft_gr1_1000 (each is a lerobot dataset)
    # DATASET_PATH: previous path: /workspace/project/heeseung_datasets/gr1_mg_gr00t_2400
    DATASET_PATH=$(find /rlwrld4/sejune/ft_gr1_1000 -mindepth 1 -maxdepth 1 -type d -not -name '.*' | sort | tr '\n' ' ')
    echo "DATASET_PATH not set, defaulting to: $DATASET_PATH"
fi


BASE_MODEL_PATH=nvidia/GR00T-N1.6-3B

## Training Configs
GLOBAL_BATCH_SIZE=384
GRADIENT_ACCUMULATION_STEPS=4
LEARNING_RATE=1e-4
MAX_STEPS=60000
SAVE_STEPS=10000
SAVE_TOTAL_LIMIT=5
DATALOADER_NUM_WORKERS=8
TUNE_VISUAL=true
TUNE_VISUAL_FLAG=""

RANDOM_DIFFUSION=false
RANDOM_DIFFUSION_FLAG=""

OVERRIDE_PRETRAINING_STATISTICS=true
OVERRIDE_PRETRAINING_STATISTICS_FLAG=""

USE_PERCENTILES=false
USE_PERCENTILES_FLAG=""

ACTION_REP=REL
DATASET_TAG=""
SUBSAMPLE_RATIO=1.0





SLURM_ARRAY_ID=${SLURM_ARRAY_TASK_ID}
# Dataset path (modify this to your dataset)


if [ $SLURM_ARRAY_ID -eq 0 ]; then ## Vanilla
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
elif [ $SLURM_ARRAY_ID -eq 1 ]; then ## Ablation: No visual tuning
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=false
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
elif [ $SLURM_ARRAY_ID -eq 2 ]; then ## Ablation: Random diffusion
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
elif [ $SLURM_ARRAY_ID -eq 3 ]; then ## Ablation: Override pretraining statistics
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=true
    RANDOM_DIFFUSION=false
elif [ $SLURM_ARRAY_ID -eq 4 ]; then ## Ablation: New embodiment
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
elif [ $SLURM_ARRAY_ID -eq 5 ]; then ## Ablation: Random diffusion + higher LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
elif [ $SLURM_ARRAY_ID -eq 6 ]; then ## Ablation: New embodiment + low LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    LEARNING_RATE=3e-5
elif [ $SLURM_ARRAY_ID -eq 7 ]; then ## Ablation: Vanilla + high LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    LEARNING_RATE=1e-4
elif [ $SLURM_ARRAY_ID -eq 8 ]; then ## Ablation: New embodiment + random diffusion
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=3e-5
elif [ $SLURM_ARRAY_ID -eq 9 ]; then ## Ablation: New embodiment + random diffusion + high LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
elif [ $SLURM_ARRAY_ID -eq 10 ]; then ## Ablation: Vanilla + absolute action
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_abs_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    ACTION_REP=ABS
elif [ $SLURM_ARRAY_ID -eq 11 ]; then ## Ablation: New embodiment + absolute action
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_abs_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    ACTION_REP=ABS
elif [ $SLURM_ARRAY_ID -eq 12 ]; then ## Ablation: New embodiment + absolute action + low LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_abs_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    LEARNING_RATE=3e-5
    ACTION_REP=ABS
elif [ $SLURM_ARRAY_ID -eq 13 ]; then ## Ablation: Random diffusion + absolute action + high LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_abs_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
    ACTION_REP=ABS
elif [ $SLURM_ARRAY_ID -eq 14 ]; then ## Ablation: New embodiment + random diffusion + absolute action + high LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_abs_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
    ACTION_REP=ABS
elif [ $SLURM_ARRAY_ID -eq 15 ]; then ## Longer training (120k): New embodiment
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    MAX_STEPS=120000
elif [ $SLURM_ARRAY_ID -eq 16 ]; then ## Longer training (120k): Random diffusion + higher LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
    MAX_STEPS=120000
elif [ $SLURM_ARRAY_ID -eq 17 ]; then ## Longer training (120k): New embodiment + random diffusion + absolute action + high LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_abs_config.py
    EMBODIMENT_TAG="NEW_EMBODIMENT"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
    ACTION_REP=ABS
    MAX_STEPS=120000
elif [ $SLURM_ARRAY_ID -eq 18 ]; then ## Ablation: q99 normalization
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=true
    RANDOM_DIFFUSION=false
    USE_PERCENTILES=true
elif [ $SLURM_ARRAY_ID -eq 19 ]; then ## Ablation: q99 normalization + absolute action
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_abs_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=true
    RANDOM_DIFFUSION=false
    USE_PERCENTILES=true
    ACTION_REP=ABS
elif [ $SLURM_ARRAY_ID -eq 20 ]; then ## New dataset (1K): Vanilla (same as 0)
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    DATASET_TAG=1K
elif [ $SLURM_ARRAY_ID -eq 21 ]; then ## New dataset (1K): No visual tuning (same as 1)
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=false
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    DATASET_TAG=1K
elif [ $SLURM_ARRAY_ID -eq 22 ]; then ## Data scaling (1K dataset): 10% of episodes
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    SUBSAMPLE_RATIO=0.1
    DATASET_TAG=1K_SR10
elif [ $SLURM_ARRAY_ID -eq 23 ]; then ## Data scaling (1K dataset): 50% of episodes
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    SUBSAMPLE_RATIO=0.5
    DATASET_TAG=1K_SR50
elif [ $SLURM_ARRAY_ID -eq 24 ]; then ## Data scaling (1K dataset): 70% of episodes
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=false
    SUBSAMPLE_RATIO=0.7
    DATASET_TAG=1K_SR70
elif [ $SLURM_ARRAY_ID -eq 25 ]; then ## Data scaling (1K dataset): 5% + random diffusion
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    SUBSAMPLE_RATIO=0.05
    DATASET_TAG=1K_SR5
elif [ $SLURM_ARRAY_ID -eq 26 ]; then ## Data scaling (1K dataset): 10% + random diffusion
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    SUBSAMPLE_RATIO=0.1
    DATASET_TAG=1K_SR10
elif [ $SLURM_ARRAY_ID -eq 27 ]; then ## Data scaling (1K dataset): 5% + random diffusion + high LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
    SUBSAMPLE_RATIO=0.05
    DATASET_TAG=1K_SR5
elif [ $SLURM_ARRAY_ID -eq 28 ]; then ## Data scaling (1K dataset): 10% + random diffusion + high LR
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=true
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
    SUBSAMPLE_RATIO=0.1
    DATASET_TAG=1K_SR10
elif [ $SLURM_ARRAY_ID -eq 29 ]; then ## Data scaling (1K dataset): 5% + random diffusion + high LR + no visual tuning
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=false
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
    SUBSAMPLE_RATIO=0.05
    DATASET_TAG=1K_SR5
elif [ $SLURM_ARRAY_ID -eq 30 ]; then ## Data scaling (1K dataset): 10% + random diffusion + high LR + no visual tuning
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=false
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
    SUBSAMPLE_RATIO=0.1
    DATASET_TAG=1K_SR10
elif [ $SLURM_ARRAY_ID -eq 31 ]; then ## Baseline: random diffusion + high LR + no visual tuning (V5 without tune_visual)
    MODALITY_CONFIG=${BASE_PATH}/configs/gr1_tabletop_config.py
    EMBODIMENT_TAG="GR1"
    TUNE_VISUAL=false
    OVERRIDE_PRETRAINING_STATISTICS=false
    RANDOM_DIFFUSION=true
    LEARNING_RATE=1e-4
    DATASET_TAG=1K
fi

# Set learning rate based on embodiment tag (unless already overridden per-variant)
if [ "$SLURM_ARRAY_ID" -ne 5 ] && [ "$SLURM_ARRAY_ID" -ne 6 ] && [ "$SLURM_ARRAY_ID" -ne 7 ] && [ "$SLURM_ARRAY_ID" -ne 8 ] && [ "$SLURM_ARRAY_ID" -ne 9 ] && [ "$SLURM_ARRAY_ID" -ne 12 ] && [ "$SLURM_ARRAY_ID" -ne 13 ] && [ "$SLURM_ARRAY_ID" -ne 14 ] && [ "$SLURM_ARRAY_ID" -ne 16 ] && [ "$SLURM_ARRAY_ID" -ne 17 ] && [ "$SLURM_ARRAY_ID" -ne 27 ] && [ "$SLURM_ARRAY_ID" -ne 28 ] && [ "$SLURM_ARRAY_ID" -ne 29 ] && [ "$SLURM_ARRAY_ID" -ne 30 ] && [ "$SLURM_ARRAY_ID" -ne 31 ]; then
    if [ "$EMBODIMENT_TAG" = "GR1" ]; then
        LEARNING_RATE=3e-5
    elif [ "$EMBODIMENT_TAG" = "NEW_EMBODIMENT" ]; then
        LEARNING_RATE=1e-4
    fi
fi

if [ "$TUNE_VISUAL" = true ]; then
    TUNE_VISUAL_FLAG="--tune-visual"
fi

if [ "$RANDOM_DIFFUSION" = true ]; then
    RANDOM_DIFFUSION_FLAG="--random-diffusion"
fi

if [ "$OVERRIDE_PRETRAINING_STATISTICS" = true ]; then
    OVERRIDE_PRETRAINING_STATISTICS_FLAG="--override-pretraining-statistics"
fi

if [ "$USE_PERCENTILES" = true ]; then
    USE_PERCENTILES_FLAG="--use-percentiles"
fi

## BASE_MODEL_PATH.split('/')[-1]
BASE_MODEL_NAME=${BASE_MODEL_PATH##*/}
TRUE_BATCH_SIZE=$((GLOBAL_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
EXPERIMENT_NAME=${BASE_MODEL_NAME}_BS${TRUE_BATCH_SIZE}_LR${LEARNING_RATE}_MAX${MAX_STEPS}_RD${RANDOM_DIFFUSION}_TV${TUNE_VISUAL}_ET${EMBODIMENT_TAG}_OP${OVERRIDE_PRETRAINING_STATISTICS}_AR${ACTION_REP}_UP${USE_PERCENTILES}
if [ -n "$DATASET_TAG" ]; then
    EXPERIMENT_NAME=${EXPERIMENT_NAME}_DS${DATASET_TAG}
fi
# Use stable output dir (no job ID) so auto-resume works across resubmits.
# The trainer auto-detects checkpoints via resume_from_checkpoint=True.
OUTPUT_DIR=${BASE_PATH}/finetune_checkpoints/gr1_tabletop/${EXPERIMENT_NAME}

# Resume support: override OUTPUT_DIR with the original run's path.
if [ -n "$RESUME_OUTPUT_DIR" ]; then
    OUTPUT_DIR=$RESUME_OUTPUT_DIR
    echo "RESUME MODE: OUTPUT_DIR=$OUTPUT_DIR"
    # Restore DATASET_PATH from previous run if not explicitly provided
    if [ -z "$DATASET_PATH_FROM_CLI" ] && [ -f "${OUTPUT_DIR}/dataset_path.txt" ]; then
        DATASET_PATH=$(cat "${OUTPUT_DIR}/dataset_path.txt")
        echo "RESUME MODE: Restored DATASET_PATH from ${OUTPUT_DIR}/dataset_path.txt"
    fi
fi

# Save DATASET_PATH for future resumes
mkdir -p "$OUTPUT_DIR"
echo "$DATASET_PATH" > "${OUTPUT_DIR}/dataset_path.txt"

# Check if resuming from existing checkpoints
EXISTING_CKPT=$(find ${OUTPUT_DIR} -maxdepth 2 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -1)
if [ -n "$EXISTING_CKPT" ]; then
    echo "Found existing checkpoint, will auto-resume from: $EXISTING_CKPT"
fi


MASTER_PORT=$((29500 + ${SLURM_ARRAY_TASK_ID:-0}))
echo "Using MASTER_PORT=$MASTER_PORT"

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
    --experiment-name $EXPERIMENT_NAME \
    --color-jitter-params brightness 0.2 contrast 0.2 saturation 0.2 hue 0.1 \
    --subsample-ratio $SUBSAMPLE_RATIO \
    $RANDOM_DIFFUSION_FLAG \
    $OVERRIDE_PRETRAINING_STATISTICS_FLAG \
    $TUNE_VISUAL_FLAG \
    $USE_PERCENTILES_FLAG
    
## Post-training: handle success, timeout, or failure
RET_CODE=$?
REPEATS=1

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
                    --venv-path "$VENV_PATH"
            done
        done
    else
        echo "No checkpoint found in $OUTPUT_DIR"
    fi
else
    echo "Training exited with code $RET_CODE (likely hit time limit)."
    # Auto-resubmit this array task to resume from latest checkpoint
    LATEST_CKPT=$(find ${OUTPUT_DIR} -maxdepth 2 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -1)
    if [ -n "$LATEST_CKPT" ]; then
        echo "Latest checkpoint: $LATEST_CKPT — resubmitting array task ${SLURM_ARRAY_TASK_ID} to resume."
        sbatch --array=${SLURM_ARRAY_TASK_ID} \
            runner/finetune/gr1/finetune_gr1_tabletop.sh \
            --base-path "$BASE_PATH" \
            --venv-path "$VENV_PATH" \
            --resume-output-dir "$OUTPUT_DIR"
    else
        echo "No checkpoint found, not resubmitting."
        exit $RET_CODE
    fi
fi
    

