#!/bin/bash
# bash examples/robocasa-gr1-tabletop-tasks/launch_eval.sh <CHECKPOINT_PATH>
# bash examples/robocasa-gr1-tabletop-tasks/launch_eval.sh /fsx/rlwrld/sejune/gr00t-n16/finetune_from_pretrain_checkpoints/gr1_tabletop/PT[egodex_and_vitra_allex_and_gr1_and_tabletop_BS4096_LR1e-4_MAX40000]__FT[BS1536_LR3e-5_MAX60000_TVfalse_ETGR1_OPfalse]/9665_1/PT[egodex_and_vitra_allex_and_gr1_and_tabletop_BS4096_LR1e-4_MAX40000]__FT[BS1536_LR3e-5_MAX60000_TVfalse_ETGR1_OPfalse]_9665_1/checkpoint-60000 /fsx/rlwrld/sejune/gr00t-n16 /fsx/rlwrld/sejune/gr00t-n16/.venv /fsx/rlwrld/sejune/gr00t-n16/examples/robocasa-gr1-tabletop-tasks/results/test_debug
mkdir -p slurm-logs

# Default values
BASE_PATH=$(pwd)
VENV_PATH=${BASE_PATH}/.venv

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --checkpoint)
      MODEL_PATH="$2"
      shift # past argument
      shift # past value
      ;;
    --base-path)
      BASE_PATH="$2"
      shift # past argument
      shift # past value
      ;;
    --venv-path)
      VENV_PATH="$2"
      shift # past argument
      shift # past value
      ;;
    --result-base-dir)
      RESULT_BASE_DIR="$2"
      shift # past argument
      shift # past value
      ;;
    --n-episodes)
      export N_EPISODES="$2"
      shift # past argument
      shift # past value
      ;;
    *)
      # Assume positional argument is checkpoint path if not already set
      if [ -z "$MODEL_PATH" ]; then
          MODEL_PATH="$1"
      else
          echo "Unknown argument: $1"
      fi
      shift
      ;;
  esac
done

# if [ -z "$MODEL_PATH" ]; then
#     MODEL_PATH="nvidia/GR00T-N1.6-3B"
# fi

if [ ! -d "$MODEL_PATH" ] && [ "$MODEL_PATH" != "nvidia/GR00T-N1.6-3B" ]; then
  echo "Error: Checkpoint path $MODEL_PATH does not exist."
  exit 1
fi
CHECKPOINT_NAME=$(basename "$MODEL_PATH")
EXPERIMENT_NAME=$(basename "$(dirname "$MODEL_PATH")")
DATE_STR=$(date +%Y-%m-%d_%H-%M-%S)_${RANDOM}

# Extract PT variant from experiment name (e.g. PT[egodex_...] -> PT[egodex_...])
# Falls back to GR00T-N1.6-3B for the base model
PT_VARIANT=$(echo "$EXPERIMENT_NAME" | grep -o 'PT\[[^]]*\]')
if [ -z "$PT_VARIANT" ]; then
    PT_VARIANT="GR00T-N1.6-3B"
fi

# Define Result Directory with Experiment Name, Checkpoint, and Date
if [ -z "$RESULT_BASE_DIR" ]; then
    RESULT_BASE_DIR="examples/robocasa-gr1-tabletop-tasks/results/${PT_VARIANT}"
fi
RESULT_DIR="${RESULT_BASE_DIR}/${EXPERIMENT_NAME}_${CHECKPOINT_NAME}_${DATE_STR}"
mkdir -p "$RESULT_DIR"

# Extract embodiment tag from experiment name (e.g. ETGR1 -> GR1, ETNEW_EMBODIMENT -> NEW_EMBODIMENT)
EMBODIMENT_TAG=$(echo "$EXPERIMENT_NAME" | sed 's/.*_ET\(.*\)_OP.*/\1/')
if [ -z "$EMBODIMENT_TAG" ] || [ "$EMBODIMENT_TAG" = "$EXPERIMENT_NAME" ]; then
    EMBODIMENT_TAG="GR1"
fi

export MODEL_PATH
export RESULT_DIR
export EMBODIMENT_TAG

echo "Launching Evaluation"
echo "Model: $MODEL_PATH"
echo "Results Dir: $RESULT_DIR"
echo "Embodiment Tag: $EMBODIMENT_TAG"

# Auto-detect BASE_PATH if not set
if [ -z "$BASE_PATH" ]; then
    BASE_PATH=$(pwd)
fi
if [ -z "$VENV_PATH" ]; then
    VENV_PATH=${BASE_PATH}/.venv
fi

export BASE_PATH
export VENV_PATH

# Submit Array Job
echo "Submitting Array Job..."
JOB_ID=$(sbatch -p l40s-gpu --parsable --export=ALL examples/robocasa-gr1-tabletop-tasks/eval_gr1_slurm.sh)
JOB_ID=$(echo "$JOB_ID" | cut -d';' -f1) # Sanitize Job ID (in case of cluster name)

if [ -z "$JOB_ID" ]; then
    echo "Error: Failed to submit array job."
    exit 1
fi
echo "Array Job ID: $JOB_ID"

# Submit Report Job with Dependency (explicit per-task dependency to avoid array job resolution bug)
echo "Submitting Report Job (dependent on $JOB_ID)..."
DEP_STR=$(printf "afterany"; for i in $(seq 0 23); do printf ":${JOB_ID}_%d" $i; done)
REPORT_JOB_ID=$(sbatch -p l40s-gpu --parsable --dependency=$DEP_STR --export=ALL examples/robocasa-gr1-tabletop-tasks/finalize_report_slurm.sh)
REPORT_JOB_ID=$(echo "$REPORT_JOB_ID" | cut -d';' -f1) # Sanitize Job ID

if [ -z "$REPORT_JOB_ID" ]; then
    echo "Error: Failed to submit report job."
    exit 1
fi
echo "Report Job ID: $REPORT_JOB_ID"

echo "Jobs submitted successfully."
echo "Use 'squeue -u $USER' to check status."

