#!/bin/bash
# bash examples/robocasa-gr1-tabletop-tasks/launch_eval.sh <CHECKPOINT_PATH>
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

if [ -z "$MODEL_PATH" ]; then
    MODEL_PATH="nvidia/GR00T-N1.6-3B"
fi

if [ ! -d "$MODEL_PATH" ] && [ "$MODEL_PATH" != "nvidia/GR00T-N1.6-3B" ]; then
  echo "Error: Checkpoint path $MODEL_PATH does not exist."
  exit 1
fi
CHECKPOINT_NAME=$(basename "$MODEL_PATH")
# Extract experiment name from checkpoint path.
# Handles both structures:
#   .../gr1_tabletop/{EXP}/{EXP}/checkpoint-X          (new, stable output dir)
#   .../gr1_tabletop/{EXP}/{JOB_ID}/{EXP_JOBID}/checkpoint-X  (old, with job ID)
# Strategy: go up 2 levels; if that looks like the experiment name (starts with "GR00T"), use it.
# Otherwise fall back to 3 levels (old layout).
_TWO_UP=$(basename "$(dirname "$(dirname "$MODEL_PATH")")")
_THREE_UP=$(basename "$(dirname "$(dirname "$(dirname "$MODEL_PATH")")")")
if [[ "$_TWO_UP" == GR00T-* ]]; then
    EXPERIMENT_NAME="$_TWO_UP"
else
    EXPERIMENT_NAME="$_THREE_UP"
fi
DATE_STR=$(date +%Y-%m-%d_%H-%M-%S)_${RANDOM}

# Define Result Directory with Experiment Name, Checkpoint, and Date
if [ -z "$RESULT_BASE_DIR" ]; then
    RESULT_BASE_DIR="examples/robocasa-gr1-tabletop-tasks/results"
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
JOB_ID=$(sbatch --parsable -p l40s-gpu --export=ALL examples/robocasa-gr1-tabletop-tasks/eval_gr1_slurm.sh)
JOB_ID=$(echo "$JOB_ID" | cut -d';' -f1) # Sanitize Job ID (in case of cluster name)

if [ -z "$JOB_ID" ]; then
    echo "Error: Failed to submit array job."
    exit 1
fi
echo "Array Job ID: $JOB_ID"

# Submit Report Job with Dependency (explicit per-task dependency to avoid array job resolution bug)
echo "Submitting Report Job (dependent on $JOB_ID)..."
DEP_STR=$(printf "afterany"; for i in $(seq 0 23); do printf ":${JOB_ID}_%d" $i; done)
REPORT_JOB_ID=$(sbatch --parsable -p l40s-gpu --dependency=$DEP_STR --export=ALL examples/robocasa-gr1-tabletop-tasks/finalize_report_slurm.sh)
REPORT_JOB_ID=$(echo "$REPORT_JOB_ID" | cut -d';' -f1) # Sanitize Job ID

if [ -z "$REPORT_JOB_ID" ]; then
    echo "Error: Failed to submit report job."
    exit 1
fi
echo "Report Job ID: $REPORT_JOB_ID"

echo "Jobs submitted successfully."
echo "Use 'squeue -u $USER' to check status."

