#!/bin/bash
#SBATCH --job-name=gr1-eval-report
#SBATCH --output=slurm-logs/%j-gr1-eval-report.out
#SBATCH --error=slurm-logs/%j-gr1-eval-report.err
#SBATCH --partition=sejune,rlwrld,background
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gpus-per-node=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00

# Load environment
if [ -z "$BASE_PATH" ]; then
    BASE_PATH=$(pwd)
fi
if [ -z "$VENV_PATH" ]; then
    VENV_PATH=${BASE_PATH}/.venv
fi

source $VENV_PATH/bin/activate
cd $BASE_PATH

# RESULT_DIR is inherited from launch_eval.sh
OUTPUT_FILE="$RESULT_DIR/eval_report.md"

# Find wandb_config.json — it's copied into each checkpoint dir by CheckpointFormatCallback,
# and also exists in the parent training output dir.
WANDB_CONFIG_PATH="${MODEL_PATH}/wandb_config.json"
if [ ! -f "$WANDB_CONFIG_PATH" ]; then
    # Fallback: look in parent dir (training output dir)
    WANDB_CONFIG_PATH="$(dirname "$MODEL_PATH")/wandb_config.json"
fi

WANDB_FLAG=""
if [ -f "$WANDB_CONFIG_PATH" ]; then
    echo "Found wandb config at $WANDB_CONFIG_PATH"
    WANDB_FLAG="--wandb-config $WANDB_CONFIG_PATH"
else
    echo "No wandb_config.json found at $WANDB_CONFIG_PATH, skipping wandb upload."
fi

echo "Generating report from $RESULT_DIR..."
python examples/robocasa-gr1-tabletop-tasks/generate_report.py \
    --results_dir "$RESULT_DIR" \
    --output_file "$OUTPUT_FILE" \
    $WANDB_FLAG

echo "Report generated at $OUTPUT_FILE"
exit 0
