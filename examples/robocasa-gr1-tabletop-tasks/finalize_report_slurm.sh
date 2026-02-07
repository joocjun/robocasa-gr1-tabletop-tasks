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

echo "Generating report from $RESULT_DIR..."
python examples/robocasa-gr1-tabletop-tasks/generate_report.py \
    --results_dir "$RESULT_DIR" \
    --output_file "$OUTPUT_FILE"

echo "Report generated at $OUTPUT_FILE"
exit 0
