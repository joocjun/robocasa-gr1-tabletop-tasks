#!/bin/bash
#SBATCH --job-name=send_checkpoints
#SBATCH --partition=rlwrld-cpu
#SBATCH --array=1-3
#SBATCH --output=slurm-logs/%A_%a_stdout.log
#SBATCH --error=slurm-logs/%A_%a_stderr.log

# 1. Define an ABSOLUTE path for the shared log directory
# We use $PWD to make sure fpsync gets the full path, which -d usually requires
LOG_DIR="$PWD/slurm-logs/fpsync_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"

echo "Storing fpsync logs in shared dir: $LOG_DIR"

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
SEND_DIR="/fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_and_gr1_dataset.yaml/8052_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_and_gr1_dataset.yaml_8052_"
RECV_DIR="node3:/rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_and_gr1_dataset.yaml/8052_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_and_gr1_dataset.yaml_8052_"
elif [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then
SEND_DIR="/fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAvitra_allex_and_gr1_dataset.yaml/8054_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAvitra_allex_and_gr1_dataset.yaml_8054_"
RECV_DIR="node3:/rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAvitra_allex_and_gr1_dataset.yaml/8054_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAvitra_allex_and_gr1_dataset.yaml_8054_"
elif [ "$SLURM_ARRAY_TASK_ID" -eq 2 ]; then
SEND_DIR="/fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_dataset.yaml/8055_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_dataset.yaml_8055_"
RECV_DIR="node3:/rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_dataset.yaml/8055_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_dataset.yaml_8055_"
elif [ "$SLURM_ARRAY_TASK_ID" -eq 3 ]; then
SEND_DIR="/fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_gr1_dataset.yaml/8056_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_gr1_dataset.yaml_8056_"
RECV_DIR="node3:/rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_gr1_dataset.yaml/8056_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX20000_RDtrue_TVfalse_DATAegodex_and_vitra_gr1_dataset.yaml_8056_"
elif [ "$SLURM_ARRAY_TASK_ID" -eq 4 ]; then
SEND_DIR="/fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml/8057_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml_8057_"
RECV_DIR="node3:/rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml/8057_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml_8057_"
elif [ "$SLURM_ARRAY_TASK_ID" -eq 5 ]; then
SEND_DIR="/fsx/rlwrld/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_allex_and_gr1_dataset.yaml/8058_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_allex_and_gr1_dataset.yaml_8058_"
RECV_DIR="node3:/rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_allex_and_gr1_dataset.yaml/8058_/GR00T-N1.6-3B_BS4096_LR1e-4_MAX40000_RDtrue_TVfalse_DATAegodex_allex_and_gr1_dataset.yaml_8058_"
else
    echo "Invalid array task ID: $SLURM_ARRAY_TASK_ID"
    exit 1
fi


# 2. Run fpsync with '-d' (shared dir) instead of '-w'
fpsync -n 40 -v \
    -d "$LOG_DIR" \
    -o "-av --no-group --no-owner --no-perms --omit-dir-times --mkpath" \
    $SEND_DIR \
    $RECV_DIR

# 3. Print errors directly to the main log file at the end
# Note: fpsync usually creates a 'log' folder inside the shared dir
if [ $? -ne 0 ]; then
    echo "=========================================="
    echo "Fpsync failed. Dumping error logs below:"
    echo "=========================================="
    # Check inside the 'log' subdirectory which fpsync creates inside -d
    find "$LOG_DIR" -name "*.stderr" -type f -size +0 -print -exec cat {} \;
fi