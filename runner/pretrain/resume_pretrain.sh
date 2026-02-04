#!/bin/bash
#SBATCH --job-name=pretrain-resume
#SBATCH --output=slurm-logs/%A_%a-pretrain-resume.out
#SBATCH --error=slurm-logs/%A_%a-pretrain-resume.err
#SBATCH --partition=h100,sejune,rlwrld
#SBATCH --exclude=worker-node1001
#SBATCH --gpus-per-node=8
#SBATCH --nodes=1

# ============================================
# UNIVERSAL RESUME SCRIPT FOR PRETRAINING
# ============================================
# This script resumes training from an existing checkpoint directory.
# It automatically detects the pretrain type from the checkpoint path.
#
# Usage:
#   sbatch runner/pretrain/resume_pretrain.sh <checkpoint_dir>
#
# Examples:
#   sbatch runner/pretrain/resume_pretrain.sh /path/to/egodex_and_vitra_human_pretrain/170139
#   sbatch runner/pretrain/resume_pretrain.sh /path/to/egodex_human_pretrain/170138
#   sbatch runner/pretrain/resume_pretrain.sh /path/to/vitra_relative_human_pretrain/170130
#
# Supported pretrain types (auto-detected from path):
#   - egodex_and_vitra_human_pretrain -> egodex_and_vitra_dataset.yaml
#   - egodex_human_pretrain           -> egodex_dataset.yaml
#   - vitra_human_pretrain            -> vitra_dataset.yaml
#   - vitra_relative_human_pretrain   -> vitra_dataset.yaml
# ============================================

# ============================================
# Parse checkpoint directory from argument
# ============================================
CHECKPOINT_DIR="${1}"

if [ -z "$CHECKPOINT_DIR" ]; then
    echo "ERROR: No checkpoint directory provided"
    echo "Usage: sbatch runner/pretrain/resume_pretrain.sh <checkpoint_dir>"
    echo ""
    echo "Examples:"
    echo "  sbatch runner/pretrain/resume_pretrain.sh /rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/egodex_and_vitra_human_pretrain/170139"
    echo "  sbatch runner/pretrain/resume_pretrain.sh /rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/egodex_human_pretrain/170138"
    echo "  sbatch runner/pretrain/resume_pretrain.sh /rlwrld1/home/sejune/gr00t-n16/pretrain_checkpoints/vitra_relative_human_pretrain/170130"
    exit 1
fi

# ============================================
# Auto-detect pretrain type from checkpoint path
# ============================================
if [[ "$CHECKPOINT_DIR" == *"egodex_and_vitra"* ]]; then
    CONFIG_PATH="runner/pretrain/egodex_and_vitra_dataset.yaml"
    PRETRAIN_TYPE="egodex_and_vitra"
elif [[ "$CHECKPOINT_DIR" == *"egodex"* ]]; then
    CONFIG_PATH="runner/pretrain/egodex_dataset.yaml"
    PRETRAIN_TYPE="egodex"
elif [[ "$CHECKPOINT_DIR" == *"vitra"* ]]; then
    CONFIG_PATH="runner/pretrain/vitra_dataset.yaml"
    PRETRAIN_TYPE="vitra"
else
    echo "ERROR: Could not detect pretrain type from checkpoint path: $CHECKPOINT_DIR"
    echo "Expected path to contain one of: egodex_and_vitra, egodex, vitra"
    exit 1
fi

echo "Detected pretrain type: $PRETRAIN_TYPE"
echo "Using config: $CONFIG_PATH"

# ============================================
# Verify checkpoint directory exists
# ============================================
if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "ERROR: Checkpoint directory does not exist: $CHECKPOINT_DIR"
    exit 1
fi

# Check for valid checkpoints
LAST_CHECKPOINT=$(ls -d ${CHECKPOINT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)
if [ -z "$LAST_CHECKPOINT" ]; then
    echo "ERROR: No checkpoints found in $CHECKPOINT_DIR"
    exit 1
fi
echo "Found checkpoint: $LAST_CHECKPOINT"

# ============================================
# Activate environment and set paths
# ============================================
source /rlwrld1/home/sejune/gr00t-n16/.venv/bin/activate
BASE_PATH=/rlwrld1/home/sejune/gr00t-n16

# Use the SAME output directory as the original run (critical for resume!)
OUTPUT_DIR=$CHECKPOINT_DIR

# Check GPUs
nvidia-smi
echo "Number of CPUs: $(nproc)"
echo "Resuming from: $OUTPUT_DIR"
echo "Config path: $CONFIG_PATH"

# Node IP setup
nodes=( $( scontrol show hostnames $SLURM_JOB_NODELIST ) )
nodes_array=($nodes)
head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)
echo "Head node IP: $head_node_ip"

# ==========================================
# [1] AWS EFA network and OFI NCCL settings
# ==========================================
export NCCL_PLUGIN_PATH=$OFI_PATH
export LD_LIBRARY_PATH=$MPI_PATH:$CUDA_PATH:$EFA_LIB_PATH:$OFI_PATH:$LD_LIBRARY_PATH
export NCCL_TUNER_PLUGIN=/opt/amazon/ofi-nccl/lib/x86_64-linux-gnu/libnccl-ofi-tuner.so
export FI_EFA_USE_HUGE_PAGE=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_DEBUG=ERROR
export NCCL_TIMEOUT=7200
export TORCH_DISTRIBUTED_STORE_TIMEOUT=7200
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_DISTRIBUTED_DEBUG=OFF
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_CROSS_NIC=1
export CUDA_DEVICE_MAX_CONNECTIONS=1

# ==========================================
# [2] CPU and thread optimization
# ==========================================
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# ==========================================
# [3] Other settings
# ==========================================
export TORCH_EXTENSIONS_DIR=/tmp/${USER}/torch_extensions
export TRITON_CACHE_DIR=/tmp/${USER}/triton_cache
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLE_SERVICE=1
export TF_ENABLE_ONEDNN_OPTS=0
export NO_ALBUMENTATIONS_UPDATE=1

# Run pretraining (will auto-resume from last checkpoint)
srun bash -c "
export IS_TORCHRUN=1
torchrun \
--nproc_per_node=${SLURM_GPUS_PER_NODE} \
--nnodes=\$SLURM_NNODES \
--nproc_per_node=\$SLURM_GPUS_PER_NODE \
--rdzv_id=\$SLURM_JOB_ID \
--rdzv_backend=c10d \
--rdzv_endpoint=$head_node_ip:29500 \
--rdzv_conf=timeout=7200 \
gr00t/experiment/launch_train.py \
--load-config-path $CONFIG_PATH \
--training.num-gpus ${SLURM_GPUS_PER_NODE} \
--training.output-dir $OUTPUT_DIR \
--training.learning-rate 1e-4 \
--training.dataloader-num-workers 12 \
--model.color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
--training.use-wandb \
--training.deepspeed-stage 1 \
--training.dataloader-pin-memory \
--data.video-backend torchcodec
"
