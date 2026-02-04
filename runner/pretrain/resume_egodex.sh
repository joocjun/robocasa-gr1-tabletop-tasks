#!/bin/bash
#SBATCH --job-name=egodex-human-data-pretrain-resume
#SBATCH --output=slurm-logs/%A_%a-egodex-human-data-pretrain.out
#SBATCH --error=slurm-logs/%A_%a-egodex-human-data-pretrain.err
#SBATCH --partition=h100
#SBATCH --exclude=worker-node1001
#SBATCH --gpus-per-node=8
#SBATCH --nodes=1

# ============================================
# RESUME SCRIPT FOR EGODEX PRETRAINING
# ============================================
# This script resumes training from an existing checkpoint directory.
#
# Usage:
#   sbatch runner/pretrain/resume_egodex.sh
#
# Before running, update CHECKPOINT_DIR below to point to your checkpoint directory.
# ============================================

# ============================================
# CONFIGURE THIS: Path to the checkpoint directory from the crashed job
# ============================================
# Find your checkpoint dir: ls -la /rlwrld1/home/sejune/gr00t/checkpoints/
# Or check the output log from the crashed job for the output directory
CHECKPOINT_DIR="/rlwrld1/home/sejune/gr00t-n16/checkpoints/egodex_pretrain164285"
# ============================================

# Verify checkpoint directory exists
if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "ERROR: Checkpoint directory does not exist: $CHECKPOINT_DIR"
    echo "Please update CHECKPOINT_DIR in this script."
    exit 1
fi

# Check for valid checkpoints
LAST_CHECKPOINT=$(ls -d ${CHECKPOINT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)
if [ -z "$LAST_CHECKPOINT" ]; then
    echo "ERROR: No checkpoints found in $CHECKPOINT_DIR"
    exit 1
fi
echo "Found checkpoint: $LAST_CHECKPOINT"

# Activate the virtual environment
source /rlwrld1/home/sejune/gr00t-n16/.venv/bin/activate
BASE_PATH=/rlwrld1/home/sejune/gr00t-n16

# Use the SAME output directory as the original run (critical for resume!)
OUTPUT_DIR=$CHECKPOINT_DIR

# Dataset path
CONFIG_PATH=runner/pretrain/egodex_dataset.yaml

# Check GPUs
nvidia-smi
echo "Number of CPUs: $(nproc)"
echo "Resuming from: $OUTPUT_DIR"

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
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_DISTRIBUTED_DEBUG=OFF
export NCCL_ASYNC_ERROR_HANDLING=1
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
