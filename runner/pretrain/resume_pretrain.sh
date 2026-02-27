#!/bin/bash
#SBATCH --job-name=pretrain-resume
#SBATCH --output=slurm-logs/pretrain/%A_%a-pretrain-resume.out
#SBATCH --error=slurm-logs/pretrain/%A_%a-pretrain-resume.err
#SBATCH --partition=h100,sejune,rlwrld
#SBATCH --exclude=worker-node1001
#SBATCH --gpus-per-node=8
#SBATCH --nodes=1

# ============================================
# UNIVERSAL RESUME SCRIPT FOR PRETRAINING
# ============================================
# This script resumes training from an existing checkpoint directory.
# You can provide the config path explicitly, or it will be auto-detected
# from the checkpoint path for backwards compatibility.
#
# Usage:
#   sbatch runner/pretrain/resume_pretrain.sh <checkpoint_dir> [config_path]
#
# Examples:
#   # Explicit config (recommended):
#   sbatch runner/pretrain/resume_pretrain.sh /path/to/checkpoints/170139 runner/pretrain/configs/my_config.yaml
#
#   # Auto-detect from path (legacy):
#   sbatch runner/pretrain/resume_pretrain.sh /path/to/egodex_and_vitra_human_pretrain/170139
# ============================================

# ============================================
# Parse arguments
# ============================================
CHECKPOINT_DIR="${1}"
CONFIG_PATH="${2}"

if [ -z "$CHECKPOINT_DIR" ]; then
    echo "ERROR: No checkpoint directory provided"
    echo "Usage: sbatch runner/pretrain/resume_pretrain.sh <checkpoint_dir> [config_path]"
    echo ""
    echo "Examples:"
    echo "  sbatch runner/pretrain/resume_pretrain.sh /path/to/checkpoints/170139 runner/pretrain/configs/my_config.yaml"
    echo "  sbatch runner/pretrain/resume_pretrain.sh /path/to/egodex_and_vitra_human_pretrain/170139"
    exit 1
fi

# ============================================
# Determine config path
# ============================================
if [ -n "$CONFIG_PATH" ]; then
    echo "Using explicitly provided config: $CONFIG_PATH"
    if [ ! -f "$CONFIG_PATH" ]; then
        echo "ERROR: Config file does not exist: $CONFIG_PATH"
        exit 1
    fi
else
    echo "No config path provided, attempting auto-detection from checkpoint path..."
    # Legacy auto-detection for old checkpoint directory naming conventions
    if [[ "$CHECKPOINT_DIR" == *"egodex_and_vitra"* ]]; then
        echo "ERROR: Auto-detection is no longer supported for old configs."
        echo "Please generate a config with make_config.py and pass it as the second argument."
        echo "Example: python runner/pretrain/make_config.py --datasets egodex_allex,vitra_allex --modality human_allex -o runner/pretrain/configs/my_config.yaml"
        exit 1
    else
        echo "ERROR: No config path provided and could not auto-detect."
        echo "Please provide a config path as the second argument."
        echo "Usage: sbatch runner/pretrain/resume_pretrain.sh <checkpoint_dir> <config_path>"
        exit 1
    fi
fi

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
source /fsx/rlwrld/sejune/gr00t-n16/.venv/bin/activate
BASE_PATH=/fsx/rlwrld/sejune/gr00t-n16

# Use the SAME output directory as the original run (critical for resume!)
OUTPUT_DIR=$CHECKPOINT_DIR

# Update SLURM job name to include config info
CONFIG_BASENAME=$(basename "$CONFIG_PATH" .yaml)
scontrol update JobId=$SLURM_JOB_ID JobName="resume-${CONFIG_BASENAME}" 2>/dev/null || true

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
