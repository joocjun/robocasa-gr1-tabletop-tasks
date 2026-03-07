#!/bin/bash
#SBATCH --job-name=pretrain
#SBATCH --output=slurm-logs/pretrain/%A_%a-pretrain.out
#SBATCH --error=slurm-logs/pretrain/%A_%a-pretrain.err
#SBATCH --partition=rlwrld-gpu
#SBATCH --gpus-per-node=8
#SBATCH --exclude=rlwrld-gpu-st-p5en-48xl-[1-3]
#SBATCH --nodes=1

# ============================================
# PARAMETERIZED PRETRAIN SCRIPT
# ============================================
# Usage:
#   sbatch runner/pretrain/pretrain.sh <config.yaml>
#
# Examples:
#   # Generate a config first, then launch:
#   python runner/pretrain/make_config.py --datasets egodex_allex --modality human_allex -o runner/pretrain/configs/egodex_allex.yaml
#   sbatch runner/pretrain/pretrain.sh runner/pretrain/configs/egodex_and_vitra_allex_and_gr1.yaml
#
#   # Or use a pre-existing config:
#   sbatch runner/pretrain/pretrain.sh runner/pretrain/configs/my_config.yaml
# ============================================

CONFIG_PATH="${1}"

if [ -z "$CONFIG_PATH" ]; then
    echo "ERROR: No config path provided"
    echo "Usage: sbatch runner/pretrain/pretrain.sh <config.yaml>"
    exit 1
fi

if [ ! -f "$CONFIG_PATH" ]; then
    echo "ERROR: Config file does not exist: $CONFIG_PATH"
    exit 1
fi

# Activate the virtual environment
source /fsx/rlwrld/sejune/gr00t-n16/.venv/bin/activate
BASE_PATH=/fsx/rlwrld/sejune/gr00t-n16

BASE_MODEL_PATH=nvidia/GR00T-N1.6-3B

# Experiment name is auto-generated from the YAML config
EXPERIMENT_NAME=$(python runner/pretrain/utils/make_experiment_name.py $CONFIG_PATH --base-model $BASE_MODEL_PATH)
OUTPUT_DIR=${BASE_PATH}/pretrain_checkpoints/${EXPERIMENT_NAME}/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}

# Update SLURM job name to match experiment
scontrol update JobId=$SLURM_JOB_ID JobName="${EXPERIMENT_NAME}" 2>/dev/null || true

# Check GPUs
nvidia-smi
echo "Number of CPUs: $(nproc)"
echo "Config: $CONFIG_PATH"
echo "Experiment: $EXPERIMENT_NAME"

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

# Run pretraining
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
--model.color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
--training.experiment-name ${EXPERIMENT_NAME}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID} \
--training.deepspeed-stage 1 \
--training.dataloader-pin-memory \
--data.video-backend torchcodec
"
