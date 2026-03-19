#!/bin/bash
#SBATCH --job-name=pretrain_then_ft
#SBATCH --output=slurm-logs/pretrain/%A_%a-pretrain_then_finetune.out
#SBATCH --error=slurm-logs/pretrain/%A_%a-pretrain_then_finetune.err
#SBATCH --partition=rlwrld-gpu
#SBATCH --gpus-per-node=8
#SBATCH --exclude=rlwrld-gpu-st-p5en-48xl-[1-3]
#SBATCH --nodes=1

##NOTE(SJ): Chains pretrain → finetune → eval in a single SLURM job.
## Usage:
##   sbatch runner/pretrain/pretrain_then_finetune.sh <pretrain_config.yaml> [--tag TAG]
##
## After pretraining completes, automatically launches finetuning on GR1 tabletop
## with auto-eval enabled.

CONFIG_PATH="${1}"
shift  # remaining args passed to finetune script

# Parse extra args (e.g. --tag UNIFIED)
FINETUNE_EXTRA_ARGS=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --tag)
      FINETUNE_EXTRA_ARGS="$FINETUNE_EXTRA_ARGS --tag $2"
      shift; shift
      ;;
    *)
      echo "Unknown argument: $1"
      shift
      ;;
  esac
done

if [ -z "$CONFIG_PATH" ]; then
    echo "ERROR: No config path provided"
    echo "Usage: sbatch runner/pretrain/pretrain_then_finetune.sh <config.yaml> [--tag TAG]"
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

echo "=========================================="
echo "PHASE 1: PRETRAINING"
echo "=========================================="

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

PRETRAIN_RET=$?
if [ $PRETRAIN_RET -ne 0 ]; then
    echo "Pretraining FAILED with error code $PRETRAIN_RET"
    exit $PRETRAIN_RET
fi

echo "Pretraining finished successfully."
echo "Output dir: $OUTPUT_DIR"

# Find the inner experiment directory (contains checkpoints)
PRETRAIN_MODEL_PATH=$(find "$OUTPUT_DIR" -maxdepth 1 -type d -name "${EXPERIMENT_NAME}*" | head -1)
if [ -z "$PRETRAIN_MODEL_PATH" ]; then
    PRETRAIN_MODEL_PATH="$OUTPUT_DIR"
fi
echo "Pretrain model path for finetuning: $PRETRAIN_MODEL_PATH"

echo "=========================================="
echo "PHASE 2: FINETUNING + EVAL"
echo "=========================================="

# Ensure SLURM_ARRAY_TASK_ID is set (finetune script uses it to pick config variant)
export SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-6}

# Launch finetuning (runs in-process, not as a separate SLURM job)
bash runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh \
    --pretrain-model-path "$PRETRAIN_MODEL_PATH" \
    --base-path "$BASE_PATH" \
    --dataset-path /fsx/ns1/datasets/GR1-Tabletop-Merged-1000x24 \
    --venv-path "$BASE_PATH/.venv" \
    $FINETUNE_EXTRA_ARGS

FT_RET=$?
if [ $FT_RET -ne 0 ]; then
    echo "Finetuning FAILED with error code $FT_RET"
    exit $FT_RET
fi

echo "=========================================="
echo "ALL PHASES COMPLETE"
echo "=========================================="
