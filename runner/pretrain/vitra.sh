#!/bin/bash
#SBATCH --job-name=vitra-human-data-pretrain
#SBATCH --output=slurm-logs/%A_%a-vitra-human-data-pretrain.out
#SBATCH --error=slurm-logs/%A_%a-vitra-human-data-pretrain.err
#SBATCH --partition=h100,sejune,rlwrld
#SBATCH --exclude=worker-node1001
#SBATCH --gpus-per-node=8
#SBATCH --nodes=1

# Activate the virtual environment
source /rlwrld1/home/sejune/gr00t-n16/.venv/bin/activate
BASE_PATH=/rlwrld1/home/sejune/gr00t-n16
OUTPUT_DIR=${BASE_PATH}/pretrain_checkpoints/vitra_human_pretrain/${SLURM_JOB_ID}
# Dataset path (modify this to your dataset)
CONFIG_PATH=runner/pretrain/vitra_dataset.yaml


# Check GPUs
nvidia-smi
echo "Number of CPUs: $(nproc)"

# 노드 IP 설정 로직
nodes=( $( scontrol show hostnames $SLURM_JOB_NODELIST ) )
nodes_array=($nodes)
head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)
echo "Head node IP: $head_node_ip"

# ==========================================
# [1] AWS EFA 네트워크 및 OFI NCCL 설정 (최적화)
# ==========================================
export NCCL_PLUGIN_PATH=$OFI_PATH
export LD_LIBRARY_PATH=$MPI_PATH:$CUDA_PATH:$EFA_LIB_PATH:$OFI_PATH:$LD_LIBRARY_PATH
export NCCL_TUNER_PLUGIN=/opt/amazon/ofi-nccl/lib/x86_64-linux-gnu/libnccl-ofi-tuner.so
# export NCCL_SOCKET_IFNAME=en # 네트워크 인터페이스를 en* 으로 지정 (카카오 slurm에서 작동안함)
# 돌려보고 오류나면 아래 풀기
export FI_EFA_USE_HUGE_PAGE=0 # Huge Page 비활성화
export CUDA_DEVICE_ORDER=PCI_BUS_ID # GPU 순서를 PCI 버스 ID로 고정
export NCCL_IGNORE_CPU_AFFINITY=1 # NCCL의 CPU affinity 자동 설정 무시
export NCCL_DEBUG=ERROR # 디버깅 시에는 INFO로 설정 안정화 후 ERROR로 변경
export NCCL_TIMEOUT=7200 # 통신 타임아웃을 2시간으로 연장 (stats generation이 오래 걸림)
export TORCH_DISTRIBUTED_STORE_TIMEOUT=7200 # TCP store timeout (초). dataset init이 오래 걸릴 때 10분 기본값 초과 방지
export TORCH_NCCL_BLOCKING_WAIT=1 # Blocking wait으로 CPU 사용률 감소
export TORCH_DISTRIBUTED_DEBUG=OFF
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 # NCCL_ASYNC_ERROR_HANDLING is deprecated
export NCCL_CROSS_NIC=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
# ==========================================
# [2] CPU 및 쓰레드 최적화 (유지)
# ==========================================
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
# ==========================================
# [3] 기타 설정 (유지)
# ==========================================
export TORCH_EXTENSIONS_DIR=/tmp/${USER}/torch_extensions
export TRITON_CACHE_DIR=/tmp/${USER}/triton_cache
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLE_SERVICE=1
export TF_ENABLE_ONEDNN_OPTS=0
export NO_ALBUMENTATIONS_UPDATE=1

# Increase max open files
# ulimit -n 65535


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
--training.learning-rate 1e-4 \
--training.dataloader-num-workers 12 \
--model.color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
--training.use-wandb \
--training.deepspeed-stage 1 \
--training.dataloader-pin-memory \
--data.video-backend torchcodec
"
