#!/bin/bash
#SBATCH --job-name=gr1-eval-tabletop
#SBATCH --output=slurm-logs/%A_%a-gr1-eval-tabletop.out
#SBATCH --error=slurm-logs/%A_%a-gr1-eval-tabletop.err
#SBATCH --partition=l40s-gpu
#SBATCH --exclude=
#SBATCH --time=47:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --array=0-23

# Load environment
if [ -z "$BASE_PATH" ]; then
    BASE_PATH=$(pwd)
fi
if [ -z "$VENV_PATH" ]; then
    VENV_PATH=${BASE_PATH}/.venv
fi

source $VENV_PATH/bin/activate
cd $BASE_PATH

# Fix seeds for reproducibility
export PYTHONHASHSEED=42

# UNIFIED_GR1: set to "1" (default) for unified GR1 config (includes neck/waist zeros),
# set to "0" for original GR00T checkpoint (no neck/waist in sim observations).
export UNIFIED_GR1=${UNIFIED_GR1:-1}

# RESULT_DIR and MODEL_PATH are inherited from launch_eval.sh
mkdir -p "$RESULT_DIR"

# Find available port
PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')
echo "Selected Port: $PORT"
echo "Embodiment Tag: $EMBODIMENT_TAG"
# Start Server (seed_everything is called at startup via --seed)
echo "Starting Server on port $PORT..."
PYTHONHASHSEED=42 uv run python gr00t/eval/run_gr00t_server.py \
    --model-path "$MODEL_PATH" \
    --embodiment-tag ${EMBODIMENT_TAG:-GR1} \
    --use-sim-policy-wrapper \
    --seed 42 \
    --port $PORT &
SERVER_PID=$!

# Wait for server to be ready
echo "Waiting for server to initialize..."
sleep 30

TASKS=(
    "gr1_unified/PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PnPWineToCabinetClose_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromCuttingboardToPotSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromPlacematToBasketSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromPlacematToPlateSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromPlateToPanSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromTrayToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromTrayToPotSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env"
    "gr1_unified/PosttrainPnPNovelFromTrayToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_Env"
)

# Set Task based on Array ID
TASK_ID=$SLURM_ARRAY_TASK_ID
TASK=${TASKS[$TASK_ID]}

TASK_NAME=$(basename "$TASK")
OUTPUT_JSON="$RESULT_DIR/${TASK_NAME}.json"
VIDEO_DIR="$RESULT_DIR/videos/${TASK_NAME}"
mkdir -p "$VIDEO_DIR"

echo "Starting Client for task: $TASK (Index: $TASK_ID)"
PYTHONHASHSEED=42 gr00t/eval/sim/robocasa-gr1-tabletop-tasks/robocasa_uv/.venv/bin/python gr00t/eval/rollout_policy.py \
    --n_episodes 50 \
    --policy_client_host 127.0.0.1 \
    --policy_client_port $PORT \
    --max_episode_steps=720 \
    --env_name "$TASK" \
    --n_action_steps 8 \
    --n_envs 10 \
    --seed 42 \
    --output_path "$OUTPUT_JSON" \
    --video_dir "$VIDEO_DIR"

echo "Finished $TASK"

# Cleanup
echo "Stopping Server (PID: $SERVER_PID)..."
kill $SERVER_PID

exit 0
