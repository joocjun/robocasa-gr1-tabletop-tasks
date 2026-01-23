#!/bin/bash
# ALLEX GR00T N1.6 Server Launcher
#
# This script handles config registration before starting the server.
#
# Usage:
#   ./scripts/run_allex_server.sh replay [port]           # Replay mode (test pipeline)
#   ./scripts/run_allex_server.sh model ABS [port]        # Model inference (ABS checkpoint)
#   ./scripts/run_allex_server.sh model REL [port]        # Model inference (REL checkpoint)
#
# Examples:
#   ./scripts/run_allex_server.sh replay                  # Start replay server on port 5555
#   ./scripts/run_allex_server.sh replay 5556             # Start replay server on port 5556
#   ./scripts/run_allex_server.sh model ABS               # Start model server with ABS checkpoint
#   ./scripts/run_allex_server.sh model REL 5556          # Start model server with REL on port 5556
#
# Environment:
#   DATASET_PATH    Override default dataset path
#   CKPT_ABS        Override default ABS checkpoint path
#   CKPT_REL        Override default REL checkpoint path
#   DEVICE          Override GPU device (default: cuda:0)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
CONFIG_DIR="$ROOT_DIR/configs"

# Default paths (can be overridden by environment variables)
DATASET_PATH="${DATASET_PATH:-/home/tim/code/real-allex-test/dataset/20260108_185259_cube_box_lerobot}"
CKPT_ABS="${CKPT_ABS:-/home/tim/code/real-allex-test/X31/ckpts/jaehyunkang_n16_allex_cube_box_ck40_abs}"
CKPT_REL="${CKPT_REL:-/home/tim/code/real-allex-test/X31/ckpts/jaehyunkang_n16_allex_cube_box_ck40_rel}"
DEVICE="${DEVICE:-cuda:0}"

# Parse arguments
MODE="${1:-replay}"
if [ "$MODE" = "replay" ]; then
    PORT="${2:-5555}"
else
    CKPT_TYPE="${2:-ABS}"
    PORT="${3:-5555}"
fi

cd "$ROOT_DIR"

echo "========================================"
echo "ALLEX GR00T N1.6 Server"
echo "========================================"
echo "Mode: $MODE"
echo "Port: $PORT"

if [ "$MODE" = "replay" ]; then
    echo "Dataset: $DATASET_PATH"
    echo ""
    echo "Config: allex_egostereo_ck40_config (RELATIVE)"
    echo "Execution horizon: 8"
    echo "========================================"

    # For replay mode, we need to import config first to register it
    PYTHONPATH="$CONFIG_DIR:$PYTHONPATH" uv run python -c "
import sys
sys.path.insert(0, '$CONFIG_DIR')
import allex_egostereo_ck40_config  # Registers to NEW_EMBODIMENT

from gr00t.eval.run_gr00t_server import main, ServerConfig
from gr00t.data.embodiment_tags import EmbodimentTag

config = ServerConfig(
    dataset_path='$DATASET_PATH',
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
    host='0.0.0.0',
    port=$PORT,
    execution_horizon=8,
    strict=False,
)
main(config)
"

elif [ "$MODE" = "model" ]; then
    if [ "$CKPT_TYPE" = "ABS" ]; then
        CKPT_PATH="$CKPT_ABS"
        echo "Action mode: ABSOLUTE"
    elif [ "$CKPT_TYPE" = "REL" ]; then
        CKPT_PATH="$CKPT_REL"
        echo "Action mode: RELATIVE"
    else
        echo "ERROR: Unknown checkpoint type: $CKPT_TYPE"
        echo "Usage: $0 model [ABS|REL] [port]"
        exit 1
    fi

    if [ ! -d "$CKPT_PATH" ]; then
        echo "ERROR: Checkpoint not found: $CKPT_PATH"
        exit 1
    fi

    echo "Checkpoint: $CKPT_PATH"
    echo "Device: $DEVICE"
    echo "========================================"

    uv run python gr00t/eval/run_gr00t_server.py \
        --model-path "$CKPT_PATH" \
        --embodiment-tag NEW_EMBODIMENT \
        --device "$DEVICE" \
        --host 0.0.0.0 \
        --port "$PORT"
else
    echo "ERROR: Unknown mode: $MODE"
    echo ""
    echo "Usage: $0 [replay|model] [options]"
    echo ""
    echo "Modes:"
    echo "  replay [port]        Start replay server using dataset actions"
    echo "  model [ABS|REL] [port]  Start model server with specified checkpoint"
    echo ""
    echo "Examples:"
    echo "  $0 replay            # Replay mode on port 5555"
    echo "  $0 model ABS         # Model with ABS checkpoint on port 5555"
    echo "  $0 model REL 5556    # Model with REL checkpoint on port 5556"
    exit 1
fi
