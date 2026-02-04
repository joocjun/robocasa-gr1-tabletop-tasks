#!/bin/bash
#
# =============================================================================
# generate_rel_stats.sh - Pre-generate relative dataset statistics before training
# =============================================================================
#
# This script generates relative_stats.json files for datasets before distributed
# training starts. This avoids NCCL timeout issues that occur when rank 0
# generates stats while other ranks wait at a barrier.
#
# USAGE:
#   ./runner/pretrain/generate_rel_stats.sh [OPTIONS] [config1.yaml] [config2.yaml] ...
#
# OPTIONS:
#   --workers N   Number of parallel workers (default: 8)
#   --force       Force regeneration even if relative_stats.json exists
#   --dry-run     Show what would be processed without actually doing it
#   --help, -h    Show this help message
#
# EXAMPLES:
#
#   # 1. Process only vitra dataset
#   ./runner/pretrain/generate_rel_stats.sh runner/pretrain/vitra_relative_dataset.yaml
#
#   # 2. Process only egodex dataset with 16 workers
#   ./runner/pretrain/generate_rel_stats.sh --workers 16 runner/pretrain/egodex_relative_dataset.yaml
#
#   # 3. Force regenerate all relative stats
#   ./runner/pretrain/generate_rel_stats.sh --force runner/pretrain/vitra_relative_dataset.yaml
#
#   # 4. Check what needs processing (dry-run, no changes made)
#   ./runner/pretrain/generate_rel_stats.sh --dry-run runner/pretrain/vitra_relative_dataset.yaml
#
#   # 5. No arguments = process default relative configs
#   ./runner/pretrain/generate_rel_stats.sh
#
# SLURM SUBMISSION:
#
#   # Submit as a batch job for vitra only
#   sbatch --job-name=gen-rel-stats-vitra \
#          --partition=h100 \
#          --cpus-per-task=32 \
#          --mem=64G \
#          runner/pretrain/generate_rel_stats.sh --workers 16 runner/pretrain/vitra_relative_dataset.yaml
#
# OUTPUT:
#   - Progress bar showing completed/total datasets
#   - Summary showing: newly generated, skipped (already exists), failed
#   - Creates meta/relative_stats.json in each dataset directory
#
# =============================================================================

set -e

# Parse arguments
NUM_WORKERS=$(( $(nproc) * 80 / 100 ))
DRY_RUN=0
FORCE=0
CONFIG_FILES=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --force)
            FORCE=1
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS] [config1.yaml] [config2.yaml] ..."
            echo ""
            echo "Options:"
            echo "  --workers N   Number of parallel workers (default: 8)"
            echo "  --force       Force regeneration even if relative_stats.json exists"
            echo "  --dry-run     Show what would be processed without doing it"
            echo ""
            echo "If no config files are specified, processes default relative dataset configs."
            exit 0
            ;;
        -*)
            echo "Unknown option: $1"
            exit 1
            ;;
        *)
            # Positional argument - treat as config file
            CONFIG_FILES+=("$1")
            shift
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Activate the virtual environment
source "$PROJECT_ROOT/.venv/bin/activate"

cd "$PROJECT_ROOT"

echo "============================================"
echo "Generating relative dataset statistics (parallel)"
echo "Project root: $PROJECT_ROOT"
echo "Workers: $NUM_WORKERS"
if [ "$DRY_RUN" -eq 1 ]; then
    echo "Mode: DRY RUN (no changes will be made)"
fi
if [ "$FORCE" -eq 1 ]; then
    echo "Mode: FORCE (regenerate even if exists)"
fi
if [ ${#CONFIG_FILES[@]} -gt 0 ]; then
    echo "Config files: ${CONFIG_FILES[*]}"
else
    echo "Config files: (default: relative dataset configs)"
fi
echo "============================================"

# Build Python command arguments
PYTHON_ARGS="--workers $NUM_WORKERS"
if [ "$DRY_RUN" -eq 1 ]; then
    PYTHON_ARGS="$PYTHON_ARGS --dry-run"
fi
if [ "$FORCE" -eq 1 ]; then
    PYTHON_ARGS="$PYTHON_ARGS --force"
fi

# Run the Python script (separate file to support multiprocessing with spawn)
python3 "$SCRIPT_DIR/generate_rel_stats.py" $PYTHON_ARGS "${CONFIG_FILES[@]}"

echo ""
echo "============================================"
echo "Relative stats generation complete!"
echo "============================================"
