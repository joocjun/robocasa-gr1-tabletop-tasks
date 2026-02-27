#!/bin/bash
# Backfill launcher for incomplete evaluation runs.
# Scans result directories for missing task JSONs and re-submits only those tasks.
# Handles both flat (results/run_dir/) and nested (results/PT[...]/run_dir/) layouts.
#
# Usage:
#   bash examples/robocasa-gr1-tabletop-tasks/launch_backfill.sh [--dry-run]

set -euo pipefail
mkdir -p slurm-logs

BASE_PATH=$(pwd)
VENV_PATH=${BASE_PATH}/.venv
RESULTS_DIR="examples/robocasa-gr1-tabletop-tasks/results"

# Both checkpoint base directories (from-scratch and from-pretrain finetunes)
CHECKPOINT_BASES=(
    "finetune_checkpoints/gr1_tabletop"
    "finetune_from_pretrain_checkpoints/gr1_tabletop"
)

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    echo "=== DRY RUN MODE ==="
fi

# The 24 expected task basenames (index order matches eval_gr1_slurm.sh TASKS array)
EXPECTED_JSONS=(
    "PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_Env.json"
    "PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_Env.json"
    "PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_Env.json"
    "PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env.json"
    "PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env.json"
    "PnPWineToCabinetClose_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromCuttingboardToPotSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromPlacematToBasketSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromPlacematToPlateSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromPlateToPanSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromTrayToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromTrayToPotSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env.json"
    "PosttrainPnPNovelFromTrayToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_Env.json"
)

# Collect all run directories (handles both flat and nested layouts)
run_dirs=()
for entry in "$RESULTS_DIR"/*/; do
    entry="${entry%/}"
    # Check if this directory itself contains task JSONs
    has_jsons=false
    for json in "${EXPECTED_JSONS[@]}"; do
        if [[ -f "$entry/$json" ]]; then
            has_jsons=true
            break
        fi
    done

    if [[ "$has_jsons" == true ]]; then
        # Flat layout: results/run_dir/
        run_dirs+=("$entry")
    else
        # Nested layout: results/group_dir/run_dir/ — scan subdirectories
        for sub in "$entry"/*/; do
            sub="${sub%/}"
            [[ -d "$sub" ]] && run_dirs+=("$sub")
        done
    fi
done

# Helper: resolve MODEL_PATH from experiment name and checkpoint name
resolve_model_path() {
    local experiment_name="$1"
    local checkpoint_name="$2"

    for ckpt_base in "${CHECKPOINT_BASES[@]}"; do
        if [[ ! -d "$ckpt_base" ]]; then
            continue
        fi
        # Search: {ckpt_base}/{ft_name}/{slurm_id}/{experiment_name}/{checkpoint_name}
        for ft_dir in "$ckpt_base"/*/; do
            ft_dir="${ft_dir%/}"
            [[ -d "$ft_dir" ]] || continue
            for slurm_id_dir in "$ft_dir"/*/; do
                slurm_id_dir="${slurm_id_dir%/}"
                [[ -d "$slurm_id_dir" ]] || continue
                local candidate="$slurm_id_dir/$experiment_name/$checkpoint_name"
                if [[ -d "$candidate" ]]; then
                    echo "$candidate"
                    return 0
                fi
            done
        done
    done
    return 1
}

total_dirs=0
incomplete_dirs=0
total_missing_tasks=0
submitted_jobs=0

for run_dir in "${run_dirs[@]}"; do
    dir_name=$(basename "$run_dir")
    total_dirs=$((total_dirs + 1))

    # Skip if report already exists (fully complete)
    if [[ -f "$run_dir/eval_report.md" ]]; then
        continue
    fi

    # Find missing task indices
    missing_indices=()
    for i in "${!EXPECTED_JSONS[@]}"; do
        if [[ ! -f "$run_dir/${EXPECTED_JSONS[$i]}" ]]; then
            missing_indices+=("$i")
        fi
    done

    # Skip if nothing is missing (report just hasn't been generated yet)
    if [[ ${#missing_indices[@]} -eq 0 ]]; then
        continue
    fi

    incomplete_dirs=$((incomplete_dirs + 1))
    total_missing_tasks=$((total_missing_tasks + ${#missing_indices[@]}))

    # Parse result dir name to extract experiment name and checkpoint name.
    # Format: {EXPERIMENT_NAME}_{CHECKPOINT_NAME}_{DATE}_{TIME}_{SEED}
    # CHECKPOINT_NAME is always "checkpoint-NNNNN"
    if [[ "$dir_name" =~ ^(.+)_(checkpoint-[0-9]+)_([0-9]{4}-[0-9]{2}-[0-9]{2}_.+)$ ]]; then
        EXPERIMENT_NAME="${BASH_REMATCH[1]}"
        CHECKPOINT_NAME="${BASH_REMATCH[2]}"
    else
        echo "WARNING: Could not parse directory name: $dir_name, skipping"
        continue
    fi

    # Resolve MODEL_PATH across all checkpoint bases
    MODEL_PATH=$(resolve_model_path "$EXPERIMENT_NAME" "$CHECKPOINT_NAME") || true

    if [[ -z "$MODEL_PATH" || ! -d "$MODEL_PATH" ]]; then
        echo "WARNING: Checkpoint not found for $EXPERIMENT_NAME/$CHECKPOINT_NAME, skipping $dir_name"
        continue
    fi

    # Extract embodiment tag from experiment name
    EMBODIMENT_TAG=$(echo "$EXPERIMENT_NAME" | sed 's/.*_ET\(.*\)_OP.*/\1/')
    if [[ -z "$EMBODIMENT_TAG" || "$EMBODIMENT_TAG" == "$EXPERIMENT_NAME" ]]; then
        EMBODIMENT_TAG="GR1"
    fi

    # Build comma-separated array spec for sbatch
    ARRAY_SPEC=$(IFS=,; echo "${missing_indices[*]}")

    echo "[$dir_name] Missing ${#missing_indices[@]} tasks (indices: $ARRAY_SPEC)"

    if [[ "$DRY_RUN" == true ]]; then
        echo "  Would submit: sbatch --array=$ARRAY_SPEC MODEL_PATH=$MODEL_PATH RESULT_DIR=$run_dir EMBODIMENT_TAG=$EMBODIMENT_TAG"
        continue
    fi

    # Clean up empty video dirs from previous failed attempts
    for idx in "${missing_indices[@]}"; do
        task_name="${EXPECTED_JSONS[$idx]%.json}"
        video_dir="$run_dir/videos/$task_name"
        if [[ -d "$video_dir" ]]; then
            rm -rf "$video_dir"
        fi
    done

    # Submit backfill array job
    export MODEL_PATH="$MODEL_PATH"
    export RESULT_DIR="$run_dir"
    export EMBODIMENT_TAG="$EMBODIMENT_TAG"
    export BASE_PATH="$BASE_PATH"
    export VENV_PATH="$VENV_PATH"

    JOB_ID=$(sbatch -p l40s-gpu --parsable --export=ALL --array="$ARRAY_SPEC" \
        examples/robocasa-gr1-tabletop-tasks/eval_gr1_slurm.sh)
    JOB_ID=$(echo "$JOB_ID" | cut -d';' -f1)

    if [[ -z "$JOB_ID" ]]; then
        echo "  ERROR: Failed to submit job for $dir_name"
        continue
    fi

    echo "  Submitted job $JOB_ID (array=$ARRAY_SPEC)"
    submitted_jobs=$((submitted_jobs + 1))

    # Submit report job dependent on backfill completion
    DEP_STR="afterany"
    for idx in "${missing_indices[@]}"; do
        DEP_STR+=":${JOB_ID}_${idx}"
    done

    REPORT_JOB_ID=$(sbatch -p l40s-gpu --parsable --dependency="$DEP_STR" --export=ALL \
        examples/robocasa-gr1-tabletop-tasks/finalize_report_slurm.sh)
    REPORT_JOB_ID=$(echo "$REPORT_JOB_ID" | cut -d';' -f1)

    if [[ -n "$REPORT_JOB_ID" ]]; then
        echo "  Report job $REPORT_JOB_ID (depends on $JOB_ID)"
    fi
done

echo ""
echo "=== Summary ==="
echo "Total result dirs: $total_dirs"
echo "Incomplete dirs:   $incomplete_dirs"
echo "Missing tasks:     $total_missing_tasks"
echo "Jobs submitted:    $submitted_jobs"
