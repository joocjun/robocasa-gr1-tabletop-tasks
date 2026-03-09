#!/bin/bash
##NOTE(SJ): Renames camera key in GR1 lerobot datasets from "camera_ego_left" to "ego_view"
## This is needed for the unified GR1 config which uses "ego_view" as the canonical camera key
## (matching the GR1 tabletop benchmark dataset).
##
## What it does per subdirectory (task or resolution):
##   1. Renames video dirs: videos/chunk-NNN/observation.images.camera_ego_left/
##                        → videos/chunk-NNN/observation.images.ego_view/
##   2. Updates meta/info.json: renames feature key observation.images.camera_ego_left → ego_view
##   3. Updates meta/modality.json: renames video key camera_ego_left → ego_view
##
## Usage:
##   bash scripts/rename_gr1_camera_key.sh --dry-run   # preview changes
##   bash scripts/rename_gr1_camera_key.sh              # execute changes

set -euo pipefail

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    echo "=== DRY RUN MODE — no changes will be made ==="
fi

# All GR1 lerobot datasets that have camera_ego_left
DATASETS=(
    "/fsx/ns1/datasets/egodex_RobotName.GR1_multi_egoview_camera_v6_lerobot/gr1"
    "/fsx/ns1/datasets/vitra_RobotName.GR1_multi_egoview_camera_v6_lerobot/gr1"
    "/fsx/ns1/datasets/egodex_RobotName.GR1_multi_egoview_camera_v6_inpainted_lerobot/gr1"
    "/fsx/ns1/datasets/vitra_RobotName.GR1_multi_egoview_camera_v6_inpainted_lerobot/gr1"
)

OLD_VIDEO_KEY="observation.images.camera_ego_left"
NEW_VIDEO_KEY="observation.images.ego_view"
OLD_MODALITY_KEY="camera_ego_left"
NEW_MODALITY_KEY="ego_view"

TOTAL_RENAMED=0
TOTAL_JSON_UPDATED=0

for DATASET_ROOT in "${DATASETS[@]}"; do
    if [[ ! -d "$DATASET_ROOT" ]]; then
        echo "SKIP: $DATASET_ROOT does not exist"
        continue
    fi

    echo ""
    echo "Processing: $DATASET_ROOT"

    for SUBDIR in "$DATASET_ROOT"/*/; do
        SUBDIR_NAME=$(basename "$SUBDIR")

        # 1. Rename video directories
        for CHUNK_DIR in "$SUBDIR"/videos/chunk-*/; do
            OLD_PATH="${CHUNK_DIR}${OLD_VIDEO_KEY}"
            NEW_PATH="${CHUNK_DIR}${NEW_VIDEO_KEY}"
            if [[ -d "$OLD_PATH" ]]; then
                if $DRY_RUN; then
                    echo "  RENAME: $OLD_PATH -> $NEW_PATH"
                else
                    mv "$OLD_PATH" "$NEW_PATH"
                fi
                TOTAL_RENAMED=$((TOTAL_RENAMED + 1))
            fi
        done

        # 2. Update meta/info.json
        INFO_JSON="$SUBDIR/meta/info.json"
        if [[ -f "$INFO_JSON" ]] && grep -q "$OLD_VIDEO_KEY" "$INFO_JSON"; then
            if $DRY_RUN; then
                echo "  UPDATE: $INFO_JSON (${OLD_VIDEO_KEY} -> ${NEW_VIDEO_KEY})"
            else
                python3 -c "
import json, sys
path = '$INFO_JSON'
with open(path) as f:
    data = json.load(f)
features = data.get('features', {})
old_key = '$OLD_VIDEO_KEY'
new_key = '$NEW_VIDEO_KEY'
if old_key in features:
    features[new_key] = features.pop(old_key)
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)
    print(f'  Updated: {path}')
else:
    print(f'  SKIP (key not found): {path}')
"
            fi
            TOTAL_JSON_UPDATED=$((TOTAL_JSON_UPDATED + 1))
        fi

        # 3. Update meta/modality.json
        MODALITY_JSON="$SUBDIR/meta/modality.json"
        if [[ -f "$MODALITY_JSON" ]] && grep -q "\"$OLD_MODALITY_KEY\"" "$MODALITY_JSON"; then
            if $DRY_RUN; then
                echo "  UPDATE: $MODALITY_JSON (${OLD_MODALITY_KEY} -> ${NEW_MODALITY_KEY})"
            else
                python3 -c "
import json
path = '$MODALITY_JSON'
with open(path) as f:
    data = json.load(f)
video = data.get('video', {})
old_key = '$OLD_MODALITY_KEY'
new_key = '$NEW_MODALITY_KEY'
if old_key in video:
    entry = video.pop(old_key)
    # Also update the original_key reference
    if 'original_key' in entry:
        entry['original_key'] = entry['original_key'].replace(old_key, new_key)
    video[new_key] = entry
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)
    print(f'  Updated: {path}')
else:
    print(f'  SKIP (key not found): {path}')
"
            fi
            TOTAL_JSON_UPDATED=$((TOTAL_JSON_UPDATED + 1))
        fi
    done
done

echo ""
echo "=== Summary ==="
echo "Video dirs renamed: $TOTAL_RENAMED"
echo "JSON files updated: $TOTAL_JSON_UPDATED"
if $DRY_RUN; then
    echo "(DRY RUN — no actual changes were made)"
    echo "Run without --dry-run to apply changes."
fi
