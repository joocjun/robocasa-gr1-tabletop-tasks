# Plan: Unified Embodiment Configs

**Branch:** `feat/unified-embodiment-configs`
**Goal:** Unify modality configs per robot so all data sources for the same robot share a single embodiment tag, enabling cross-dataset transfer through shared action head projector weights.

---

## Background

Currently, different data sources for the same robot use different embodiment tags:
- **GR1:** `GR1` (tabletop sim), `GR1_HUMAN` (egodex/vitra human retargeting), `NEW_EMBODIMENT` (tabletop alt)
- **ALLEX:** `NEW_EMBODIMENT` (sim/real teleop), `ALLEX_HUMAN` (egodex/vitra human retargeting)

Different tags = different `CategorySpecificMLP` slots = **no weight sharing** between datasets for the same robot. Since `random_diffusion=True` reinitializes action head weights anyway, the pretrained slot index doesn't matter — we just need consistency.

### How action_mask works

The model has fixed `max_action_dim=29` and `max_action_horizon`. Every sample is padded to these maximums:

```
Raw data:  [16 timesteps, 25 joints]
Pad dims:  [16, 25] -> [16, 29]  (4 zero columns appended)
Pad time:  [16, 29] -> [40, 29]  (24 zero rows appended)

action_mask:
  [0:16, 0:25] = 1   <- real data, contributes to loss
  [0:16, 25:29] = 0  <- padded dims, ignored in loss
  [16:40, :]    = 0   <- padded timesteps, ignored in loss

Loss: MSE * action_mask, normalized by action_mask.sum()
```

**Current limitation:** The processor assumes ALL `modality_keys` exist in the data. Missing joint groups (e.g., no `neck` in tabletop) or missing cameras (mono data with stereo config) will crash with KeyError/AssertionError. We need to add graceful handling.

### Dataset investigation results

**GR1 joint dims** (from modality.json — same across tabletop and egodex/vitra):
- left_arm: 7, right_arm: 7, left_hand: 6, right_hand: 6, neck: 3, waist: 3
- Also has left_leg: 6, right_leg: 6 (not used in upper-body configs)
- Total upper-body: 32 dims

**ALLEX joint dims** (from modality.json):
- right_arm_joints: 7, left_arm_joints: 7, right_hand_joints: 15, left_hand_joints: 15, neck_joints: 2, waist_joints: 2
- Total: 48 dims

**Key finding:** ALL GR1 datasets (including tabletop) have ALL 8 joint groups in the data.
The tabletop config was just *choosing* not to use `neck`. So with the unified config
including all 6 upper-body groups, **no zero-padding of missing joints is needed for GR1**.

**Camera keys in actual datasets:**
- `gr1_mg_gr00t_2400` (tabletop): `observation.images.ego_view`
- `egodex/vitra GR1`: `observation.images.camera_ego_left`
- `egodex/vitra ALLEX`: `observation.images.camera_ego_left` (mono only)
- ALLEX sim/real teleop: `camera_ego_left` + `camera_ego_right` (stereo)

---

## Decisions Made

| Decision | GR1 | ALLEX |
|---|---|---|
| **Embodiment tag** | `GR1` (slot 20) | `ALLEX_HUMAN` (slot 6) |
| **Camera** | `ego_view` (mono) | `camera_ego_left` + `camera_ego_right` (stereo) |
| **Action repr** | Relative (waist=absolute) | Absolute |
| **Action horizon** | 16 | 40 |
| **Joint groups** | 6 (left_arm, right_arm, left_hand, right_hand, neck, waist) | 6 (*_joints naming) |
| **sin_cos_embedding** | Yes | No |
| **Language key** | `task` | `annotation.human.task_description` |

### Dataset → Config Compatibility Matrix

**GR1 unified config (`ego_view`, 6 joints with neck):**

| Dataset | Camera status | Missing joints | Language key |
|---|---|---|---|
| GR1 tabletop | `ego_view` (native) | None (data has neck, old config just ignored it) | `task` (native) |
| Egodex GR1 | **Renamed on disk**: `camera_ego_left` → `ego_view` | None (has all 6) | `task` (native) |
| Vitra GR1 | **Renamed on disk**: `camera_ego_left` → `ego_view` | None (has all 6) | `task` (native) |

**ALLEX unified config (`camera_ego_left` + `camera_ego_right`, 6 joints):**

| Dataset | Camera status | Missing joints | Language key |
|---|---|---|---|
| ALLEX sim/real teleop | Stereo (native) | None | `annotation.human.task_description` (native) |
| Egodex ALLEX | **Mono only** — missing `camera_ego_right`, processor skips it | None | `annotation.human.task_description` (native) |
| Vitra ALLEX | **Mono only** — missing `camera_ego_right`, processor skips it | None | `annotation.human.task_description` (native) |

---

## TODO

### Phase 1: Core code changes

- [x] **1.1** Add `expected_dims` field to `ModalityConfig` in `gr00t/data/types.py`
  - Dict mapping modality_key → expected dimension count
  - Used by processor to zero-pad missing joint groups at the correct width
  - Validated in `__post_init__` to ensure all modality_keys are covered
  - Added `##NOTE(SJ)` explanation

- [x] **1.2** `processing_gr00t_n1d6.py` — Handle missing camera views in `_get_vlm_inputs`
  - When a view in `image_keys` is not present in the data, skip it instead of asserting
  - The VLM naturally handles variable image counts (1 vs 2 images = different token counts)
  - Add `##NOTE(SJ)` explaining the change
  - **File:** `gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py`, lines ~407-433

- [x] **1.3** `processing_gr00t_n1d6.py` — Handle missing joint groups in action/state concatenation
  - When a joint group key in `modality_keys` is not in `normalized_actions`, use `expected_dims`
    to insert zeros at the correct position and set `action_mask=0`
  - Same logic for state concatenation
  - Add `##NOTE(SJ)` explaining the change
  - **File:** `gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py`, lines ~309-361
  - **Note:** For current GR1 datasets this is NOT needed (all have all joints), but
    it's the correct general solution for future datasets or configs that truly lack groups

### Phase 2: Dataset fixes (on disk)

- [x] **2.1** Rename GR1 camera key on disk: `camera_ego_left` → `ego_view`
  - Script: `scripts/rename_gr1_camera_key.sh`
  - Renames video dirs, updates info.json and modality.json
  - Affects 4 dataset roots, 233 subdirectories, 783 video dirs, 466 JSON files
  - **Datasets affected:**
    - `/fsx/ns1/datasets/egodex_RobotName.GR1_multi_egoview_camera_v6_lerobot/gr1` (113 tasks)
    - `/fsx/ns1/datasets/vitra_RobotName.GR1_multi_egoview_camera_v6_lerobot/gr1` (3 resolutions)
    - `/fsx/ns1/datasets/egodex_RobotName.GR1_multi_egoview_camera_v6_inpainted_lerobot/gr1` (113 tasks)
    - `/fsx/ns1/datasets/vitra_RobotName.GR1_multi_egoview_camera_v6_inpainted_lerobot/gr1` (4 resolutions)
  - **WARNING:** This will break old configs that reference `camera_ego_left` for GR1 data
    (e.g., `gr1_config.py` with `GR1_HUMAN` tag). Old configs must be updated or retired.
  - Run: `bash scripts/rename_gr1_camera_key.sh --dry-run` first, then without `--dry-run`

### Phase 3: Unified modality configs

- [x] **3.1** Created `configs/unified_gr1_config.py`
  - Camera: `ego_view` (mono)
  - 6 joint groups with `expected_dims`: left_arm(7), right_arm(7), left_hand(6), right_hand(6), neck(3), waist(3)
  - Action: relative (waist=absolute), horizon=16
  - State: sin_cos_embedding on all 6 groups
  - Language: `task`
  - Registered with `EmbodimentTag.GR1`

- [x] **3.2** Created `configs/unified_allex_config.py`
  - Camera: `camera_ego_left, camera_ego_right` (stereo)
  - 6 joint groups with `expected_dims`: right_arm_joints(7), left_arm_joints(7), right_hand_joints(15), left_hand_joints(15), neck_joints(2), waist_joints(2)
  - Action: absolute, horizon=40
  - State: no sin_cos_embedding
  - Language: `annotation.human.task_description`
  - Registered with `EmbodimentTag.ALLEX_HUMAN`

### Phase 4: Training pipeline updates

- [x] **4.1** Update `runner/pretrain/make_config.py`
  - Add `unified_gr1` and `unified_allex` to `MODALITY_CONFIG_PATHS`
  - Change `DATASET_INFO` embodiment tags:
    - `egodex_gr1` → `gr1` (was `gr1_human`)
    - `vitra_gr1` → `gr1` (was `gr1_human`)
    - `gr1_tabletop` → `gr1` (already correct)
    - `egodex_allex` → `allex_human` (already correct)
    - `vitra_allex` → `allex_human` (already correct)
  - Add `##NOTE(SJ)` explaining changes

- [x] **4.2** Update finetuning scripts
  - `runner/finetune/allex_car_ck40_abs.sh` → use unified ALLEX config + `--embodiment-tag ALLEX_HUMAN`
  - `runner/finetune/gr1/finetune_gr1_tabletop_from_pretrain.sh` → use unified GR1 config + `--embodiment-tag GR1`
  - Add `##NOTE(SJ)` explaining changes

- [x] **4.3** Verify eval pipeline compatibility
  - `examples/robocasa-gr1-tabletop-tasks/launch_eval.sh` parses `_ET<tag>_` from experiment name
  - Confirm `ETGR1` works correctly with the unified config
  - The policy's `_remap_observation_keys` may need updating if camera key changed

### Phase 5: Testing & Validation

- [ ] **5.1** Smoke test: load unified GR1 config + process a sample from each dataset
- [ ] **5.2** Smoke test: load unified ALLEX config + process a mono sample (missing right camera)
- [ ] **5.3** Integration test: short pretrain with mixed GR1 datasets under unified tag
- [ ] **5.4** Integration test: short pretrain with mixed ALLEX datasets under unified tag

---

## Open Questions

1. **ALLEX joint ordering:** ALLEX configs list `right_arm` before `left_arm`, while GR1 lists `left_arm` first. Within each robot's unified config this is fine (consistent ordering), but worth noting.
2. **Old config cleanup:** After rename, old per-source configs (`gr1_config.py`, `gr1_tabletop_config.py`, `human_allex.py`, etc.) should be deprecated or removed to avoid confusion.
3. **Existing pretrained checkpoints:** Models pretrained with old configs/tags will have projector weights at the old slot indices. Finetuning from those checkpoints with unified tags means using different (potentially randomly initialized) projector slots.
