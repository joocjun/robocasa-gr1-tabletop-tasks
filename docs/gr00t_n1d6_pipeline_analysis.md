# GR00T N1.6 Data & Inference Pipeline Analysis

This document analyzes how relative action is calculated in GR00T N1.6 and documents the key differences compared to N1.5 in the data/inference pipeline.

## Table of Contents

1. [Relative Action Calculation](#1-relative-action-calculation)
2. [N1.5 vs N1.6 Data Pipeline Comparison](#2-n15-vs-n16-data-pipeline-comparison)
3. [Inference Pipeline Flow](#3-inference-pipeline-flow)
4. [Key Files Reference](#4-key-files-reference)

---

## 1. Relative Action Calculation

### 1.1 Action Key ↔ State Key Mapping

The `ActionConfig`'s `state_key` field determines the mapping between action keys and their corresponding state keys:

```python
# gr00t/data/types.py
@dataclass
class ActionConfig:
    rep: ActionRepresentation      # RELATIVE or ABSOLUTE
    type: ActionType               # EEF or NON_EEF
    format: ActionFormat           # DEFAULT, XYZ_ROT6D, etc.
    state_key: str | None = None   # ← This field is key!
```

**Mapping Rules**:
- If `state_key` is specified → use that state key
- If `state_key` is `None` → use the same name as the action key

**Example** (from `gr00t/configs/data/embodiment_configs.py`):
```python
# Implicit mapping (action key = state key)
ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)

# Explicit mapping (BEHAVIOR_R1_PRO)
ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT,
             state_key="arm_left_qpos")  # action "left_arm" → state "arm_left_qpos"
```

### 1.2 Relative Action Calculation Location

#### Training (Data Pipeline)

- **File**: `gr00t/data/state_action/state_action_processor.py` (lines 294-380)
- **Method**: `apply_action()`
- **Calculation**: `relative_action = action - reference_state[-1]`

#### Inference (Policy Pipeline)

- **File**: `gr00t/data/state_action/state_action_processor.py` (lines 382-487)
- **Method**: `unapply_action()`
- **Calculation**: `absolute_action = reference_state[-1] + relative_action`

### 1.3 Mathematical Transformation

#### Joint Space (NON_EEF)

```python
# Training: absolute → relative
relative_joints = action.joints - reference_state.joints

# Inference: relative → absolute
absolute_joints = reference_state.joints + relative_joints
```

#### End-Effector Space (EEF)

```python
# Training: T_relative = T_reference^{-1} @ T_absolute
# Inference: T_absolute = T_reference @ T_relative
```

For end-effector poses, the transformation involves SE(3) operations:
- The reference frame is the last state in the observation window
- Relative actions are expressed in this local frame
- Converting back to absolute requires composing the transformations

---

## 2. N1.5 vs N1.6 Data Pipeline Comparison

| Aspect | N1.5 | N1.6 |
|--------|------|------|
| **Dataset Structure** | Single `dataset.py` (1251 lines) | Modularized: `lerobot_episode_loader.py`, `sharded_single_step_dataset.py`, `sharded_mixture_dataset.py` |
| **Data Unit** | Episode-level | **Step-level** (per timestep) |
| **Sharding** | None | **Balanced sharding** (default 1024 steps/shard) |
| **State Normalization** | Transform-based | **StateActionProcessor** (3 strategies) |
| **Action Representation** | Absolute only | **Relative + Absolute** (configurable) |
| **Statistics Files** | 1 file: `stats.json` | **2 files**: `stats.json` + `relative_stats.json` |
| **Distributed Training** | Limited | **Full support** (multi-GPU/node) |
| **Video Backend** | Fixed (decord) | **Configurable** (torchcodec default) |

### 2.1 Key N1.6 Improvements

1. **State-Relative Action Prediction**: Predicts relative values from current state instead of absolute coordinates
2. **Sharded Dataloader**: Optimized for large-scale dataset processing
3. **Background Shard Caching**: Reduces I/O blocking
4. **Flexible Action Config**: Different representation per joint group is possible

### 2.2 Statistics Files

N1.6 maintains two statistics files:

- **`stats.json`**: Statistics for absolute values
- **`relative_stats.json`**: Statistics for relative action values (used when `ActionRepresentation.RELATIVE`)

This dual-statistics approach allows proper normalization regardless of action representation choice.

### 2.3 Normalization Strategies

The `StateActionProcessor` supports three normalization strategies:

1. **MIN_MAX**: Scale to [-1, 1] using min/max bounds
2. **MEAN_STD**: Z-score normalization using mean and std
3. **NONE**: No normalization

---

## 3. Inference Pipeline Flow

```
┌─────────────────────────────────────────────────────────────┐
│  1. Observation Input                                        │
│     ├─ video: (B, T, H, W, 3)                               │
│     ├─ state: (B, T, D_state)  ← current robot state        │
│     └─ language: task instruction                            │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  2. Model Inference (DiT)                                    │
│     Output: normalized_action (B, T_action, D_action)        │
│     → Normalized RELATIVE action in [-1, 1] range           │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  3. Action Decoding (processor.decode_action)               │
│     a) Split: Separate concatenated action by joint group   │
│     b) Unnormalize: Remove normalization (physical units)   │
│     c) Relative → Absolute conversion:                      │
│        absolute[t] = current_state[-1] + relative[t]        │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  4. Executable Actions                                       │
│     Dict: {"joint_key": (B, T_action, D_joint), ...}        │
│     → Send to robot controller                               │
└─────────────────────────────────────────────────────────────┘
```

### 3.1 Detailed Decoding Process

The `decode_action` method in `StateActionProcessor` performs:

1. **Split by Key**: The concatenated model output is split based on action configuration dimensions
2. **Per-Key Processing**:
   - Unnormalize using the appropriate statistics (relative_stats for RELATIVE actions)
   - Convert from ActionChunk back to raw tensors
3. **Unapply Relative Transform**: For RELATIVE actions, add the reference state (last observation state)
4. **Return Dictionary**: Keys are action names, values are absolute action tensors

### 3.2 Code Path

```python
# gr00t/policy/gr00t_policy.py
def get_action(self, observation):
    # 1. Preprocess observation
    model_input = self.processor.preprocess(observation)

    # 2. Model forward pass (returns normalized relative actions)
    normalized_actions = self.model.predict(model_input)

    # 3. Decode actions (unnormalize + relative→absolute)
    actions = self.processor.decode_action(
        normalized_actions,
        observation["state"]  # reference state for relative→absolute
    )

    return actions
```

---

## 4. Key Files Reference

| File | Role |
|------|------|
| `gr00t/data/types.py` | ActionConfig, ActionRepresentation definitions |
| `gr00t/configs/data/embodiment_configs.py` | Robot-specific action config examples |
| `gr00t/data/state_action/state_action_processor.py` | Core Relative ↔ Absolute conversion |
| `gr00t/data/state_action/action_chunking.py` | Action chunk operations (addition/transformation) |
| `gr00t/data/state_action/pose.py` | JointPose, EndEffectorPose classes |
| `gr00t/data/dataset/lerobot_episode_loader.py` | Episode data loading |
| `gr00t/data/dataset/sharded_single_step_dataset.py` | Step-level dataset |
| `gr00t/data/dataset/sharded_mixture_dataset.py` | Multi-embodiment mixing |
| `gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py` | Model preprocessing/postprocessing |
| `gr00t/policy/gr00t_policy.py` | Policy inference entry point |

---

## 5. Configuration Examples

### 5.1 LIBERO Configuration

```python
# From examples/LIBERO/modality.json
{
    "action": {
        "arm_joint": {
            "rep": "RELATIVE",
            "type": "NON_EEF",
            "format": "DEFAULT"
        },
        "gripper": {
            "rep": "ABSOLUTE",
            "type": "NON_EEF",
            "format": "DEFAULT"
        }
    }
}
```

### 5.2 GR1 Humanoid Configuration

```python
# Dual-arm configuration with relative joint control
{
    "action": {
        "left_arm": {
            "rep": "RELATIVE",
            "type": "NON_EEF",
            "format": "DEFAULT",
            "state_key": "left_arm"  # implicit: same name
        },
        "right_arm": {
            "rep": "RELATIVE",
            "type": "NON_EEF",
            "format": "DEFAULT"
        },
        "left_gripper": {
            "rep": "ABSOLUTE",
            "type": "NON_EEF",
            "format": "DEFAULT"
        }
    }
}
```

---

## 6. Summary

The key insight of N1.6's relative action approach is:

1. **Training**: Actions are converted from absolute to relative (w.r.t. last observed state) before normalization and model input
2. **Inference**: Model outputs normalized relative actions, which are unnormalized and then converted back to absolute actions using the current robot state

This approach provides several benefits:
- **Generalization**: Model learns state-conditioned deltas rather than absolute positions
- **Safety**: Smaller action magnitudes reduce catastrophic predictions
- **Transfer**: Easier to transfer between similar embodiments

The modular architecture (StateActionProcessor, ActionConfig) makes it easy to configure different action representations per joint group, enabling flexible deployment across various robot platforms.
