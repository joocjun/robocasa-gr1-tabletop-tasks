# Environment Stabilization Modes

After every `env.reset()`, the server runs a configurable number of **stabilization steps** to let the physics engine settle before the policy begins acting. This document describes the four available strategies for computing the action used during those steps.

## Overview

| Mode | Description | Requires data file? | Two-phase reset? |
|---|---|---|---|
| `CURRENT_POSITION` | Mirror current joint positions back as actions (keep-alive) | No | No |
| `DATASET_ACTION` | Replay a fixed action vector loaded from a `.npz` file | Yes (`action` key) | No |
| `DATASET_STATE` | Replay a fixed state vector loaded from a `.npz` file | Yes (`state` key) | No |
| `POLICY_ACTION` | Use the first action predicted by the policy on the initial observation | No | Yes |

## Configuration

Both options are on the server's `AllexEnvServerConfig` dataclass (CLI flags via `tyro`):

| Flag | Type | Default | Description |
|---|---|---|---|
| `--stabilization-mode` | `str` (enum) | `CURRENT_POSITION` | Which strategy to use |
| `--stabilization-data-path` | `str \| None` | `None` | Path to a `.npz` file (required for `dataset_action` / `dataset_state`) |

These are in addition to the existing `--reset-stabilization-steps` flag that controls *how many* steps to run (default 10).

## Mode Details

### `CURRENT_POSITION` (default)

The server reads the robot's current joint positions from the observation and feeds them back as the action for every stabilization step. This is a "hold still" strategy.

**When to use:** General-purpose default. Good when you just need the physics to settle without moving the robot.

**Server command:**
```bash
python server_v2.py --stabilization-mode CURRENT_POSITION
```

No changes needed on the client or eval script -- this is the existing behavior.

---

### `DATASET_ACTION`

The server loads a pre-recorded action vector from a `.npz` file and replays it for every stabilization step. The vector should be a flat 48-dimensional array in **ALLEX action-space ordering** (the same ordering used by the policy/client, not Isaac ordering).

**When to use:** When you have a known "good" starting action from a demonstration dataset (e.g., the first action of a recorded trajectory).

**Preparing the data file:**

Use the extraction script to pull the first action/state from a LeRobot dataset:

```bash
# Extract from the first episode, first timestep (default)
python scripts/extract_stabilization_data.py \
    --dataset-path /path/to/lerobot_dataset \
    --output stabilization_data.npz

# Extract from a specific episode and timestep
python scripts/extract_stabilization_data.py \
    --dataset-path /path/to/lerobot_dataset \
    --episode-index 5 \
    --timestep 0 \
    --output stabilization_data.npz
```

The script reads the parquet data and `modality.json` metadata from the dataset, extracts the joint groups in the canonical ALLEX ordering (`right_arm`, `left_arm`, `right_hand`, `left_hand`, `neck`, `waist`), and saves both `action` and `state` keys to the `.npz` file.

You can also create the file manually:

```python
import numpy as np

# action: shape (48,) -- flat joint positions in ALLEX ordering
action = np.array([...])  # 48 values
np.savez("stabilization_data.npz", action=action)
```

**Server command:**
```bash
python server_v2.py \
    --stabilization-mode DATASET_ACTION \
    --stabilization-data-path /fsx/rlwrld/sejune/gr00t-n16/finetune_checkpoints/groot/v4_cube_box_5cm_left_100_old/NEW_EMBODIMENT/rel/stabilization_data.npz
```

No changes needed on the client or eval script.

---

### `DATASET_STATE`

Same as `dataset_action`, but the `.npz` file should contain a `state` key instead. The vector is interpreted as target joint positions and applied as an action.

**When to use:** When you want the robot to move to a specific pose during stabilization (e.g., the initial state from a demonstration).

**Preparing the data file:**

The same extraction script saves both `action` and `state` keys, so the `.npz` from `extract_stabilization_data.py` works for both modes:

```bash
python scripts/extract_stabilization_data.py \
    --dataset-path /path/to/lerobot_dataset \
    --output stabilization_data.npz
```

Or manually:

```python
import numpy as np

# state: shape (48,) -- flat joint positions in ALLEX ordering
state = np.array([...])  # 48 values
np.savez("stabilization_data.npz", state=state)
```

**Server command:**
```bash
python server_v2.py \
    --stabilization-mode DATASET_STATE \
    --stabilization-data-path stabilization_data.npz
```

No changes needed on the client or eval script.

---

### `POLICY_ACTION`

The server skips stabilization during `reset()`, returns the raw post-reset observation along with a `needs_stabilization: True` flag, and waits for the client to compute an action using the policy. The client then calls a dedicated `stabilize(action)` endpoint to complete the process.

This is a **two-phase reset protocol**:

1. Client calls `client.reset(seed)` -- server returns obs + `needs_stabilization=True`
2. Client runs the policy on the initial observation to get an action
3. Client calls `client.stabilize(action)` -- server runs stabilization steps with that action and returns the final observation

**When to use:** When you want the stabilization behavior to match what the policy would actually do, ensuring a smooth transition into the episode.

**Server command:**
```bash
python server_v2.py --stabilization-mode POLICY_ACTION
```

**Client-side handling:**

The eval script (`scripts/eval_allex.py`) handles this automatically via the `reset_with_stabilization()` helper. Both initial and inter-episode resets go through this helper, so no manual intervention is needed when running evaluations.

If you are writing a custom client, the protocol looks like:

```python
from allex_sim_client import AllexClient, AllexClientConfig

client = AllexClient(AllexClientConfig(server_port=5558))
obs, info = client.reset(seed=42)

if info.get("needs_stabilization"):
    # Run your policy on the initial observation
    action = my_policy(obs)  # shape (num_envs, 48), ALLEX ordering
    obs, info = client.stabilize(action)

# obs is now the post-stabilization observation, ready for the episode loop
```

## Architecture

```
                         CURRENT_POSITION / DATASET_*
                         ============================
  Client                           Server
    |                                |
    |---- reset(seed) -------------->|
    |                                |--- env.reset()
    |                                |--- _stabilize_environment(N steps)
    |<--- obs, info -----------------|
    |                                |


                         POLICY_ACTION (two-phase)
                         ==========================
  Client                           Server
    |                                |
    |---- reset(seed) -------------->|
    |                                |--- env.reset()
    |                                |--- stash (obs, info)
    |<--- obs, info, needs_stab=True |
    |                                |
    |--- [run policy on obs] ------->|
    |                                |
    |---- stabilize(action) -------->|
    |                                |--- _stabilize_environment(N steps, action)
    |<--- obs, info -----------------|
    |                                |
```

## Backwards Compatibility

- The default mode is `CURRENT_POSITION`, which is identical to the previous behavior.
- The `needs_stabilization` flag is only set for `POLICY_ACTION` mode; existing clients never see it.
- The `_stabilize_environment()` signature change is additive (optional kwarg with default `None`).
- No changes to training code, dataset loading, or model architecture.

## Files Modified

| File | Changes |
|---|---|
| `rlwrld_isaac/scripts/environments/server_v2.py` | `StabilizationMode` enum, config fields, strategy methods, two-phase reset, `stabilize` endpoint |
| `rlwrld_isaac/source/allex_sim_client/allex_sim_client/client.py` | `stabilize()` method, `needs_stabilization` propagation in `reset()` |
| `gr00t-n16/scripts/eval_allex.py` | `reset_with_stabilization()` helper, replaced direct `client.reset()` calls |
| `gr00t-n16/scripts/extract_stabilization_data.py` | New utility to extract first action/state from a LeRobot dataset into `.npz` format |
