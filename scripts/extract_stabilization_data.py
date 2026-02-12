#!/usr/bin/env python3
"""
Extract the first action and/or state from a LeRobot dataset for use as
stabilization data with the ALLEX environment server.

The output is a .npz file with keys "action" and/or "state", each a flat
48-dimensional vector in ALLEX action-space ordering — ready to be passed
to ``server_v2.py --stabilization-data-path``.

Usage:
    # Extract from the first episode (default)
    python scripts/extract_stabilization_data.py \
        --dataset-path /path/to/lerobot_dataset \
        --output stabilization_data.npz

    # Extract from a specific episode
    python scripts/extract_stabilization_data.py \
        --dataset-path /path/to/lerobot_dataset \
        --episode-index 5 \
        --output stabilization_data.npz

    # Extract from a specific timestep within the episode
    python scripts/extract_stabilization_data.py \
        --dataset-path /path/to/lerobot_dataset \
        --episode-index 0 \
        --timestep 0 \
        --output stabilization_data.npz
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tyro


# The canonical joint-group ordering used by the server and policy.
# Each group's values will be concatenated in this order to form the flat
# 48-dim vector (7+7+15+15+2+2 = 48).
ACTION_KEY_ORDER = [
    "right_arm_joints",
    "left_arm_joints",
    "right_hand_joints",
    "left_hand_joints",
    "neck_joints",
    "waist_joints",
]


@dataclass
class Args:
    dataset_path: str
    """Path to a LeRobot-format dataset directory."""

    output: str = "stabilization_data.npz"
    """Output .npz file path."""

    episode_index: int = 0
    """Which episode to extract from."""

    timestep: int = 0
    """Which timestep within the episode to extract."""


def load_episode_parquet(dataset_path: Path, episode_index: int) -> pd.DataFrame:
    """Load the parquet file for a given episode."""
    info_path = dataset_path / "meta" / "info.json"
    with open(info_path) as f:
        info = json.load(f)

    chunk_size = info["chunks_size"]
    data_path_pattern = info["data_path"]
    chunk_idx = episode_index // chunk_size
    parquet_filename = data_path_pattern.format(
        episode_chunk=chunk_idx, episode_index=episode_index
    )
    parquet_path = dataset_path / parquet_filename
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")
    return pd.read_parquet(parquet_path)


def extract_flat_vector(
    row: pd.Series,
    modality_meta: dict,
    modality_type: str,
) -> np.ndarray:
    """Extract a flat 48-dim vector from a dataframe row by concatenating joint groups.

    Args:
        row: A single row from the parquet DataFrame.
        modality_meta: The modality.json dict (top-level keys: "state", "action", …).
        modality_type: "state" or "action".

    Returns:
        Flat numpy array of shape (48,).
    """
    default_columns = {"state": "observation.state", "action": "action"}
    meta = modality_meta[modality_type]
    parts = []
    for key in ACTION_KEY_ORDER:
        if key not in meta:
            raise KeyError(
                f"Joint group '{key}' not found in modality.json['{modality_type}']. "
                f"Available: {list(meta.keys())}"
            )
        group_info = meta[key]
        start = group_info["start"]
        end = group_info["end"]
        original_key = group_info.get("original_key", default_columns[modality_type])
        raw = row[original_key]
        if isinstance(raw, np.ndarray):
            parts.append(raw[start:end])
        else:
            parts.append(np.array(raw)[start:end])
    return np.concatenate(parts).astype(np.float32)


def main(args: Args) -> None:
    dataset_path = Path(args.dataset_path)

    # Load modality metadata
    modality_path = dataset_path / "meta" / "modality.json"
    if not modality_path.exists():
        raise FileNotFoundError(f"modality.json not found: {modality_path}")
    with open(modality_path) as f:
        modality_meta = json.load(f)

    # Load the parquet data for the requested episode
    print(f"Loading episode {args.episode_index} from {dataset_path}...")
    df = load_episode_parquet(dataset_path, args.episode_index)
    if args.timestep >= len(df):
        raise IndexError(
            f"Timestep {args.timestep} out of range for episode {args.episode_index} "
            f"(length {len(df)})"
        )
    row = df.iloc[args.timestep]
    print(f"Extracting timestep {args.timestep} (episode length: {len(df)})")

    result = {}

    # Extract action vector
    if "action" in modality_meta:
        action_vec = extract_flat_vector(row, modality_meta, "action")
        result["action"] = action_vec
        print(f"  action: shape={action_vec.shape}, range=[{action_vec.min():.4f}, {action_vec.max():.4f}]")

    # Extract state vector
    if "state" in modality_meta:
        state_vec = extract_flat_vector(row, modality_meta, "state")
        result["state"] = state_vec
        print(f"  state:  shape={state_vec.shape}, range=[{state_vec.min():.4f}, {state_vec.max():.4f}]")

    if not result:
        raise RuntimeError("Neither 'action' nor 'state' found in modality.json")

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(output_path), **result)
    print(f"\nSaved stabilization data to: {output_path}")
    print(f"Keys: {list(result.keys())}")
    print(
        f"\nUsage:\n"
        f"  # For dataset_action mode:\n"
        f"  python server_v2.py --stabilization-mode dataset_action --stabilization-data-path {output_path}\n"
        f"\n"
        f"  # For dataset_state mode:\n"
        f"  python server_v2.py --stabilization-mode dataset_state --stabilization-data-path {output_path}"
    )


if __name__ == "__main__":
    config = tyro.cli(Args)
    main(config)
