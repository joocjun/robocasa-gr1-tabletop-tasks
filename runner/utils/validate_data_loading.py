#!/usr/bin/env python3
"""Validate that a training config loads data correctly through the dataloader.

Checks for each dataset group (by embodiment_tag):
  1. modality.json has entries for all expected joint groups
  2. Language annotations are non-empty strings
  3. State/action values are non-zero (not falling back to zeros)
  4. Video frames are valid (non-None, correct shape)
  5. Action horizon matches the modality config

Usage:
    python runner/utils/validate_data_loading.py runner/pretrain/configs/egodex_and_vitra_allex_and_gr1.yaml
    python runner/utils/validate_data_loading.py runner/pretrain/configs/egodex_and_vitra_allex_and_gr1.yaml --samples 5
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_modality_configs(config_paths: list[str]) -> None:
    for config_path in config_paths:
        path = Path(config_path)
        if path.exists() and path.suffix == ".py":
            sys.path.insert(0, str(path.parent))
            importlib.import_module(path.stem)


def main():
    parser = argparse.ArgumentParser(description="Validate data loading for a training config")
    parser.add_argument("config", help="Path to YAML config")
    parser.add_argument("--samples", type=int, default=3, help="Samples per dataset to check")
    parser.add_argument("--datasets-per-group", type=int, default=2,
                        help="Number of dataset paths to check per embodiment group")
    args = parser.parse_args()

    # Load config
    raw = yaml.safe_load(Path(args.config).read_text())
    data_cfg = raw["data"]

    # Load modality configs (registers them)
    modality_config_paths = data_cfg.get("modality_config_paths", [])
    load_modality_configs(modality_config_paths)

    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag

    datasets = data_cfg.get("datasets", [])
    allow_padding = data_cfg.get("allow_padding", True)

    all_ok = True

    for ds_idx, ds_spec in enumerate(datasets):
        tag = ds_spec["embodiment_tag"]
        paths = ds_spec["dataset_paths"]
        print(f"\n{'='*80}")
        print(f"Dataset group {ds_idx}: embodiment_tag={tag}, {len(paths)} dataset paths")
        print(f"{'='*80}")

        if tag not in MODALITY_CONFIGS:
            print(f"  FAIL: embodiment_tag '{tag}' not found in MODALITY_CONFIGS")
            print(f"  Available tags: {list(MODALITY_CONFIGS.keys())}")
            all_ok = False
            continue

        modality_configs = MODALITY_CONFIGS[tag]
        print(f"  Modality config sections: {list(modality_configs.keys())}")
        for mod_name, mod_cfg in modality_configs.items():
            print(f"    {mod_name}: keys={mod_cfg.modality_keys}, "
                  f"delta_indices_len={len(mod_cfg.delta_indices)}")

        # Check a subset of dataset paths
        paths_to_check = paths[:args.datasets_per_group]
        if len(paths) > args.datasets_per_group:
            # Also check the last one
            paths_to_check.append(paths[-1])

        for path in paths_to_check:
            print(f"\n  --- Checking: {path}")
            p = Path(path)
            if not p.exists():
                print(f"    FAIL: path does not exist")
                all_ok = False
                continue

            # Check modality.json
            modality_json_path = p / "meta" / "modality.json"
            if not modality_json_path.exists():
                print(f"    FAIL: meta/modality.json not found")
                all_ok = False
                continue

            modality_meta = json.loads(modality_json_path.read_text())
            print(f"    modality.json sections: {list(modality_meta.keys())}")

            # Validate that all expected joint groups exist in modality.json
            for mod_type in ["state", "action"]:
                if mod_type not in modality_configs:
                    continue
                expected_keys = modality_configs[mod_type].modality_keys
                available_keys = list(modality_meta.get(mod_type, {}).keys())
                missing = [k for k in expected_keys if k not in available_keys]
                if missing:
                    print(f"    FAIL: {mod_type} missing joint groups: {missing}")
                    print(f"    Available: {available_keys}")
                    all_ok = False
                else:
                    print(f"    OK: {mod_type} has all expected keys: {expected_keys}")

            # Validate video keys
            if "video" in modality_configs:
                video_keys = modality_configs["video"].modality_keys
                available_video = list(modality_meta.get("video", {}).keys())
                missing_video = [k for k in video_keys if k not in available_video]
                if missing_video:
                    print(f"    FAIL: video missing keys: {missing_video}")
                    print(f"    Available: {available_video}")
                    all_ok = False
                else:
                    print(f"    OK: video has all expected keys: {video_keys}")

            # Validate annotation/language keys
            if "language" in modality_configs:
                lang_keys = modality_configs["language"].modality_keys
                for lk in lang_keys:
                    if lk.startswith("annotation."):
                        subkey = lk.replace("annotation.", "")
                        if subkey not in modality_meta.get("annotation", {}):
                            print(f"    FAIL: annotation key '{subkey}' not in modality.json")
                            all_ok = False
                        else:
                            print(f"    OK: annotation key '{subkey}' found")
                    elif lk in ("task", "sub_task"):
                        # These come from episodes.jsonl metadata
                        tasks_path = p / "meta" / "tasks.jsonl"
                        if not tasks_path.exists():
                            print(f"    FAIL: tasks.jsonl not found (needed for lang key '{lk}')")
                            all_ok = False
                        else:
                            tasks = [json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()]
                            empty_tasks = [t for t in tasks if not t.get("task", "").strip()]
                            if empty_tasks:
                                print(f"    WARN: {len(empty_tasks)}/{len(tasks)} tasks have empty text")
                            else:
                                print(f"    OK: tasks.jsonl has {len(tasks)} non-empty tasks")

            # Now actually load data through the episode loader
            print(f"    Loading episodes through LeRobotEpisodeLoader...")
            try:
                loader = LeRobotEpisodeLoader(
                    dataset_path=path,
                    modality_configs=modality_configs,
                    video_backend="torchcodec",
                )
            except Exception as e:
                print(f"    FAIL: Could not create loader: {e}")
                all_ok = False
                continue

            num_episodes = len(loader)
            print(f"    Episodes: {num_episodes}")

            # Sample a few episodes
            episode_indices = [0]
            if num_episodes > 1:
                episode_indices.append(num_episodes // 2)
            if num_episodes > 2:
                episode_indices.append(num_episodes - 1)
            episode_indices = episode_indices[:args.samples]

            for ep_idx in episode_indices:
                print(f"\n    Episode {ep_idx}:")
                try:
                    episode_df = loader[ep_idx]
                except Exception as e:
                    print(f"      FAIL: Could not load episode: {e}")
                    all_ok = False
                    continue

                print(f"      DataFrame columns: {list(episode_df.columns)}")
                print(f"      DataFrame length: {len(episode_df)}")

                # Pick a step in the middle
                step_idx = min(len(episode_df) // 2, len(episode_df) - 1)
                try:
                    step_data = extract_step_data(
                        episode_df, step_idx, modality_configs,
                        EmbodimentTag(tag), allow_padding=allow_padding,
                    )
                except Exception as e:
                    print(f"      FAIL: extract_step_data at step {step_idx}: {e}")
                    all_ok = False
                    continue

                # Check language/text
                if step_data.text is None or not str(step_data.text).strip():
                    print(f"      FAIL: text is empty/None: {repr(step_data.text)}")
                    all_ok = False
                else:
                    print(f"      OK: text = {repr(step_data.text[:80])}")

                # Check states
                for key, arr in step_data.states.items():
                    arr = np.array(arr)
                    is_zero = np.allclose(arr, 0)
                    has_nan = np.any(np.isnan(arr))
                    shape = arr.shape
                    if is_zero:
                        print(f"      FAIL: state.{key} is all zeros (shape={shape})")
                        all_ok = False
                    elif has_nan:
                        print(f"      FAIL: state.{key} has NaN values (shape={shape})")
                        all_ok = False
                    else:
                        print(f"      OK: state.{key} shape={shape}, "
                              f"range=[{arr.min():.4f}, {arr.max():.4f}]")

                # Check actions
                for key, arr in step_data.actions.items():
                    arr = np.array(arr)
                    is_zero = np.allclose(arr, 0)
                    has_nan = np.any(np.isnan(arr))
                    shape = arr.shape
                    expected_horizon = len(modality_configs["action"].delta_indices)
                    if shape[0] != expected_horizon:
                        print(f"      FAIL: action.{key} horizon={shape[0]}, "
                              f"expected={expected_horizon}")
                        all_ok = False
                    elif is_zero:
                        print(f"      WARN: action.{key} is all zeros (shape={shape}) "
                              f"- could be valid if robot is stationary")
                    elif has_nan:
                        print(f"      FAIL: action.{key} has NaN values (shape={shape})")
                        all_ok = False
                    else:
                        print(f"      OK: action.{key} shape={shape}, "
                              f"range=[{arr.min():.4f}, {arr.max():.4f}]")

                # Check video/images
                for key, frames in step_data.images.items():
                    if not frames:
                        print(f"      FAIL: video.{key} is empty")
                        all_ok = False
                    else:
                        frame = frames[0]
                        if frame is None:
                            print(f"      FAIL: video.{key} frame is None")
                            all_ok = False
                        elif hasattr(frame, 'shape'):
                            print(f"      OK: video.{key} frame shape={frame.shape}")
                        elif hasattr(frame, 'size'):
                            print(f"      OK: video.{key} PIL size={frame.size}")
                        else:
                            print(f"      OK: video.{key} type={type(frame).__name__}")

    # Summary
    print(f"\n{'='*80}")
    if all_ok:
        print("RESULT: ALL CHECKS PASSED")
    else:
        print("RESULT: SOME CHECKS FAILED (see FAIL lines above)")
    print(f"{'='*80}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
