#!/usr/bin/env python3
"""Fix episodes.jsonl where 'tasks' contains integer indices instead of strings.

The loader expects episodes.jsonl "tasks" to be a list of strings (task descriptions),
but a bug in merge_vitra_shards.py wrote global task indices (ints) instead.
This script resolves them using tasks.jsonl.

Usage:
    # Dry run (preview changes):
    python scripts/fix_vitra_episodes_tasks.py --dry-run

    # Apply fixes:
    python scripts/fix_vitra_episodes_tasks.py
"""

import json
import argparse
from pathlib import Path


DATASETS = [
    "/fsx/ns1/datasets/vitra_RobotName.GR1_multi_egoview_camera_v6_inpainted_lerobot/gr1",
    "/fsx/ns1/datasets/vitra_RobotName.ALLEX_multi_upper_left_camera_optical_v6_inpainted_lerobot/allex",
    # Add non-inpainted if needed:
    # "/fsx/ns1/datasets/vitra_RobotName.GR1_multi_egoview_camera_v6_lerobot/gr1",
    # "/fsx/ns1/datasets/vitra_RobotName.ALLEX_multi_upper_left_camera_optical_v6_lerobot/allex",
]


def fix_dataset(dataset_root: Path, dry_run: bool) -> int:
    """Fix all subdirectories (resolutions) under a dataset root. Returns count of fixed files."""
    fixed = 0
    for subdir in sorted(dataset_root.iterdir()):
        if not subdir.is_dir():
            continue

        episodes_path = subdir / "meta" / "episodes.jsonl"
        tasks_path = subdir / "meta" / "tasks.jsonl"

        if not episodes_path.exists() or not tasks_path.exists():
            continue

        # Load tasks map: task_index -> task string
        tasks_map = {}
        with open(tasks_path) as f:
            for line in f:
                t = json.loads(line)
                tasks_map[t["task_index"]] = t["task"]

        # Check if episodes.jsonl needs fixing
        episodes = []
        needs_fix = False
        with open(episodes_path) as f:
            for line in f:
                ep = json.loads(line)
                episodes.append(ep)
                ep_tasks = ep.get("tasks", [])
                if ep_tasks and all(isinstance(x, int) for x in ep_tasks):
                    needs_fix = True

        if not needs_fix:
            continue

        print(f"  {'WOULD FIX' if dry_run else 'FIXING'}: {episodes_path}")

        # Resolve int indices to strings
        for ep in episodes:
            ep_tasks = ep.get("tasks", [])
            if ep_tasks and all(isinstance(x, int) for x in ep_tasks):
                ep["tasks"] = [tasks_map[idx] for idx in ep_tasks]

        if not dry_run:
            with open(episodes_path, "w") as f:
                for ep in episodes:
                    json.dump(ep, f)
                    f.write("\n")

        fixed += 1

    return fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    args = parser.parse_args()

    if args.dry_run:
        print("=== DRY RUN ===")

    total_fixed = 0
    for dataset in DATASETS:
        root = Path(dataset)
        if not root.exists():
            print(f"SKIP: {root} does not exist")
            continue
        print(f"Processing: {root}")
        total_fixed += fix_dataset(root, args.dry_run)

    print(f"\nFixed {total_fixed} episodes.jsonl files")
    if args.dry_run:
        print("(DRY RUN — no changes made)")


if __name__ == "__main__":
    main()
