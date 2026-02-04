#!/usr/bin/env python3
"""
Generate relative dataset statistics in parallel.

This script is called by generate_rel_stats.sh - see that file for usage documentation.
"""

import argparse
import importlib.util
import json
import multiprocessing as mp
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

# Setup path
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

REL_STATS_FILENAME = "meta/relative_stats.json"


def load_modality_config(config_path: str):
    """Load a modality config Python file to register configs."""
    spec = importlib.util.spec_from_file_location("modality_config", config_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def check_rel_stats_status(dataset_path, embodiment_tag, modality_config_paths, project_root):
    """Check if relative stats already exist and are complete for a dataset."""
    stats_path = Path(dataset_path) / REL_STATS_FILENAME
    if not stats_path.exists():
        return "missing", []

    # Check if file is valid JSON
    try:
        with open(stats_path) as f:
            data = json.load(f)
        if not data or len(data) == 0:
            return "empty", []

        # Check if all required keys are present
        sys.path.insert(0, project_root)
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.modality import MODALITY_CONFIGS
        from gr00t.data.state_action.action import ActionRepresentation

        # Load modality configs
        for modality_path in modality_config_paths:
            try:
                load_modality_config(modality_path)
            except Exception:
                pass

        action_config = MODALITY_CONFIGS.get(embodiment_tag, {}).get("action")
        if action_config is None or action_config.action_configs is None:
            return "not_needed", []

        # Find which keys need relative stats
        required_keys = [
            key
            for key, ac in zip(action_config.modality_keys, action_config.action_configs)
            if ac.rep == ActionRepresentation.RELATIVE
        ]

        missing_keys = [k for k in required_keys if k not in data]
        if missing_keys:
            return "incomplete", missing_keys

        return "exists", []

    except Exception as e:
        return "invalid", [str(e)]


def process_single_dataset(args):
    """Process a single dataset. Called by workers."""
    dataset_path, embodiment_tag, modality_config_paths, project_root, force = args

    # Each worker needs to set up its own imports and configs
    sys.path.insert(0, project_root)

    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.stats import generate_rel_stats

    # Load modality configs in this worker
    for modality_path in modality_config_paths:
        try:
            load_modality_config(modality_path)
        except Exception:
            pass  # Ignore if already loaded or fails

    result = {
        "path": dataset_path,
        "success": False,
        "error": None,
        "status": "unknown",  # 'generated', 'skipped', 'failed', 'missing'
    }

    # Check if dataset exists
    if not Path(dataset_path).exists():
        result["error"] = "Dataset path does not exist"
        result["status"] = "missing"
        return result

    # Check if relative stats already exist (unless force)
    if not force:
        pre_status, _ = check_rel_stats_status(
            dataset_path, embodiment_tag, modality_config_paths, project_root
        )
        if pre_status == "exists":
            result["success"] = True
            result["status"] = "skipped"
            return result
        elif pre_status == "not_needed":
            result["success"] = True
            result["status"] = "not_needed"
            return result
    else:
        # Force mode: delete existing file to regenerate
        stats_path = Path(dataset_path) / REL_STATS_FILENAME
        if stats_path.exists():
            stats_path.unlink()

    try:
        # Generate relative stats
        generate_rel_stats(dataset_path, EmbodimentTag(embodiment_tag))

        result["success"] = True
        result["status"] = "generated"

    except Exception as e:
        result["error"] = str(e)
        result["status"] = "failed"
        result["traceback"] = traceback.format_exc()

    return result


def main():
    parser = argparse.ArgumentParser(description="Generate relative dataset statistics")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel workers")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be processed")
    parser.add_argument(
        "--force", action="store_true", help="Force regeneration even if exists"
    )
    parser.add_argument("configs", nargs="*", help="Config YAML files to process")
    args = parser.parse_args()

    num_workers = args.workers
    dry_run = args.dry_run
    force = args.force
    project_root = str(PROJECT_ROOT)

    # Use user-provided configs or fall back to defaults
    if args.configs:
        configs = []
        for c in args.configs:
            if Path(c).is_absolute():
                configs.append(c)
            else:
                configs.append(str(PROJECT_ROOT / c))
    else:
        # Default configs - look for relative dataset configs
        default_configs = [
            "runner/pretrain/egodex_relative_dataset.yaml",
            "runner/pretrain/vitra_relative_dataset.yaml",
        ]
        configs = []
        for c in default_configs:
            path = PROJECT_ROOT / c
            if path.exists():
                configs.append(str(path))
        if not configs:
            print("No default configs found. Please specify config files.")
            print("Expected locations:")
            for c in default_configs:
                print(f"  - {PROJECT_ROOT / c}")
            sys.exit(1)

    # Collect all dataset tasks
    tasks = []

    for config_path in configs:
        print(f"\nParsing config: {config_path}")

        if not Path(config_path).exists():
            print("  ERROR: Config file does not exist!")
            continue

        with open(config_path) as f:
            config = yaml.safe_load(f)

        # Get modality config paths
        modality_config_paths = config.get("data", {}).get("modality_config_paths", [])

        # Collect all dataset paths
        for dataset_spec in config.get("data", {}).get("datasets", []):
            embodiment_tag = dataset_spec.get("embodiment_tag")
            dataset_paths = dataset_spec.get("dataset_paths", [])

            for dataset_path in dataset_paths:
                tasks.append(
                    (dataset_path, embodiment_tag, modality_config_paths, project_root, force)
                )

    print(f"\n{'='*60}")
    print(f"Total datasets: {len(tasks)}")
    print(f"{'='*60}")

    # Pre-check status of all datasets
    print("\nChecking existing relative stats...")
    status_counts = {
        "exists": 0,
        "missing": 0,
        "invalid": 0,
        "empty": 0,
        "incomplete": 0,
        "not_found": 0,
        "not_needed": 0,
    }

    for task in tasks:
        dataset_path, embodiment_tag, modality_config_paths, project_root_str, _ = task
        if not Path(dataset_path).exists():
            status_counts["not_found"] += 1
        else:
            status, _ = check_rel_stats_status(
                dataset_path, embodiment_tag, modality_config_paths, project_root_str
            )
            status_counts[status] += 1

    print(f"  Already have rel stats: {status_counts['exists']}")
    print(f"  Missing rel stats:      {status_counts['missing']}")
    print(f"  Incomplete rel stats:   {status_counts['incomplete']}")
    print(f"  Invalid/empty:          {status_counts['invalid'] + status_counts['empty']}")
    print(f"  Not needed (no rel):    {status_counts['not_needed']}")
    print(f"  Path not found:         {status_counts['not_found']}")

    need_processing = (
        status_counts["missing"]
        + status_counts["invalid"]
        + status_counts["empty"]
        + status_counts["incomplete"]
    )

    if force:
        need_processing = len(tasks) - status_counts["not_found"] - status_counts["not_needed"]
        print(f"\n  → FORCE mode: will regenerate {need_processing} datasets")
    else:
        print(f"\n  → Need to generate: {need_processing} datasets")

    if dry_run:
        print(f"\n{'='*60}")
        print("DRY RUN - No changes made")
        print(f"{'='*60}")

        # Show which datasets need processing
        if need_processing > 0:
            print("\nDatasets needing relative stats generation:")
            for task in tasks:
                dataset_path, embodiment_tag, modality_config_paths, project_root_str, _ = task
                if Path(dataset_path).exists():
                    status, missing = check_rel_stats_status(
                        dataset_path, embodiment_tag, modality_config_paths, project_root_str
                    )
                    if force or status not in ("exists", "not_needed"):
                        extra = f" (missing: {missing})" if missing else ""
                        print(f"  [{status}] {Path(dataset_path).name}{extra}")
                else:
                    print(f"  [NOT FOUND] {dataset_path}")
        return

    if need_processing == 0:
        print("\nAll datasets already have valid relative stats. Nothing to do!")
        return

    print(f"\n{'='*60}")
    print(f"Processing with {num_workers} workers...")
    print(f"{'='*60}\n")

    # Process in parallel
    generated = 0
    skipped = 0
    not_needed = 0
    failed = 0
    failed_paths = []

    # Use fork context (spawn has issues with some setups)
    ctx = mp.get_context("fork")

    try:
        from tqdm import tqdm

        use_tqdm = True
    except ImportError:
        use_tqdm = False
        print("(Install tqdm for better progress bars: pip install tqdm)")

    with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
        # Submit all tasks
        future_to_task = {executor.submit(process_single_dataset, task): task for task in tasks}

        if use_tqdm:
            pbar = tqdm(
                total=len(tasks),
                desc="Generating rel stats",
                unit="dataset",
                dynamic_ncols=True,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            )

        # Process results as they complete
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            path = task[0]
            dataset_name = Path(path).name

            try:
                result = future.result()
                if result["success"]:
                    if result["status"] == "skipped":
                        skipped += 1
                        symbol = "⏭"
                    elif result["status"] == "not_needed":
                        not_needed += 1
                        symbol = "○"
                    else:
                        generated += 1
                        symbol = "✓"
                else:
                    failed += 1
                    failed_paths.append((result["path"], result.get("error", "Unknown error")))
                    symbol = "✗"
            except Exception as e:
                failed += 1
                failed_paths.append((path, str(e)))
                symbol = "✗"

            if use_tqdm:
                pbar.update(1)
                pbar.set_postfix_str(
                    f"new={generated} skip={skipped} n/a={not_needed} fail={failed} | {dataset_name[:25]}"
                )
            else:
                total_done = generated + skipped + not_needed + failed
                print(f"[{total_done}/{len(tasks)}] {symbol} {dataset_name}")

        if use_tqdm:
            pbar.close()

    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"Total datasets:      {len(tasks)}")
    print(f"  Newly generated:   {generated}")
    print(f"  Skipped (exists):  {skipped}")
    print(f"  Not needed:        {not_needed}")
    print(f"  Failed:            {failed}")

    if failed_paths:
        print("\nFailed datasets:")
        for path, error in failed_paths:
            print(f"  ✗ {Path(path).name}")
            print(f"    Error: {error}")

    if failed > 0:
        print("\n⚠️  WARNING: Some datasets failed to process!")
        sys.exit(1)
    else:
        print("\n✅ All datasets processed successfully!")


if __name__ == "__main__":
    main()
