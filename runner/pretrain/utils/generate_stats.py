#!/usr/bin/env python3
"""
Generate dataset statistics in parallel.

This script is called by generate_stats.sh - see that file for usage documentation.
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


def load_modality_config(config_path: str):
    """Load a modality config Python file to register configs."""
    spec = importlib.util.spec_from_file_location("modality_config", config_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def check_stats_status(dataset_path):
    """Check if stats already exist for a dataset."""
    stats_path = Path(dataset_path) / "meta" / "stats.json"
    if not stats_path.exists():
        return "missing"
    # Check if file is valid JSON
    try:
        with open(stats_path) as f:
            data = json.load(f)
        if data and len(data) > 0:
            return "exists"
        return "empty"
    except Exception:
        return "invalid"


def process_single_dataset(args):
    """Process a single dataset. Called by workers."""
    dataset_path, embodiment_tag, modality_config_paths, project_root, force = args

    # Each worker needs to set up its own imports and configs
    sys.path.insert(0, project_root)

    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.stats import generate_rel_stats, generate_stats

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

    # Check if stats already exist
    pre_status = check_stats_status(dataset_path)

    # If force mode, delete existing stats to force regeneration
    if force and pre_status == "exists":
        stats_path = Path(dataset_path) / "meta" / "stats.json"
        if stats_path.exists():
            stats_path.unlink()
        pre_status = "missing"

    try:
        # Generate basic stats (skips if already valid)
        generate_stats(dataset_path)

        # Generate relative stats (skips if already valid or not needed)
        generate_rel_stats(dataset_path, EmbodimentTag(embodiment_tag))

        result["success"] = True

        # Check if we actually generated new stats or skipped
        if pre_status == "exists":
            result["status"] = "skipped"
        else:
            result["status"] = "generated"

    except Exception as e:
        result["error"] = str(e)
        result["status"] = "failed"

    return result


def main():
    parser = argparse.ArgumentParser(description="Generate dataset statistics")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel workers")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be processed")
    parser.add_argument("--force", action="store_true", help="Force regeneration even if stats.json exists")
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
        # Default configs
        configs = [
            str(PROJECT_ROOT / "runner/pretrain/egodex_dataset.yaml"),
            str(PROJECT_ROOT / "runner/pretrain/vitra_dataset.yaml"),
        ]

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
                tasks.append((dataset_path, embodiment_tag, modality_config_paths, project_root, force))

    print(f"\n{'='*60}")
    print(f"Total datasets: {len(tasks)}")
    print(f"{'='*60}")

    # Pre-check status of all datasets
    print("\nChecking existing stats...")
    status_counts = {"exists": 0, "missing": 0, "invalid": 0, "empty": 0, "not_found": 0}
    for task in tasks:
        dataset_path = task[0]
        if not Path(dataset_path).exists():
            status_counts["not_found"] += 1
        else:
            status = check_stats_status(dataset_path)
            status_counts[status] += 1

    print(f"  Already have stats: {status_counts['exists']}")
    print(f"  Missing stats:      {status_counts['missing']}")
    print(f"  Invalid/empty:      {status_counts['invalid'] + status_counts['empty']}")
    print(f"  Path not found:     {status_counts['not_found']}")

    need_processing = status_counts["missing"] + status_counts["invalid"] + status_counts["empty"]
    if force:
        need_processing += status_counts["exists"]
        print(f"\n  → Will regenerate (--force): {need_processing} datasets")
    else:
        print(f"\n  → Need to generate: {need_processing} datasets")

    if dry_run:
        print(f"\n{'='*60}")
        print("DRY RUN - No changes made")
        print(f"{'='*60}")

        # Show which datasets need processing
        if need_processing > 0:
            print("\nDatasets needing stats generation:")
            for task in tasks:
                dataset_path = task[0]
                if Path(dataset_path).exists():
                    status = check_stats_status(dataset_path)
                    if status != "exists":
                        print(f"  [{status}] {Path(dataset_path).name}")
                else:
                    print(f"  [NOT FOUND] {dataset_path}")
        return

    if need_processing == 0:
        print("\nAll datasets already have valid stats. Nothing to do!")
        return

    print(f"\n{'='*60}")
    print(f"Processing with {num_workers} workers...")
    print(f"{'='*60}\n")

    # Process in parallel
    generated = 0
    skipped = 0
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
                desc="Generating stats",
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
                pbar.set_postfix_str(f"new={generated} skip={skipped} fail={failed} | {dataset_name[:25]}")
            else:
                total_done = generated + skipped + failed
                print(f"[{total_done}/{len(tasks)}] {symbol} {dataset_name}")

        if use_tqdm:
            pbar.close()

    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"Total datasets:     {len(tasks)}")
    print(f"  Newly generated:  {generated}")
    print(f"  Skipped (exists): {skipped}")
    print(f"  Failed:           {failed}")

    if failed_paths:
        print("\nFailed datasets:")
        for path, error in failed_paths:
            print(f"  ✗ {Path(path).name}")
            print(f"    Error: {error[:80]}")

    if failed > 0:
        print("\n⚠️  WARNING: Some datasets failed to process!")
        sys.exit(1)
    else:
        print("\n✅ All datasets processed successfully!")


if __name__ == "__main__":
    main()
