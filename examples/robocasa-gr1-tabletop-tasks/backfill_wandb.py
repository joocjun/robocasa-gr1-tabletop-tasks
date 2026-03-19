#!/usr/bin/env python3
"""
Backfill eval results to wandb for GR1 tabletop experiments.

For each experiment + checkpoint, averages success rates across the 5 eval seeds,
then uploads to the corresponding wandb training run.

Usage:
    # Dry run (default) - shows what would be uploaded without actually doing it
    python examples/robocasa-gr1-tabletop-tasks/backfill_wandb.py

    # Actually upload
    python examples/robocasa-gr1-tabletop-tasks/backfill_wandb.py --upload
"""

import argparse
import json
import os
import re
import glob
from collections import defaultdict


WANDB_PROJECT = "finetune-gr00t-n1d6-gr1-tabletop"

RESULTS_BASE = os.path.join(os.path.dirname(__file__), "results")

# Mapping: (results_subdir_prefix, experiment_name) -> wandb display name (run_id in wandb_config.json)
# These are the training runs whose checkpoints were actually evaluated.
# The wandb display name is used to look up the real wandb run ID via the API.
EXPERIMENT_TO_WANDB_DISPLAY_NAME = {
    # --- Non-pretrained runs (results directly under results/) ---
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_201596_7",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_199279_5",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVfalse_ETGR1_OPfalse":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVfalse_ETGR1_OPfalse_189442_1",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_189441_0",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPtrue":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPtrue_189453_3",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_189444_2",
    # --- Non-pretrained NEW_EMBODIMENT runs ---
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse_189438_4",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse_201462_6",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDtrue_TVtrue_ETNEW_EMBODIMENT_OPfalse":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDtrue_TVtrue_ETNEW_EMBODIMENT_OPfalse_201679_8",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETNEW_EMBODIMENT_OPfalse":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETNEW_EMBODIMENT_OPfalse_203043_9",
    # --- ABS action representation runs (variants 10-14) ---
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_ARABS":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_ARABS_209058_10",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse_ARABS":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse_ARABS_209964_11",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse_ARABS":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse_ARABS_210823_12",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_ARABS":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_ARABS_210824_13",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETNEW_EMBODIMENT_OPfalse_ARABS":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETNEW_EMBODIMENT_OPfalse_ARABS_206903_14",
    # --- 120K longer training runs (variants 15-17) ---
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX120000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse_ARREL":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX120000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse_ARREL_213115_15",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX120000_RDtrue_TVtrue_ETGR1_OPfalse_ARREL":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX120000_RDtrue_TVtrue_ETGR1_OPfalse_ARREL_213216_16",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX120000_RDtrue_TVtrue_ETNEW_EMBODIMENT_OPfalse_ARABS":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX120000_RDtrue_TVtrue_ETNEW_EMBODIMENT_OPfalse_ARABS_211200_17",
    # --- 1K dataset runs (variants 20-21) ---
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVfalse_ETGR1_OPfalse_ARREL_UPfalse_DS1K":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVfalse_ETGR1_OPfalse_ARREL_UPfalse_DS1K",
    # --- Data scaling runs (variants 22-24) ---
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR10":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR10",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR50":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR50",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR70":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR70",
    # --- Data scaling + random diffusion runs (variants 25-28) ---
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR5":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR5",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR10":
        "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR10",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR5":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR5",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR10":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR10",
    # --- Data scaling + random diffusion + no visual tuning runs (variants 29-30) ---
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVfalse_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR5":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVfalse_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR5",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVfalse_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR10":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVfalse_ETGR1_OPfalse_ARREL_UPfalse_DS1K_SR10",
    # --- Baseline: RD + high LR + no visual tuning (variant 31) ---
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVfalse_ETGR1_OPfalse_ARREL_UPfalse_DS1K":
        "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVfalse_ETGR1_OPfalse_ARREL_UPfalse_DS1K",
    # --- Pretrained runs (results under results/egodex_and_vitra_allex/) ---
    # TODO: uncomment when egodex eval results are complete
    # "egodex_and_vitra_allex/checkpoint-20000_BS1536_LR1e-4_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse":
    #     "checkpoint-20000_BS1536_LR1e-4_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_204615_5",
    # "egodex_and_vitra_allex/checkpoint-20000_BS1536_LR3e-5_MAX60000_RDfalse_TVfalse_ETGR1_OPfalse":
    #     "checkpoint-20000_BS1536_LR3e-5_MAX60000_RDfalse_TVfalse_ETGR1_OPfalse_205001_1",
    # "egodex_and_vitra_allex/checkpoint-20000_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse":
    #     "checkpoint-20000_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_204627_0",
    # "egodex_and_vitra_allex/checkpoint-20000_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPtrue":
    #     "checkpoint-20000_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPtrue_205129_2",
}


def classify_task(task_name):
    # Task names may have a prefix like "gr1_unified/"
    basename = task_name.split("/")[-1]
    if basename.startswith("PnP") and not basename.startswith("PnPNovel"):
        return "training"
    return "generalization"


def parse_checkpoint_step(dirname):
    match = re.search(r"checkpoint-(\d+)", dirname)
    if match:
        return int(match.group(1))
    return None


def load_task_results(result_dir):
    """Load all task JSON files from a result directory. Returns dict {task_name: entry}."""
    results = {}
    for f in glob.glob(os.path.join(result_dir, "*.json")):
        try:
            with open(f) as fh:
                entry = json.load(fh)
            results[entry["task"]] = entry
        except (json.JSONDecodeError, KeyError):
            pass
    return results


def discover_result_dirs(experiment_key):
    """Find all result directories for an experiment, grouped by checkpoint step.

    Returns: {checkpoint_step: [list of result_dir paths]}
    """
    # experiment_key may be "EXPERIMENT_NAME" or "egodex_and_vitra_allex/EXPERIMENT_NAME"
    if "/" in experiment_key:
        prefix_dir, experiment_name = experiment_key.split("/", 1)
        search_base = os.path.join(RESULTS_BASE, prefix_dir)
    else:
        experiment_name = experiment_key
        search_base = RESULTS_BASE

    if not os.path.isdir(search_base):
        return {}

    grouped = defaultdict(list)
    for entry in sorted(os.listdir(search_base)):
        entry_path = os.path.join(search_base, entry)
        if not os.path.isdir(entry_path):
            continue
        # Match: {experiment_name}_checkpoint-{step}_{date}_{random}
        if not entry.startswith(experiment_name + "_checkpoint-"):
            continue
        step = parse_checkpoint_step(entry)
        if step is not None:
            grouped[step].append(entry_path)

    return dict(grouped)


def aggregate_seeds(seed_dirs):
    """Average task success rates across multiple seed directories.

    Returns: list of dicts with averaged results, or None if no valid data.
    """
    # Collect per-task results across seeds
    task_rates = defaultdict(list)  # task_name -> [success_rate, ...]
    task_episodes = defaultdict(list)

    for d in seed_dirs:
        results = load_task_results(d)
        for task_name, entry in results.items():
            task_rates[task_name].append(entry["success_rate"])
            task_episodes[task_name].append(
                entry.get("num_episodes", entry.get("total_episodes", 0))
            )

    if not task_rates:
        return None

    aggregated = []
    for task_name in sorted(task_rates.keys()):
        rates = task_rates[task_name]
        episodes = task_episodes[task_name]
        aggregated.append({
            "task": task_name,
            "success_rate": sum(rates) / len(rates),
            "num_seeds": len(rates),
            "num_episodes": int(sum(episodes) / len(episodes)) if episodes else 0,
            "std": (sum((r - sum(rates)/len(rates))**2 for r in rates) / len(rates)) ** 0.5,
        })

    return aggregated


def resolve_wandb_run_ids(display_names):
    """Query wandb API to map display names to actual run IDs."""
    import wandb
    api = wandb.Api()

    # Fetch all runs in the project
    runs = api.runs(WANDB_PROJECT)
    name_to_id = {}
    for run in runs:
        name_to_id[run.name] = run.id

    resolved = {}
    for display_name in display_names:
        if display_name in name_to_id:
            resolved[display_name] = name_to_id[display_name]
        else:
            print(f"  WARNING: Could not find wandb run with name '{display_name}'")

    return resolved


def upload_to_wandb(wandb_run_id, checkpoint_step, aggregated_data):
    """Upload aggregated eval metrics to a wandb run."""
    import wandb

    training_rates = []
    generalization_rates = []
    per_task_metrics = {}

    for entry in aggregated_data:
        task_name = entry["task"]
        sr = entry["success_rate"]
        per_task_metrics[f"eval/{task_name}"] = sr

        if classify_task(task_name) == "training":
            training_rates.append(sr)
        else:
            generalization_rates.append(sr)

    all_rates = [e["success_rate"] for e in aggregated_data]
    mean_all = sum(all_rates) / len(all_rates)
    mean_training = sum(training_rates) / len(training_rates) if training_rates else 0
    mean_generalization = sum(generalization_rates) / len(generalization_rates) if generalization_rates else 0

    wandb.init(id=wandb_run_id, project=WANDB_PROJECT, resume="allow")
    wandb.define_metric("eval/checkpoint_step")
    wandb.define_metric("eval/*", step_metric="eval/checkpoint_step")

    log_dict = {
        "eval/checkpoint_step": checkpoint_step,
        "eval/mean_success_rate_all": mean_all,
        "eval/mean_success_rate_training": mean_training,
        "eval/mean_success_rate_generalization": mean_generalization,
        **per_task_metrics,
    }
    wandb.log(log_dict)

    table = wandb.Table(columns=["task", "category", "success_rate", "std", "num_seeds", "num_episodes"])
    for entry in sorted(aggregated_data, key=lambda x: x["task"]):
        table.add_data(
            entry["task"],
            classify_task(entry["task"]),
            entry["success_rate"],
            entry.get("std", 0),
            entry.get("num_seeds", 1),
            entry.get("num_episodes", 0),
        )
    wandb.log({"eval/results_table": table})

    wandb.finish()


def set_best_summary(wandb_run_id, best_metrics):
    """Set eval/best_* summary metrics on a wandb run."""
    import wandb
    wandb.init(id=wandb_run_id, project=WANDB_PROJECT, resume="allow")
    for key, val in best_metrics.items():
        wandb.run.summary[key] = val
    wandb.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upload", action="store_true", help="Actually upload to wandb (default is dry run)")
    parser.add_argument("--filter", type=str, default=None, help="Only process experiments matching this substring")
    args = parser.parse_args()

    print(f"Results base: {RESULTS_BASE}")
    print(f"Mode: {'UPLOAD' if args.upload else 'DRY RUN'}")
    print()

    # Collect all upload tasks
    upload_tasks = []  # (experiment_key, wandb_display_name, checkpoint_step, aggregated_data)

    for experiment_key, wandb_display_name in sorted(EXPERIMENT_TO_WANDB_DISPLAY_NAME.items()):
        if args.filter and args.filter not in experiment_key:
            continue
        print(f"--- {experiment_key} ---")
        print(f"  wandb display name: {wandb_display_name}")

        grouped = discover_result_dirs(experiment_key)
        if not grouped:
            print("  No result directories found!")
            continue

        for step in sorted(grouped.keys()):
            seed_dirs = grouped[step]
            aggregated = aggregate_seeds(seed_dirs)
            if aggregated is None:
                print(f"  checkpoint-{step}: no valid data")
                continue

            all_rates = [e["success_rate"] for e in aggregated]
            mean_all = sum(all_rates) / len(all_rates)
            n_tasks = len(aggregated)
            n_seeds = aggregated[0]["num_seeds"] if aggregated else 0

            print(f"  checkpoint-{step}: {n_tasks} tasks, {n_seeds} seeds, mean={mean_all:.4f}")
            upload_tasks.append((experiment_key, wandb_display_name, step, aggregated))

    print(f"\nTotal uploads: {len(upload_tasks)}")

    if not args.upload:
        print("\nDry run complete. Use --upload to actually upload to wandb.")
        return

    # Resolve wandb run IDs
    print("\nResolving wandb run IDs...")
    unique_display_names = set(t[1] for t in upload_tasks)
    display_to_run_id = resolve_wandb_run_ids(unique_display_names)
    print(f"  Resolved {len(display_to_run_id)}/{len(unique_display_names)} runs")

    # Upload per-checkpoint metrics
    for experiment_key, wandb_display_name, step, aggregated in upload_tasks:
        wandb_run_id = display_to_run_id.get(wandb_display_name)
        if not wandb_run_id:
            print(f"  SKIP {experiment_key} checkpoint-{step}: no wandb run ID")
            continue

        print(f"  Uploading {experiment_key} checkpoint-{step} -> {wandb_run_id}...")
        upload_to_wandb(wandb_run_id, step, aggregated)

    # Compute and set best summary metrics per run
    print("\nSetting best summary metrics...")
    # Group upload_tasks by wandb_display_name to find best checkpoint per run
    from collections import defaultdict as _dd
    run_checkpoints = _dd(list)  # wandb_display_name -> [(step, aggregated), ...]
    for experiment_key, wandb_display_name, step, aggregated in upload_tasks:
        all_rates = [e["success_rate"] for e in aggregated]
        mean_all = sum(all_rates) / len(all_rates)

        training_rates = [e["success_rate"] for e in aggregated if classify_task(e["task"]) == "training"]
        gen_rates = [e["success_rate"] for e in aggregated if classify_task(e["task"]) == "generalization"]
        mean_training = sum(training_rates) / len(training_rates) if training_rates else 0
        mean_gen = sum(gen_rates) / len(gen_rates) if gen_rates else 0

        run_checkpoints[wandb_display_name].append((step, mean_all, mean_training, mean_gen))

    for wandb_display_name, checkpoints in run_checkpoints.items():
        wandb_run_id = display_to_run_id.get(wandb_display_name)
        if not wandb_run_id:
            continue

        best_all = max(checkpoints, key=lambda x: x[1])
        best_training = max(checkpoints, key=lambda x: x[2])
        best_gen = max(checkpoints, key=lambda x: x[3])

        best_metrics = {
            "eval/best_mean_success_rate_all": best_all[1],
            "eval/best_checkpoint_step_all": best_all[0],
            "eval/best_mean_success_rate_training": best_training[2],
            "eval/best_checkpoint_step_training": best_training[0],
            "eval/best_mean_success_rate_generalization": best_gen[3],
            "eval/best_checkpoint_step_generalization": best_gen[0],
        }
        print(f"  {wandb_display_name}: best_all={best_all[1]:.4f} (step {best_all[0]})")
        set_best_summary(wandb_run_id, best_metrics)

    print("\nDone!")


if __name__ == "__main__":
    main()
