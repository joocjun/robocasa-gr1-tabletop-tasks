import json
import os
import glob
import re


def _find_json_files(directory):
    """Find JSON files in a directory, handling brackets in path names."""
    return glob.glob(os.path.join(glob.escape(directory), "*.json"))


def generate_report(results_dir, output_file):
    json_files = _find_json_files(results_dir)
    data = []

    for file in json_files:
        with open(file, "r") as f:
            try:
                res = json.load(f)
                data.append(res)
            except json.JSONDecodeError:
                print(f"Error reading {file}")

    if not data:
        print(f"No results found in {results_dir}.")
        return

    # Sort data by task name
    data.sort(key=lambda x: x["task"])

    # Create table rows
    markdown_table = "| Task | Success rate |\n| ---- | ------------ |\n"
    total_success = 0

    for entry in data:
        success_rate = entry["success_rate"] * 100
        markdown_table += f"| `{entry['task']}` | {success_rate:.1f}% |\n"
        total_success += success_rate

    # Calculate average
    avg_success = total_success / len(data) if data else 0
    markdown_table += f"| **Average** | {avg_success:.1f}% |\n"

    # Add header
    report_content = "# RoboCasa GR1 Tabletop Tasks evaluation benchmark result\n\n" + markdown_table

    with open(output_file, "w") as f:
        f.write(report_content)

    print(f"Report generated at {output_file}")


NUM_EXPECTED_TASKS = 24


def _parse_checkpoint_step(results_dir):
    """Extract checkpoint step number from result directory name (e.g. checkpoint-01000 -> 1000)."""
    dirname = os.path.basename(os.path.normpath(results_dir))
    match = re.search(r"checkpoint-(\d+)", dirname)
    if match:
        return int(match.group(1))
    return None


def _classify_task(task_name):
    """Classify task as 'training' or 'generalization'."""
    # Task names may have a prefix like "gr1_unified/"
    basename = task_name.split("/")[-1]
    if basename.startswith("PnP") and not basename.startswith("PnPNovel"):
        return "training"
    return "generalization"


def upload_to_wandb(results_dir, wandb_config_path):
    """Upload eval results to the same wandb run used during training."""
    import wandb

    # Read wandb config
    with open(wandb_config_path, "r") as f:
        wandb_config = json.load(f)

    wandb_run_id = wandb_config.get("wandb_run_id")
    project = wandb_config.get("project")

    if not wandb_run_id:
        print("WARNING: wandb_config.json has no 'wandb_run_id' field. "
              "Training may have used an older version. Skipping wandb upload.")
        return

    # Load all task results
    json_files = _find_json_files(results_dir)
    data = []
    for file in json_files:
        with open(file, "r") as f:
            try:
                res = json.load(f)
                data.append(res)
            except json.JSONDecodeError:
                print(f"Error reading {file}")

    if not data:
        print("No results to upload.")
        return

    checkpoint_step = _parse_checkpoint_step(results_dir)
    if checkpoint_step is None:
        print(f"WARNING: Could not parse checkpoint step from {results_dir}. Skipping wandb upload.")
        return

    # Classify tasks
    training_rates = []
    generalization_rates = []
    per_task_metrics = {}

    for entry in data:
        task_name = entry["task"]
        success_rate = entry["success_rate"]
        category = _classify_task(task_name)

        per_task_metrics[f"eval/{task_name}"] = success_rate

        if category == "training":
            training_rates.append(success_rate)
        else:
            generalization_rates.append(success_rate)

    all_rates = [e["success_rate"] for e in data]
    mean_all = sum(all_rates) / len(all_rates)
    mean_training = sum(training_rates) / len(training_rates) if training_rates else 0
    mean_generalization = sum(generalization_rates) / len(generalization_rates) if generalization_rates else 0

    # Resume wandb run
    print(f"Resuming wandb run {wandb_run_id} in project {project}...")
    wandb.init(id=wandb_run_id, project=project, resume="allow")

    # Define eval metrics to use checkpoint_step as x-axis
    wandb.define_metric("eval/checkpoint_step")
    wandb.define_metric("eval/*", step_metric="eval/checkpoint_step")

    # Log summary metrics
    log_dict = {
        "eval/checkpoint_step": checkpoint_step,
        "eval/mean_success_rate_all": mean_all,
        "eval/mean_success_rate_training": mean_training,
        "eval/mean_success_rate_generalization": mean_generalization,
        **per_task_metrics,
    }
    wandb.log(log_dict)

    # Log a table for detailed view
    table = wandb.Table(columns=["task", "category", "success_rate", "num_episodes"])
    for entry in sorted(data, key=lambda x: x["task"]):
        table.add_data(
            entry["task"],
            _classify_task(entry["task"]),
            entry["success_rate"],
            entry.get("num_episodes", entry.get("total_episodes", "N/A")),
        )
    wandb.log({"eval/results_table": table})

    wandb.finish()
    print(f"Eval metrics uploaded to wandb (checkpoint step {checkpoint_step}).")


def _find_completed_run_dirs(top_level_dir):
    """Recursively find run directories that contain at least NUM_EXPECTED_TASKS JSON files."""
    run_dirs = []

    def _scan(parent_dir):
        for entry in sorted(os.listdir(parent_dir)):
            run_dir = os.path.join(parent_dir, entry)
            if not os.path.isdir(run_dir):
                continue
            json_files = _find_json_files(run_dir)
            if len(json_files) >= NUM_EXPECTED_TASKS:
                run_dirs.append(run_dir)
            elif not json_files:
                _scan(run_dir)

    _scan(top_level_dir)
    return run_dirs


def backfill_reports(top_level_dir):
    """Scan subdirectories (up to 2 levels deep) for completed runs missing eval_report.md and generate them."""
    generated = 0
    skipped = 0
    for run_dir in _find_completed_run_dirs(top_level_dir):
        report_path = os.path.join(run_dir, "eval_report.md")
        if os.path.exists(report_path):
            skipped += 1
            continue
        entry = os.path.basename(run_dir)
        json_files = _find_json_files(run_dir)
        print(f"Generating report for {entry} ({len(json_files)} JSON files)...")
        generate_report(run_dir, report_path)
        generated += 1

    print(f"\nDone. Generated {generated} reports, skipped {skipped} (already had reports).")


def _find_wandb_config(run_dir, checkpoint_bases):
    """Find wandb_config.json for a run directory by mapping back to checkpoint path.

    Run dir names follow: {EXPERIMENT_NAME}_checkpoint-{STEP}_{DATE}_{TIME}_{SEED}
    Checkpoint paths follow: {checkpoint_base}/{FT_NAME}/{SLURM_ID}/{EXPERIMENT_NAME}/checkpoint-{STEP}/

    Args:
        run_dir: Path to the result run directory.
        checkpoint_bases: List of base directories to search for checkpoints.
    """
    dirname = os.path.basename(os.path.normpath(run_dir))
    match = re.match(r'^(.+)_(checkpoint-\d+)_(\d{4}-\d{2}-\d{2}_.+)$', dirname)
    if not match:
        return None
    experiment_name = match.group(1)
    checkpoint_name = match.group(2)

    for checkpoint_base in checkpoint_bases:
        if not os.path.isdir(checkpoint_base):
            continue
        for ft_name in os.listdir(checkpoint_base):
            ft_dir = os.path.join(checkpoint_base, ft_name)
            if not os.path.isdir(ft_dir):
                continue
            for slurm_id in os.listdir(ft_dir):
                exp_dir = os.path.join(ft_dir, slurm_id, experiment_name)
                if os.path.isdir(exp_dir):
                    # Found the experiment — check for wandb_config.json
                    ckpt_dir = os.path.join(exp_dir, checkpoint_name)
                    wandb_path = os.path.join(ckpt_dir, "wandb_config.json")
                    if os.path.exists(wandb_path):
                        return wandb_path
                    # Fallback: parent dir
                    wandb_path = os.path.join(exp_dir, "wandb_config.json")
                    if os.path.exists(wandb_path):
                        return wandb_path
    return None


def backfill_wandb(top_level_dir, checkpoint_bases):
    """Upload eval results to wandb for all completed runs."""
    uploaded = 0
    skipped = 0
    failed = 0
    for run_dir in _find_completed_run_dirs(top_level_dir):
        entry = os.path.basename(run_dir)
        wandb_config = _find_wandb_config(run_dir, checkpoint_bases)
        if wandb_config is None:
            print(f"SKIP {entry}: no wandb_config.json found")
            skipped += 1
            continue
        print(f"Uploading {entry}...")
        try:
            upload_to_wandb(run_dir, wandb_config)
            uploaded += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            failed += 1

    print(f"\nDone. Uploaded {uploaded}, skipped {skipped}, failed {failed}.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results", help="Directory containing result JSON files")
    parser.add_argument("--output_file", type=str, default="eval_report.md", help="Path to save Markdown report")
    parser.add_argument("--backfill", action="store_true", help="Scan results_dir for subdirectories missing eval_report.md and generate them")
    parser.add_argument("--backfill-wandb", action="store_true", help="Upload eval results to wandb for all completed runs")
    parser.add_argument("--checkpoint-base", type=str, nargs="+",
                        default=["finetune_checkpoints/gr1_tabletop", "finetune_from_pretrain_checkpoints/gr1_tabletop"],
                        help="Base directories for checkpoint paths (used with --backfill-wandb)")
    parser.add_argument("--wandb-config", type=str, default=None, help="Path to wandb_config.json for uploading eval results to wandb")
    args = parser.parse_args()

    if args.backfill:
        backfill_reports(args.results_dir)

    if args.backfill_wandb:
        backfill_wandb(args.results_dir, args.checkpoint_base)

    if not args.backfill and not args.backfill_wandb:
        generate_report(args.results_dir, args.output_file)

    if args.wandb_config and os.path.exists(args.wandb_config):
        upload_to_wandb(args.results_dir, args.wandb_config)
    elif args.wandb_config:
        print(f"WARNING: wandb config not found at {args.wandb_config}, skipping wandb upload.")
