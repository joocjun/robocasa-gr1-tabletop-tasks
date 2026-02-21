# Uploading Eval Results to W&B (Same Training Run)

## What's Implemented

### 1. Training saves real wandb run ID (`gr00t/experiment/experiment.py`)
After `wandb.init()`, `wandb_config.json` is overwritten to include `wandb_run_id` (the actual run ID needed to resume). Previously it only had `run_id` (the display name).

```json
{"project": "finetune-gr00t-n1d6-gr1-tabletop", "run_id": "experiment_name", "wandb_run_id": "abc123xy"}
```

The `CheckpointFormatCallback` in `gr00t/experiment/utils.py` copies `wandb_config.json` into each checkpoint directory, so checkpoints saved after `wandb.init()` will contain the updated file with `wandb_run_id`.

### 2. `generate_report.py` can upload to wandb
New `--wandb-config` flag. When provided, after generating the markdown report it:
- Reads `wandb_config.json` to get `project` and `wandb_run_id`
- Parses `checkpoint-NNNNN` from the result directory name to get the step
- Resumes the wandb run with `wandb.init(id=wandb_run_id, resume="allow")`
- Logs metrics with `eval/checkpoint_step` as the x-axis (independent from training step)

Metrics logged:
- `eval/mean_success_rate_all` — average across all 24 tasks
- `eval/mean_success_rate_training` — average across 6 training tasks (names starting with `PnP`, not `PnPNovel`)
- `eval/mean_success_rate_generalization` — average across 18 generalization tasks
- `eval/{task_name}` — per-task success rate
- `eval/results_table` — wandb Table with columns: task, category, success_rate, num_episodes

### 3. `finalize_report_slurm.sh` auto-detects wandb config
Looks for `wandb_config.json` in the checkpoint dir first (copied by `CheckpointFormatCallback`), falls back to the parent training output dir. Skips gracefully if not found.

## Backfilling Old Runs

Old training runs have `wandb_config.json` but **without the `wandb_run_id` field**. To backfill:

1. Find the wandb run ID for each training run. You can look it up in the wandb dashboard or via the API:
   ```python
   import wandb
   api = wandb.Api()
   runs = api.runs("finetune-gr00t-n1d6-gr1-tabletop")
   for run in runs:
       print(f"{run.name} -> {run.id}")
   ```

2. Patch the `wandb_config.json` files to add the `wandb_run_id` field:
   ```python
   import json
   config_path = "/path/to/wandb_config.json"
   with open(config_path) as f:
       config = json.load(f)
   config["wandb_run_id"] = "THE_ACTUAL_RUN_ID"
   with open(config_path, "w") as f:
       json.dump(config, f)
   ```

3. Run the upload for each eval result directory:
   ```bash
   python examples/robocasa-gr1-tabletop-tasks/generate_report.py \
       --results_dir /path/to/eval_results_dir \
       --output_file /path/to/eval_results_dir/eval_report.md \
       --wandb-config /path/to/wandb_config.json
   ```

   The result directory name must contain `checkpoint-NNNNN` for the step to be parsed correctly.

### Helper: Batch backfill script

```bash
# Example: backfill all eval results for a given training run
WANDB_CONFIG="/path/to/training_output/wandb_config.json"
RESULTS_BASE="/path/to/examples/robocasa-gr1-tabletop-tasks/results"

for result_dir in "$RESULTS_BASE"/*/; do
    if [ -d "$result_dir" ] && ls "$result_dir"/*.json &>/dev/null; then
        echo "Uploading $result_dir..."
        python examples/robocasa-gr1-tabletop-tasks/generate_report.py \
            --results_dir "$result_dir" \
            --output_file "$result_dir/eval_report.md" \
            --wandb-config "$WANDB_CONFIG"
    fi
done
```

## Files Modified
- `gr00t/experiment/experiment.py` — saves `wandb_run_id` after `wandb.init()`
- `examples/robocasa-gr1-tabletop-tasks/generate_report.py` — `upload_to_wandb()` + `--wandb-config` flag
- `examples/robocasa-gr1-tabletop-tasks/finalize_report_slurm.sh` — auto-detects and passes wandb config
