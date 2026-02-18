# RoboCasa GR1 Tabletop Tasks

Simulation benchmarks for GR-1 Tabletop Tasks developed for NVIDIA's GR00T N1 foundation model. Includes 24 tabletop manipulation tasks with 1,000 demonstrations each, enabling evaluation of generalist robotic policies in diverse household scenarios.

For more information, see the [official repository](https://github.com/robocasa/robocasa-gr1-tabletop-tasks) and [research paper](https://arxiv.org/abs/2503.14734).

## Training Dataset

The model is finetuned on the `gr1_mg_gr00t_2400` dataset — 2,400 trajectories total across 6 pick-and-place tasks (~400 per task), sourced from [nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim).

**Training tasks (6):**

1. `PnPBottleToCabinetClose` — Pick bottle, place in cabinet, close door
2. `PnPCanToDrawerClose` — Pick can, place in drawer, close drawer
3. `PnPCupToDrawerClose` — Pick cup, place in drawer, close drawer
4. `PnPMilkToMicrowaveClose` — Pick milk, place in microwave, close door
5. `PnPPotatoToMicrowaveClose` — Pick potato, place in microwave, close door
6. `PnPWineToCabinetClose` — Pick wine, place in cabinet, close door

**Generalization tasks (18):** Novel pick-and-place combinations (prefixed `PosttrainPnPNovel`) using different source containers (cutting board, placemat, plate, tray) and destination containers (basket, bowl, pan, pot, cardboard box, plate, tiered shelf, tiered basket). These have no finetuning data and test zero-shot transfer.

---

# RoboCasa GR1 Tabletop Tasks evaluation benchmark result

| Task | Success rate |
| ---- | ------------ |
| `gr1_unified/PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_Env` | 51.5% |
| `gr1_unified/PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_Env` | 13.0% |
| `gr1_unified/PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_Env` | 8.5% |
| `gr1_unified/PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env` | 14.0% |
| `gr1_unified/PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env` | 41.5% |
| `gr1_unified/PnPWineToCabinetClose_GR1ArmsAndWaistFourierHands_Env` | 16.5% |
| `gr1_unified/PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_Env` | 58.0% |
| `gr1_unified/PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env` | 46.5% |
| `gr1_unified/PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_Env` | 68.5% |
| `gr1_unified/PosttrainPnPNovelFromCuttingboardToPotSplitA_GR1ArmsAndWaistFourierHands_Env` | 65.0% |
| `gr1_unified/PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env` | 46.5% |
| `gr1_unified/PosttrainPnPNovelFromPlacematToBasketSplitA_GR1ArmsAndWaistFourierHands_Env` | 58.5% |
| `gr1_unified/PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_Env` | 57.5% |
| `gr1_unified/PosttrainPnPNovelFromPlacematToPlateSplitA_GR1ArmsAndWaistFourierHands_Env` | 63.0% |
| `gr1_unified/PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_Env` | 28.5% |
| `gr1_unified/PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_Env` | 57.0% |
| `gr1_unified/PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env` | 43.5% |
| `gr1_unified/PosttrainPnPNovelFromPlateToPanSplitA_GR1ArmsAndWaistFourierHands_Env` | 51.0% |
| `gr1_unified/PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_Env` | 78.7% |
| `gr1_unified/PosttrainPnPNovelFromTrayToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env` | 51.5% |
| `gr1_unified/PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_Env` | 71.0% |
| `gr1_unified/PosttrainPnPNovelFromTrayToPotSplitA_GR1ArmsAndWaistFourierHands_Env` | 64.5% |
| `gr1_unified/PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env` | 57.0% |
| `gr1_unified/PosttrainPnPNovelFromTrayToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_Env` | 31.5% |
| **Average** | 47.6% |

# Evaluate checkpoint

First, setup the evaluation simulation environment. This only needs to run once for each simulation benchmark. After it's done, we only need to launch server and client.

```bash
sudo apt update
sudo apt install libegl1-mesa-dev libglu1-mesa
bash gr00t/eval/sim/robocasa-gr1-tabletop-tasks/setup_RoboCasaGR1TabletopTasks.sh
```

Then, run client server evaluation under the project root directory in separate terminals:

**Terminal 1 - Server:**
```bash
uv run python gr00t/eval/run_gr00t_server.py \
    --model-path nvidia/GR00T-N1.6-3B \
    --embodiment-tag GR1 \
    --use-sim-policy-wrapper
```

**Terminal 2 - Client:**
```bash
gr00t/eval/sim/robocasa-gr1-tabletop-tasks/robocasa_uv/.venv/bin/python gr00t/eval/rollout_policy.py \
    --n_episodes 10 \
    --policy_client_host 127.0.0.1 \
    --policy_client_port 5555 \
    --max_episode_steps=720 \
    --env_name gr1_unified/PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_Env \
    --n_action_steps 8 \
    --n_envs 5
```

## Known issue: sporadic MuJoCo subprocess crashes

When running evaluations with vectorized environments (`--n_envs 10`), individual MuJoCo subprocess environments can occasionally crash due to simulation instability. This causes the `gymnasium.vector.AsyncVectorEnv` multiprocessing pipe to break with an `EOFError`, killing that task's rollout before any episodes complete. No result JSON is written for the affected task.

This is a stochastic issue — the same task/checkpoint succeeds in other runs. It typically affects 1-4 out of 24 tasks per evaluation run.

## Backfill incomplete evaluations

To automatically detect and re-launch only the missing tasks from incomplete runs:

```bash
# Dry run first to see what would be submitted
bash examples/robocasa-gr1-tabletop-tasks/launch_backfill.sh --dry-run

# Actually submit the backfill jobs
bash examples/robocasa-gr1-tabletop-tasks/launch_backfill.sh
```

The backfill script:
1. Scans all result directories for missing task JSONs
2. Skips directories that already have a complete `eval_report.md`
3. Resolves the original checkpoint path from the directory name
4. Submits SLURM array jobs for only the missing task indices
5. Submits a dependent report generation job for each backfilled run

This script is idempotent and can be run repeatedly until all evaluations are complete.

## Generate missing reports

If all 24 tasks completed but the report wasn't generated, you can backfill reports only:

```bash
python examples/robocasa-gr1-tabletop-tasks/generate_report.py \
    --results_dir examples/robocasa-gr1-tabletop-tasks/results \
    --backfill
```

This scans all subdirectories under the results directory and generates reports only for runs that have all 24 task results but are missing `eval_report.md`. Incomplete runs are skipped.

## Generate analysis report with plots

To aggregate results across all variants and checkpoints into CSVs, a markdown report, and interactive Plotly charts:

```bash
gr00t/eval/sim/robocasa-gr1-tabletop-tasks/robocasa_uv/.venv/bin/python \
    examples/robocasa-gr1-tabletop-tasks/collect_results.py
```

This produces:
- `results_per_task.csv` — Raw per-task success rates for every run
- `results_summary.csv` — Mean/std success rates grouped by variant and checkpoint
- `results_per_task_summary.csv` — Mean/std per task, variant, and checkpoint
- `analysis_report.md` — Markdown report with embedded charts and tables
- `plots/` — 5 interactive HTML charts + 5 static PNG images:
  - Training curves (all tasks, and training vs generalization split)
  - Variant comparison bar chart at best checkpoint
  - Per-task heatmaps for training and generalization tasks
