#!/usr/bin/env python3
"""
Create a W&B report summarizing eval results for GR1 tabletop experiments.

Usage:
    python examples/robocasa-gr1-tabletop-tasks/create_wandb_report.py
"""

import wandb_workspaces.reports.v2 as wr

ENTITY = "joocjun"
PROJECT = "finetune-gr00t-n1d6-gr1-tabletop"

# Run display names for the 10 experiments we uploaded
GR1_RUNS = [
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_189441_0",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVfalse_ETGR1_OPfalse_189442_1",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_189444_2",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETGR1_OPtrue_189453_3",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDfalse_TVtrue_ETGR1_OPfalse_201596_7",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETGR1_OPfalse_199279_5",
]

NEW_EMBODIMENT_RUNS = [
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse_189438_4",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDfalse_TVtrue_ETNEW_EMBODIMENT_OPfalse_201462_6",
    "GR00T-N1.6-3B_BS1536_LR3e-5_MAX60000_RDtrue_TVtrue_ETNEW_EMBODIMENT_OPfalse_201679_8",
    "GR00T-N1.6-3B_BS1536_LR1e-4_MAX60000_RDtrue_TVtrue_ETNEW_EMBODIMENT_OPfalse_203043_9",
]

ALL_RUNS = GR1_RUNS + NEW_EMBODIMENT_RUNS


def make_runset(run_names, name=None):
    return wr.Runset(
        entity=ENTITY,
        project=PROJECT,
        name=name or "Runs",
        filters=f"Metric('displayName') in {run_names}",
    )


def main():
    report = wr.Report(
        project=PROJECT,
        entity=ENTITY,
        title="GR1 Tabletop Eval Results (RoboCasa)",
        description="Eval success rates across checkpoints for GR1 tabletop finetuning ablations. "
                    "Results averaged over 5 eval seeds per checkpoint.",
    )

    # --- Section 1: Overall comparison (all 10 runs) ---
    all_runset = make_runset(ALL_RUNS, "All runs")

    overall_panels = wr.PanelGrid(
        runsets=[all_runset],
        panels=[
            wr.LinePlot(
                title="Mean Success Rate (All Tasks)",
                x="eval/checkpoint_step",
                y=["eval/mean_success_rate_all"],
                title_x="Checkpoint Step",
                title_y="Success Rate",
                smoothing_factor=0,
                max_runs_to_show=10,
                font_size="large",
            ),
            wr.LinePlot(
                title="Training Tasks Success Rate",
                x="eval/checkpoint_step",
                y=["eval/mean_success_rate_training"],
                title_x="Checkpoint Step",
                title_y="Success Rate",
                smoothing_factor=0,
                max_runs_to_show=10,
                font_size="large",
            ),
            wr.LinePlot(
                title="Generalization Tasks Success Rate",
                x="eval/checkpoint_step",
                y=["eval/mean_success_rate_generalization"],
                title_x="Checkpoint Step",
                title_y="Success Rate",
                smoothing_factor=0,
                max_runs_to_show=10,
                font_size="large",
            ),
        ],
    )

    # --- Section 2: GR1 embodiment runs only ---
    gr1_runset = make_runset(GR1_RUNS, "GR1 runs")

    gr1_panels = wr.PanelGrid(
        runsets=[gr1_runset],
        panels=[
            wr.LinePlot(
                title="Mean Success Rate (All Tasks) — GR1",
                x="eval/checkpoint_step",
                y=["eval/mean_success_rate_all"],
                title_x="Checkpoint Step",
                title_y="Success Rate",
                smoothing_factor=0,
                max_runs_to_show=6,
                font_size="large",
            ),
            wr.LinePlot(
                title="Training Tasks — GR1",
                x="eval/checkpoint_step",
                y=["eval/mean_success_rate_training"],
                title_x="Checkpoint Step",
                title_y="Success Rate",
                smoothing_factor=0,
                max_runs_to_show=6,
            ),
            wr.LinePlot(
                title="Generalization Tasks — GR1",
                x="eval/checkpoint_step",
                y=["eval/mean_success_rate_generalization"],
                title_x="Checkpoint Step",
                title_y="Success Rate",
                smoothing_factor=0,
                max_runs_to_show=6,
            ),
        ],
    )

    # --- Section 3: NEW_EMBODIMENT runs only ---
    ne_runset = make_runset(NEW_EMBODIMENT_RUNS, "NEW_EMBODIMENT runs")

    ne_panels = wr.PanelGrid(
        runsets=[ne_runset],
        panels=[
            wr.LinePlot(
                title="Mean Success Rate (All Tasks) — NEW_EMBODIMENT",
                x="eval/checkpoint_step",
                y=["eval/mean_success_rate_all"],
                title_x="Checkpoint Step",
                title_y="Success Rate",
                smoothing_factor=0,
                max_runs_to_show=4,
                font_size="large",
            ),
            wr.LinePlot(
                title="Training Tasks — NEW_EMBODIMENT",
                x="eval/checkpoint_step",
                y=["eval/mean_success_rate_training"],
                title_x="Checkpoint Step",
                title_y="Success Rate",
                smoothing_factor=0,
                max_runs_to_show=4,
            ),
            wr.LinePlot(
                title="Generalization Tasks — NEW_EMBODIMENT",
                x="eval/checkpoint_step",
                y=["eval/mean_success_rate_generalization"],
                title_x="Checkpoint Step",
                title_y="Success Rate",
                smoothing_factor=0,
                max_runs_to_show=4,
            ),
        ],
    )

    # --- Section 0: Best performance bar chart ---
    best_panels = wr.PanelGrid(
        runsets=[make_runset(ALL_RUNS, "All runs")],
        panels=[
            wr.BarPlot(
                title="Best Mean Success Rate (All Tasks)",
                metrics=["eval/best_mean_success_rate_all"],
                orientation="v",
                max_runs_to_show=10,
                font_size="large",
            ),
            wr.BarPlot(
                title="Best Training Tasks Success Rate",
                metrics=["eval/best_mean_success_rate_training"],
                orientation="v",
                max_runs_to_show=10,
                font_size="large",
            ),
            wr.BarPlot(
                title="Best Generalization Tasks Success Rate",
                metrics=["eval/best_mean_success_rate_generalization"],
                orientation="v",
                max_runs_to_show=10,
                font_size="large",
            ),
        ],
    )

    # --- Assemble report ---
    report.blocks = [
        wr.H1(text="Best Performance Comparison"),
        wr.MarkdownBlock(
            text="Best success rate across all checkpoints (20k-60k) for each run. "
                 "Averaged over 5 eval seeds."
        ),
        best_panels,
        wr.H1(text="All Experiments — Per Checkpoint"),
        wr.MarkdownBlock(
            text="Comparison of all 10 finetuning ablations (6 GR1 + 4 NEW\\_EMBODIMENT). "
                 "Success rates averaged over 5 eval seeds per checkpoint."
        ),
        overall_panels,
        wr.H1(text="GR1 Embodiment Tag"),
        wr.MarkdownBlock(
            text="6 ablations using the GR1 embodiment tag.\n\n"
                 "| Run | LR | Tune Visual | Random Diffusion | Override Pretrain Stats |\n"
                 "|-----|----|-------------|------------------|------------------------|\n"
                 "| Vanilla | 3e-5 | yes | no | no |\n"
                 "| No visual tuning | 3e-5 | no | no | no |\n"
                 "| Random diffusion | 3e-5 | yes | yes | no |\n"
                 "| Override pretrain stats | 3e-5 | yes | no | yes |\n"
                 "| Higher LR | 1e-4 | yes | no | no |\n"
                 "| Higher LR + RD | 1e-4 | yes | yes | no |"
        ),
        gr1_panels,
        wr.H1(text="NEW_EMBODIMENT Tag"),
        wr.MarkdownBlock(
            text="4 ablations using the NEW\\_EMBODIMENT tag.\n\n"
                 "| Run | LR | Random Diffusion |\n"
                 "|-----|----|------------------|\n"
                 "| LR=1e-4 | 1e-4 | no |\n"
                 "| LR=3e-5 | 3e-5 | no |\n"
                 "| LR=3e-5 + RD | 3e-5 | yes |\n"
                 "| LR=1e-4 + RD | 1e-4 | yes |"
        ),
        ne_panels,
    ]

    report.save()
    print(f"Report created: {report.url}")


if __name__ == "__main__":
    main()
