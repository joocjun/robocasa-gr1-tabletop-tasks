#!/usr/bin/env python3
"""Collect GR00T N1.6 GR1 tabletop ablation results into CSVs and a markdown report."""

import csv
import json
import os
import re
import statistics

import plotly.graph_objects as go
from plotly.subplots import make_subplots

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Directory name pattern:
# GR00T-N1.6-3B_BS1536_LR{lr}_MAX60000_RD{rd}_TV{tv}_ET{et}_OP{op}_AR{ar}_checkpoint-{step}_{timestamp}_{seed}
# Note: _AR{ar} is optional for backwards compatibility with older runs (defaults to REL)
DIR_PATTERN = re.compile(
    r"GR00T-N1\.6-3B_BS1536_LR([^_]+)_MAX60000_RD(true|false)_TV(true|false)_ET(.+?)_OP(true|false)"
    r"(?:_AR(REL|ABS))?"
    r"_checkpoint-(\d+)_(.+)"
)

# Variant definitions: (lr, tv, rd, et, op, ar) -> (variant_id, variant_name)
VARIANT_MAP = {
    ("3e-5", "true", "false", "GR1", "false", "REL"): (0, "Vanilla (Baseline)"),
    ("3e-5", "false", "false", "GR1", "false", "REL"): (1, "No Visual Tuning"),
    ("3e-5", "true", "true", "GR1", "false", "REL"): (2, "Random Diffusion"),
    ("3e-5", "true", "false", "GR1", "true", "REL"): (3, "Override Pretrain Stats"),
    ("1e-4", "true", "false", "NEW_EMBODIMENT", "false", "REL"): (4, "New Embodiment"),
    ("1e-4", "true", "true", "GR1", "false", "REL"): (5, "Random Diffusion + High LR"),
    ("3e-5", "true", "false", "NEW_EMBODIMENT", "false", "REL"): (6, "New Embodiment + Low LR"),
    ("1e-4", "true", "false", "GR1", "false", "REL"): (7, "Vanilla + High LR"),
    ("3e-5", "true", "true", "NEW_EMBODIMENT", "false", "REL"): (8, "New Embodiment + Random Diffusion"),
    ("1e-4", "true", "true", "NEW_EMBODIMENT", "false", "REL"): (9, "New Embodiment + Random Diffusion + High LR"),
    ("3e-5", "true", "false", "GR1", "false", "ABS"): (10, "Vanilla + Absolute Action"),
    ("1e-4", "true", "false", "NEW_EMBODIMENT", "false", "ABS"): (11, "New Embodiment + Absolute Action"),
    ("3e-5", "true", "false", "NEW_EMBODIMENT", "false", "ABS"): (12, "New Embodiment + Absolute + Low LR"),
    ("1e-4", "true", "true", "GR1", "false", "ABS"): (13, "Random Diffusion + Absolute + High LR"),
    ("1e-4", "true", "true", "NEW_EMBODIMENT", "false", "ABS"): (14, "New Embodiment + Random Diffusion + Absolute + High LR"),
}

# Training tasks (the 6 PnP tasks without "Posttrain" prefix)
TRAINING_TASKS = {
    "PnPBottleToCabinetClose",
    "PnPCanToDrawerClose",
    "PnPCupToDrawerClose",
    "PnPMilkToMicrowaveClose",
    "PnPPotatoToMicrowaveClose",
    "PnPWineToCabinetClose",
}


def parse_directory_name(dirname):
    """Parse a result directory name into config components."""
    m = DIR_PATTERN.match(dirname)
    if not m:
        return None
    lr, rd, tv, et, op, ar, checkpoint, suffix = m.groups()
    return {
        "learning_rate": lr,
        "tune_visual": tv,
        "random_diffusion": rd,
        "embodiment_tag": et,
        "override_pretrain_stats": op,
        "action_rep": ar or "REL",  # default to REL for older runs without _AR suffix
        "checkpoint_step": int(checkpoint),
        "suffix": suffix,  # timestamp_seed, used for sorting to assign run_id
    }


def get_task_name(filename):
    """Extract short task name from JSON filename like PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_Env.json."""
    return filename.replace("_GR1ArmsAndWaistFourierHands_Env.json", "")


def classify_task(task_name):
    """Return 'training' or 'generalization'."""
    return "training" if task_name in TRAINING_TASKS else "generalization"


def load_results(result_dir):
    """Load all task JSON files from a result directory."""
    tasks = []
    for f in sorted(os.listdir(result_dir)):
        if not f.endswith(".json"):
            continue
        with open(os.path.join(result_dir, f)) as fh:
            data = json.load(fh)
        task_name = get_task_name(f)
        tasks.append({
            "task_name": task_name,
            "task_category": classify_task(task_name),
            "success_rate": data["success_rate"],
            "num_episodes": data["num_episodes"],
            "num_successes": sum(data["successes"]),
        })
    return tasks


def collect_all():
    """Parse all result directories and return list of per-task rows."""
    # Group dirs by (config_key, checkpoint) to assign run_ids
    groups = {}  # (config_key, checkpoint) -> list of (suffix, dirname)
    for dirname in os.listdir(RESULTS_DIR):
        parsed = parse_directory_name(dirname)
        if parsed is None:
            continue
        config_key = (
            parsed["learning_rate"],
            parsed["tune_visual"],
            parsed["random_diffusion"],
            parsed["embodiment_tag"],
            parsed["override_pretrain_stats"],
            parsed["action_rep"],
        )
        group_key = (config_key, parsed["checkpoint_step"])
        groups.setdefault(group_key, []).append((parsed["suffix"], dirname, parsed))

    rows = []
    for (config_key, checkpoint), entries in sorted(groups.items()):
        # Sort by suffix to deterministically assign run_id
        entries.sort(key=lambda x: x[0])

        variant_info = VARIANT_MAP.get(config_key)
        if variant_info is None:
            print(f"Warning: unknown variant config {config_key}, skipping")
            continue
        variant_id, variant_name = variant_info

        for run_id, (suffix, dirname, parsed) in enumerate(entries):
            result_dir = os.path.join(RESULTS_DIR, dirname)
            tasks = load_results(result_dir)
            for task in tasks:
                rows.append({
                    "variant_name": variant_name,
                    "variant_id": variant_id,
                    "learning_rate": parsed["learning_rate"],
                    "tune_visual": parsed["tune_visual"],
                    "random_diffusion": parsed["random_diffusion"],
                    "embodiment_tag": parsed["embodiment_tag"],
                    "override_pretrain_stats": parsed["override_pretrain_stats"],
                    "action_rep": parsed["action_rep"],
                    "checkpoint_step": checkpoint,
                    "run_id": run_id,
                    **task,
                })

    return rows


def write_per_task_csv(rows, path):
    """Write results_per_task.csv."""
    fieldnames = [
        "variant_name", "variant_id", "learning_rate", "tune_visual",
        "random_diffusion", "embodiment_tag", "override_pretrain_stats", "action_rep",
        "checkpoint_step", "run_id", "task_name", "task_category",
        "success_rate", "num_episodes", "num_successes",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["variant_id"], r["checkpoint_step"], r["run_id"], r["task_name"])))


def compute_summary(rows):
    """Compute results_summary.csv data: grouped by (variant, checkpoint)."""
    # Group rows by (variant_id, checkpoint_step, run_id)
    run_groups = {}
    for r in rows:
        key = (r["variant_id"], r["checkpoint_step"], r["run_id"])
        run_groups.setdefault(key, []).append(r)

    # For each (variant, checkpoint), compute per-run averages, then mean/std across runs
    vc_groups = {}
    for (vid, ckpt, rid), task_rows in run_groups.items():
        vc_key = (vid, ckpt)
        all_rates = [t["success_rate"] for t in task_rows]
        train_rates = [t["success_rate"] for t in task_rows if t["task_category"] == "training"]
        gen_rates = [t["success_rate"] for t in task_rows if t["task_category"] == "generalization"]

        entry = {
            "avg_all": statistics.mean(all_rates) if all_rates else 0,
            "avg_training": statistics.mean(train_rates) if train_rates else 0,
            "avg_generalization": statistics.mean(gen_rates) if gen_rates else 0,
        }
        vc_groups.setdefault(vc_key, []).append(entry)

    summary_rows = []
    for (vid, ckpt), run_entries in sorted(vc_groups.items()):
        # Get variant config from any row
        sample = next(r for r in rows if r["variant_id"] == vid)

        def mean_std(values):
            m = statistics.mean(values)
            s = statistics.stdev(values) if len(values) > 1 else 0.0
            return m, s

        all_means = [e["avg_all"] for e in run_entries]
        train_means = [e["avg_training"] for e in run_entries]
        gen_means = [e["avg_generalization"] for e in run_entries]

        m_all, s_all = mean_std(all_means)
        m_train, s_train = mean_std(train_means)
        m_gen, s_gen = mean_std(gen_means)

        summary_rows.append({
            "variant_name": sample["variant_name"],
            "variant_id": vid,
            "learning_rate": sample["learning_rate"],
            "tune_visual": sample["tune_visual"],
            "random_diffusion": sample["random_diffusion"],
            "embodiment_tag": sample["embodiment_tag"],
            "override_pretrain_stats": sample["override_pretrain_stats"],
            "action_rep": sample["action_rep"],
            "checkpoint_step": ckpt,
            "mean_success_rate_all": round(m_all, 6),
            "std_success_rate_all": round(s_all, 6),
            "mean_success_rate_training": round(m_train, 6),
            "std_success_rate_training": round(s_train, 6),
            "mean_success_rate_generalization": round(m_gen, 6),
            "std_success_rate_generalization": round(s_gen, 6),
        })

    return summary_rows


def write_summary_csv(summary_rows, path):
    """Write results_summary.csv."""
    fieldnames = [
        "variant_name", "variant_id", "learning_rate", "tune_visual",
        "random_diffusion", "embodiment_tag", "override_pretrain_stats", "action_rep",
        "checkpoint_step",
        "mean_success_rate_all", "std_success_rate_all",
        "mean_success_rate_training", "std_success_rate_training",
        "mean_success_rate_generalization", "std_success_rate_generalization",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def compute_per_task_summary(rows):
    """Compute results_per_task_summary.csv: grouped by (variant, checkpoint, task)."""
    groups = {}
    for r in rows:
        key = (r["variant_id"], r["checkpoint_step"], r["task_name"])
        groups.setdefault(key, []).append(r)

    summary_rows = []
    for (vid, ckpt, task_name), task_rows in sorted(groups.items()):
        sample = task_rows[0]
        rates = [t["success_rate"] for t in task_rows]
        m = statistics.mean(rates)
        s = statistics.stdev(rates) if len(rates) > 1 else 0.0

        summary_rows.append({
            "variant_name": sample["variant_name"],
            "variant_id": vid,
            "learning_rate": sample["learning_rate"],
            "tune_visual": sample["tune_visual"],
            "random_diffusion": sample["random_diffusion"],
            "embodiment_tag": sample["embodiment_tag"],
            "override_pretrain_stats": sample["override_pretrain_stats"],
            "action_rep": sample["action_rep"],
            "checkpoint_step": ckpt,
            "task_name": task_name,
            "task_category": sample["task_category"],
            "mean_success_rate": round(m, 6),
            "std_success_rate": round(s, 6),
        })

    return summary_rows


def write_per_task_summary_csv(summary_rows, path):
    """Write results_per_task_summary.csv."""
    fieldnames = [
        "variant_name", "variant_id", "learning_rate", "tune_visual",
        "random_diffusion", "embodiment_tag", "override_pretrain_stats", "action_rep",
        "checkpoint_step", "task_name", "task_category",
        "mean_success_rate", "std_success_rate",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


PLOT_COLORS = [
    "#636EFA",  # blue
    "#EF553B",  # red
    "#00CC96",  # green
    "#AB63FA",  # purple
    "#FFA15A",  # orange
    "#19D3F3",  # cyan
    "#FF6692",  # pink
    "#B6E880",  # lime
    "#FECB52",  # yellow
    "#72B7B2",  # teal
    "#E45756",  # coral
    "#54A24B",  # forest green
    "#FF97FF",  # magenta
    "#8C564B",  # brown
    "#17BECF",  # sky blue
]

PLOT_LAYOUT = dict(
    font=dict(family="Arial, sans-serif", size=13),
    plot_bgcolor="white",
    paper_bgcolor="white",
    margin=dict(l=60, r=30, t=50, b=60),
)


def _hex_to_rgba(hex_color, alpha=0.15):
    """Convert hex color to rgba string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _save_plot(fig, plots_dir, name):
    """Save a plotly figure as both HTML and PNG."""
    fig.write_html(os.path.join(plots_dir, f"{name}.html"), include_plotlyjs="cdn")
    fig.write_image(os.path.join(plots_dir, f"{name}.png"), width=1200, height=600, scale=2)


def generate_plots(summary_rows, per_task_summary_rows, plots_dir):
    """Generate 5 interactive Plotly chart pairs (HTML + PNG)."""
    os.makedirs(plots_dir, exist_ok=True)

    found_variants = sorted(set(r["variant_id"] for r in summary_rows))
    variant_names = {vid: next(r["variant_name"] for r in summary_rows if r["variant_id"] == vid)
                     for vid in found_variants}
    checkpoints = sorted(set(r["checkpoint_step"] for r in summary_rows))

    # Helper: build lookup {(vid, ckpt) -> row} from summary
    summary_lookup = {}
    for r in summary_rows:
        summary_lookup[(r["variant_id"], r["checkpoint_step"])] = r

    # Best checkpoint per variant
    best_ckpts = {}
    for vid in found_variants:
        v_rows = [r for r in summary_rows if r["variant_id"] == vid]
        best_ckpts[vid] = max(v_rows, key=lambda r: r["mean_success_rate_all"])["checkpoint_step"]

    # --- 1. Training curves (all tasks) ---
    fig = go.Figure()
    for i, vid in enumerate(found_variants):
        means = []
        stds = []
        for c in checkpoints:
            r = summary_lookup.get((vid, c))
            if r:
                means.append(r["mean_success_rate_all"])
                stds.append(r["std_success_rate_all"])
            else:
                means.append(None)
                stds.append(None)
        color = PLOT_COLORS[i % len(PLOT_COLORS)]
        # Std shading
        upper = [m + s if m is not None else None for m, s in zip(means, stds)]
        lower = [m - s if m is not None else None for m, s in zip(means, stds)]
        fig.add_trace(go.Scatter(
            x=checkpoints, y=upper, mode="lines", line=dict(width=0), showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=checkpoints, y=lower, mode="lines", line=dict(width=0), showlegend=False,
            fill="tonexty", fillcolor=_hex_to_rgba(color),
            hoverinfo="skip",
        ))
        # Use rgba fill for hex colors
        fig.add_trace(go.Scatter(
            x=checkpoints, y=means, mode="lines+markers", name=variant_names[vid],
            line=dict(color=color, width=2.5), marker=dict(size=7),
        ))
    fig.update_layout(
        title="Training Curves — All 24 Tasks",
        xaxis_title="Checkpoint Step", yaxis_title="Success Rate (mean +/- std)",
        xaxis=dict(tickvals=checkpoints, ticktext=[f"{c//1000}K" for c in checkpoints],
                   showgrid=True, gridcolor="#eee"),
        yaxis=dict(range=[0, 0.7], showgrid=True, gridcolor="#eee"),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)"),
        **PLOT_LAYOUT,
    )
    _save_plot(fig, plots_dir, "training_curves_all")

    # --- 2. Training curves: train vs generalization (side-by-side) ---
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Training Tasks (6)", "Generalization Tasks (18)"),
                        horizontal_spacing=0.08)
    for col, key_suffix in enumerate(["training", "generalization"], 1):
        for i, vid in enumerate(found_variants):
            means = []
            stds = []
            for c in checkpoints:
                r = summary_lookup.get((vid, c))
                if r:
                    means.append(r[f"mean_success_rate_{key_suffix}"])
                    stds.append(r[f"std_success_rate_{key_suffix}"])
                else:
                    means.append(None)
                    stds.append(None)
            color = PLOT_COLORS[i % len(PLOT_COLORS)]
            upper = [m + s if m is not None else None for m, s in zip(means, stds)]
            lower = [m - s if m is not None else None for m, s in zip(means, stds)]
            fig.add_trace(go.Scatter(
                x=checkpoints, y=upper, mode="lines", line=dict(width=0), showlegend=False,
                hoverinfo="skip",
            ), row=1, col=col)
            fig.add_trace(go.Scatter(
                x=checkpoints, y=lower, mode="lines", line=dict(width=0), showlegend=False,
                fill="tonexty", fillcolor=_hex_to_rgba(color),
                hoverinfo="skip",
            ), row=1, col=col)
            fig.add_trace(go.Scatter(
                x=checkpoints, y=means, mode="lines+markers", name=variant_names[vid],
                line=dict(color=color, width=2.5), marker=dict(size=6),
                showlegend=(col == 1),
            ), row=1, col=col)
        fig.update_xaxes(tickvals=checkpoints, ticktext=[f"{c//1000}K" for c in checkpoints],
                         title_text="Checkpoint Step", showgrid=True, gridcolor="#eee", row=1, col=col)
        fig.update_yaxes(range=[0, 0.7], showgrid=True, gridcolor="#eee", row=1, col=col)
    fig.update_yaxes(title_text="Success Rate", row=1, col=1)
    fig.update_layout(
        title="Training Curves — Training vs Generalization Tasks",
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)"),
        **PLOT_LAYOUT,
    )
    _save_plot(fig, plots_dir, "training_curves_train_vs_gen")

    # --- 3. Variant comparison bar chart ---
    categories = ["All", "Training", "Generalization"]
    keys_mean = ["mean_success_rate_all", "mean_success_rate_training", "mean_success_rate_generalization"]
    keys_std = ["std_success_rate_all", "std_success_rate_training", "std_success_rate_generalization"]
    bar_colors = ["#636EFA", "#00CC96", "#EF553B"]

    fig = go.Figure()
    for j, (cat, km, ks) in enumerate(zip(categories, keys_mean, keys_std)):
        names = []
        vals = []
        errs = []
        for vid in found_variants:
            r = summary_lookup.get((vid, best_ckpts[vid]))
            if r:
                names.append(variant_names[vid])
                vals.append(r[km])
                errs.append(r[ks])
        fig.add_trace(go.Bar(
            x=names, y=vals, name=cat,
            error_y=dict(type="data", array=errs, visible=True),
            marker_color=bar_colors[j],
        ))
    fig.update_layout(
        title="Variant Comparison at Best Checkpoint",
        xaxis_title="Variant", yaxis_title="Success Rate",
        barmode="group",
        yaxis=dict(range=[0, 0.7], showgrid=True, gridcolor="#eee"),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)"),
        **PLOT_LAYOUT,
    )
    _save_plot(fig, plots_dir, "variant_comparison_bar")

    # --- 4 & 5. Per-task heatmaps ---
    task_lookup = {}
    for r in per_task_summary_rows:
        task_lookup[(r["variant_id"], r["checkpoint_step"], r["task_name"])] = r

    all_tasks_training = sorted(set(r["task_name"] for r in per_task_summary_rows if r["task_category"] == "training"))
    all_tasks_gen = sorted(set(r["task_name"] for r in per_task_summary_rows if r["task_category"] == "generalization"))

    for tasks, cat_label, filename in [
        (all_tasks_training, "Training Tasks", "per_task_heatmap_training"),
        (all_tasks_gen, "Generalization Tasks", "per_task_heatmap_generalization"),
    ]:
        z = []
        text = []
        for task in tasks:
            row_vals = []
            row_text = []
            for vid in found_variants:
                key = (vid, best_ckpts[vid], task)
                if key in task_lookup:
                    r = task_lookup[key]
                    row_vals.append(r["mean_success_rate"])
                    row_text.append(f"{r['mean_success_rate']:.3f}")
                else:
                    row_vals.append(0)
                    row_text.append("—")
            z.append(row_vals)
            text.append(row_text)

        # Shorten task names for y-axis
        short_names = [t.replace("PosttrainPnPNovel", "").replace("SplitA", "") for t in tasks]
        x_labels = [variant_names[vid] for vid in found_variants]

        height = max(400, 50 * len(tasks) + 100)
        fig = go.Figure(data=go.Heatmap(
            z=z, x=x_labels, y=short_names, text=text, texttemplate="%{text}",
            colorscale="Blues", zmin=0, zmax=0.8,
            colorbar=dict(title="Success Rate"),
        ))
        heatmap_layout = {**PLOT_LAYOUT, "margin": dict(l=200, r=30, t=50, b=80)}
        fig.update_layout(
            title=f"Per-Task Success Rate — {cat_label} (Best Checkpoint)",
            xaxis_title="Variant", yaxis_title="Task",
            yaxis=dict(autorange="reversed"),
            **heatmap_layout,
        )
        fig.write_html(os.path.join(plots_dir, f"{filename}.html"), include_plotlyjs="cdn")
        fig.write_image(os.path.join(plots_dir, f"{filename}.png"), width=1200, height=height, scale=2)

    print(f"Generated 10 plot files in {plots_dir}")


def generate_report(summary_rows, per_task_summary_rows, path):
    """Generate analysis_report.md."""
    lines = []

    lines.append("# GR00T N1.6 GR1 Tabletop Ablation — Analysis Report\n")
    lines.append("## Overview\n")
    lines.append("This report summarizes results from a finetuning ablation study of GR00T-N1.6-3B ")
    lines.append("on RoboCasa GR1 tabletop pick-and-place tasks. We evaluate 15 ablation variants ")
    lines.append("across 24 tasks (6 training + 18 generalization) with 5 checkpoints (20K–60K steps) ")
    lines.append("and 5 repeat runs per checkpoint (200 episodes each).\n")

    lines.append("\n### Ablation Variants\n")
    lines.append("| ID | Variant | LR | Tune Visual | Random Diffusion | Embodiment | Override Stats | Action Rep |")
    lines.append("|:--:|---------|:--:|:-----------:|:----------------:|:----------:|:--------------:|:----------:|")
    variant_configs = [
        (0, "Vanilla (Baseline)", "3e-5", "true", "false", "GR1", "false", "REL"),
        (1, "No Visual Tuning", "3e-5", "false", "false", "GR1", "false", "REL"),
        (2, "Random Diffusion", "3e-5", "true", "true", "GR1", "false", "REL"),
        (3, "Override Pretrain Stats", "3e-5", "true", "false", "GR1", "true", "REL"),
        (4, "New Embodiment", "1e-4", "true", "false", "NEW_EMBODIMENT", "false", "REL"),
        (5, "Random Diffusion + High LR", "1e-4", "true", "true", "GR1", "false", "REL"),
        (6, "New Embodiment + Low LR", "3e-5", "true", "false", "NEW_EMBODIMENT", "false", "REL"),
        (7, "Vanilla + High LR", "1e-4", "true", "false", "GR1", "false", "REL"),
        (8, "New Embodiment + Random Diffusion", "3e-5", "true", "true", "NEW_EMBODIMENT", "false", "REL"),
        (9, "New Embodiment + Random Diffusion + High LR", "1e-4", "true", "true", "NEW_EMBODIMENT", "false", "REL"),
        (10, "Vanilla + Absolute Action", "3e-5", "true", "false", "GR1", "false", "ABS"),
        (11, "New Embodiment + Absolute Action", "1e-4", "true", "false", "NEW_EMBODIMENT", "false", "ABS"),
        (12, "New Embodiment + Absolute + Low LR", "3e-5", "true", "false", "NEW_EMBODIMENT", "false", "ABS"),
        (13, "Random Diffusion + Absolute + High LR", "1e-4", "true", "true", "GR1", "false", "ABS"),
        (14, "New Embodiment + Random Diffusion + Absolute + High LR", "1e-4", "true", "true", "NEW_EMBODIMENT", "false", "ABS"),
    ]
    for vid, name, lr, tv, rd, et, op, ar in variant_configs:
        lines.append(f"| {vid} | {name} | {lr} | {tv} | {rd} | {et} | {op} | {ar} |")

    # Find which variants have data
    found_variants = sorted(set(r["variant_id"] for r in summary_rows))
    missing_variants = [v for v in range(15) if v not in found_variants]

    if missing_variants:
        lines.append(f"\n> **Note:** Variant(s) {', '.join(str(v) for v in missing_variants)} "
                      "not yet completed. Results will be added when available.\n")

    # Best checkpoint per variant
    lines.append("\n## Best Checkpoint per Variant\n")
    lines.append("[![Variant Comparison](plots/variant_comparison_bar.png)](plots/variant_comparison_bar.html)\n")
    lines.append("*Click image to open interactive chart.*\n")
    lines.append("| Variant | Best Ckpt | All (mean +/- std) | Training (mean +/- std) | Generalization (mean +/- std) |")
    lines.append("|---------|:---------:|:------------------:|:-----------------------:|:-----------------------------:|")

    for vid in found_variants:
        v_rows = [r for r in summary_rows if r["variant_id"] == vid]
        best = max(v_rows, key=lambda r: r["mean_success_rate_all"])
        name = best["variant_name"]
        ckpt = best["checkpoint_step"]
        lines.append(
            f"| {name} | {ckpt} | "
            f"{best['mean_success_rate_all']:.4f} +/- {best['std_success_rate_all']:.4f} | "
            f"{best['mean_success_rate_training']:.4f} +/- {best['std_success_rate_training']:.4f} | "
            f"{best['mean_success_rate_generalization']:.4f} +/- {best['std_success_rate_generalization']:.4f} |"
        )

    # Training curves: success rate vs checkpoint step per variant
    lines.append("\n## Training Curves (Success Rate vs Checkpoint Step)\n")
    lines.append("[![Training Curves — All Tasks](plots/training_curves_all.png)](plots/training_curves_all.html)\n")
    lines.append("*All 24 tasks. Click image to open interactive chart.*\n")
    lines.append("[![Training Curves — Train vs Gen](plots/training_curves_train_vs_gen.png)](plots/training_curves_train_vs_gen.html)\n")
    lines.append("*Training vs generalization split. Click image to open interactive chart.*\n")
    checkpoints = sorted(set(r["checkpoint_step"] for r in summary_rows))

    for category, key_suffix in [("All Tasks", "all"), ("Training Tasks", "training"), ("Generalization Tasks", "generalization")]:
        lines.append(f"\n### {category}\n")
        # Header
        header = "| Variant | " + " | ".join(f"{c//1000}K" for c in checkpoints) + " |"
        sep = "|---------|" + "|".join(":---:" for _ in checkpoints) + "|"
        lines.append(header)
        lines.append(sep)

        for vid in found_variants:
            v_rows = {r["checkpoint_step"]: r for r in summary_rows if r["variant_id"] == vid}
            name = next(r["variant_name"] for r in summary_rows if r["variant_id"] == vid)
            cells = []
            for c in checkpoints:
                if c in v_rows:
                    m = v_rows[c][f"mean_success_rate_{key_suffix}"]
                    s = v_rows[c][f"std_success_rate_{key_suffix}"]
                    cells.append(f"{m:.4f} +/- {s:.4f}")
                else:
                    cells.append("—")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")

    # Per-task breakdown at best checkpoint
    lines.append("\n## Per-Task Breakdown (at Best Checkpoint per Variant)\n")
    lines.append("[![Training Tasks Heatmap](plots/per_task_heatmap_training.png)](plots/per_task_heatmap_training.html)\n")
    lines.append("*Training tasks heatmap. Click image to open interactive chart.*\n")
    lines.append("[![Generalization Tasks Heatmap](plots/per_task_heatmap_generalization.png)](plots/per_task_heatmap_generalization.html)\n")
    lines.append("*Generalization tasks heatmap. Click image to open interactive chart.*\n")

    # Find all tasks
    all_tasks_training = sorted(set(r["task_name"] for r in per_task_summary_rows if r["task_category"] == "training"))
    all_tasks_gen = sorted(set(r["task_name"] for r in per_task_summary_rows if r["task_category"] == "generalization"))

    # For each variant, find best checkpoint
    best_ckpts = {}
    for vid in found_variants:
        v_rows = [r for r in summary_rows if r["variant_id"] == vid]
        best_ckpts[vid] = max(v_rows, key=lambda r: r["mean_success_rate_all"])["checkpoint_step"]

    # Build lookup for per_task_summary
    task_lookup = {}
    for r in per_task_summary_rows:
        task_lookup[(r["variant_id"], r["checkpoint_step"], r["task_name"])] = r

    variant_names = {vid: next(r["variant_name"] for r in summary_rows if r["variant_id"] == vid) for vid in found_variants}

    for category, tasks in [("Training Tasks", all_tasks_training), ("Generalization Tasks", all_tasks_gen)]:
        lines.append(f"\n### {category}\n")
        header = "| Task | " + " | ".join(variant_names[v] for v in found_variants) + " |"
        sep = "|------|" + "|".join(":---:" for _ in found_variants) + "|"
        lines.append(header)
        lines.append(sep)

        for task in tasks:
            cells = []
            for vid in found_variants:
                key = (vid, best_ckpts[vid], task)
                if key in task_lookup:
                    r = task_lookup[key]
                    cells.append(f"{r['mean_success_rate']:.4f} +/- {r['std_success_rate']:.4f}")
                else:
                    cells.append("—")
            # Shorten task name for display
            short_name = task.replace("PosttrainPnPNovel", "").replace("SplitA", "")
            lines.append(f"| {short_name} | " + " | ".join(cells) + " |")

    # Easiest / hardest tasks (across all variants at best ckpt)
    lines.append("\n## Easiest and Hardest Tasks\n")
    lines.append("Averaged across all variants at their best checkpoint:\n")

    task_avg = {}
    for task in all_tasks_training + all_tasks_gen:
        rates = []
        for vid in found_variants:
            key = (vid, best_ckpts[vid], task)
            if key in task_lookup:
                rates.append(task_lookup[key]["mean_success_rate"])
        if rates:
            task_avg[task] = statistics.mean(rates)

    sorted_tasks = sorted(task_avg.items(), key=lambda x: x[1], reverse=True)

    lines.append("### Top 5 Easiest Tasks\n")
    lines.append("| Task | Avg Success Rate |")
    lines.append("|------|:----------------:|")
    for task, rate in sorted_tasks[:5]:
        lines.append(f"| {task} | {rate:.4f} |")

    lines.append("\n### Top 5 Hardest Tasks\n")
    lines.append("| Task | Avg Success Rate |")
    lines.append("|------|:----------------:|")
    for task, rate in sorted_tasks[-5:]:
        lines.append(f"| {task} | {rate:.4f} |")

    # Key findings
    lines.append("\n## Key Findings\n")

    baseline = next((r for r in summary_rows if r["variant_id"] == 0
                     and r["checkpoint_step"] == best_ckpts.get(0)), None)

    if baseline:
        lines.append(f"**Baseline (Vanilla)** achieves best performance at checkpoint {best_ckpts[0]} "
                      f"with overall success rate {baseline['mean_success_rate_all']:.4f} +/- {baseline['std_success_rate_all']:.4f}.\n")

        for vid in found_variants:
            if vid == 0:
                continue
            best = next(r for r in summary_rows if r["variant_id"] == vid and r["checkpoint_step"] == best_ckpts[vid])
            name = best["variant_name"]
            diff = best["mean_success_rate_all"] - baseline["mean_success_rate_all"]
            direction = "higher" if diff > 0 else "lower"
            lines.append(f"- **{name}** (best ckpt {best_ckpts[vid]}): "
                          f"{best['mean_success_rate_all']:.4f} +/- {best['std_success_rate_all']:.4f} "
                          f"({abs(diff):.4f} {direction} than baseline)")

    if missing_variants:
        lines.append(f"\n## Pending\n")
        for vid in missing_variants:
            name = next(n for i, n, *_ in variant_configs if i == vid)
            lines.append(f"- **Variant {vid} ({name})**: evaluation still in progress. "
                          "Re-run this script after completion to include results.")

    lines.append("\n---\n*Generated by `collect_results.py`*\n")

    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    print(f"Scanning results in: {RESULTS_DIR}")
    rows = collect_all()
    print(f"Collected {len(rows)} per-task result rows")

    # CSV 1: per-task raw data
    per_task_path = os.path.join(OUTPUT_DIR, "results_per_task.csv")
    write_per_task_csv(rows, per_task_path)
    print(f"Wrote {per_task_path} ({len(rows)} rows)")

    # CSV 2: summary
    summary_rows = compute_summary(rows)
    summary_path = os.path.join(OUTPUT_DIR, "results_summary.csv")
    write_summary_csv(summary_rows, summary_path)
    print(f"Wrote {summary_path} ({len(summary_rows)} rows)")

    # CSV 3: per-task summary
    per_task_summary_rows = compute_per_task_summary(rows)
    per_task_summary_path = os.path.join(OUTPUT_DIR, "results_per_task_summary.csv")
    write_per_task_summary_csv(per_task_summary_rows, per_task_summary_path)
    print(f"Wrote {per_task_summary_path} ({len(per_task_summary_rows)} rows)")

    # Plotly charts
    plots_dir = os.path.join(OUTPUT_DIR, "plots")
    generate_plots(summary_rows, per_task_summary_rows, plots_dir)

    # Markdown report
    report_path = os.path.join(OUTPUT_DIR, "analysis_report.md")
    generate_report(summary_rows, per_task_summary_rows, report_path)
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
