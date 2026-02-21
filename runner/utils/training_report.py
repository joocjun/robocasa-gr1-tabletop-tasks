#!/usr/bin/env python3
"""Generate a markdown training report from a YAML config or shell script.

Usage:
    # Pretrain: pass the YAML config
    python runner/utils/training_report.py runner/pretrain/configs/egodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml 

    # Pretrain: pass the YAML config and fix the max_steps to 1 epoch
    python runner/utils/training_report.py runner/pretrain/configs/egodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml --one-epoch

    # Generate config on the fly and pipe it
    python runner/pretrain/make_config.py --datasets egodex_allex,vitra_allex --modality human_allex | \
        python runner/utils/training_report.py --stdin

    # Finetune: pass the shell script
    python runner/utils/training_report.py runner/finetune/gr1/finetune_gr1_tabletop.sh

    # Finetune with SLURM array variant
    python runner/utils/training_report.py runner/finetune/gr1/finetune_gr1_tabletop.sh --array-id 0

    # Save to file
    python runner/utils/training_report.py config.yaml -o report.md

    # Add SLURM context
    python runner/utils/training_report.py config.yaml --num-gpus 8 --num-nodes 1

    # Override max_steps to ~1 epoch (ceiled to nearest 1000)
    python runner/utils/training_report.py config.yaml --one-epoch
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Module 1: YAML Config Parser (pretrain)
# ---------------------------------------------------------------------------


def parse_yaml_config(text: str) -> dict:
    """Parse a pretrain YAML config and return a normalized config dict."""
    raw = yaml.safe_load(text)
    data = raw.get("data", {})
    model = raw.get("model", {})
    training = raw.get("training", {})

    datasets = []
    for ds in data.get("datasets", []):
        datasets.append({
            "dataset_paths": ds.get("dataset_paths", []),
            "embodiment_tag": ds.get("embodiment_tag", "unknown"),
            "mix_ratio": ds.get("mix_ratio", 1.0),
            "dataset_type": ds.get("dataset_type", ""),
        })

    return {
        "source_type": "pretrain_yaml",
        "datasets": datasets,
        "modality_config_paths": data.get("modality_config_paths", []),
        "use_relative_action": data.get("use_relative_action", False),
        "model": model,
        "training": training,
    }


# ---------------------------------------------------------------------------
# Module 2: Shell Script Parser (finetune)
# ---------------------------------------------------------------------------

_SBATCH_RE = re.compile(r"^#SBATCH\s+--(\S+?)(?:=(.+))?$")
_VAR_ASSIGN_RE = re.compile(r'^([A-Z_][A-Z_0-9]*)=(.*)$')
_VAR_REF_RE = re.compile(r'\$\{?([A-Z_][A-Z_0-9]*)\}?')


def _parse_sbatch(lines: list[str]) -> dict:
    """Extract #SBATCH directives."""
    sbatch = {}
    for line in lines:
        m = _SBATCH_RE.match(line.strip())
        if m:
            sbatch[m.group(1)] = m.group(2) if m.group(2) else "true"
    return sbatch


def _parse_array_blocks(text: str) -> dict[int, dict[str, str]]:
    """Parse `if [ $SLURM_ARRAY_ID -eq N ]; then ... fi/elif` blocks."""
    blocks = {}
    # Match both `if` and `elif` branches
    pattern = re.compile(
        r'(?:el)?if\s+\[\s+\$SLURM_ARRAY_ID\s+-eq\s+(\d+)\s+\];\s+then'
        r'\s*(.*?)(?=\nelif|\nelse|\nfi)',
        re.DOTALL,
    )
    for m in pattern.finditer(text):
        array_id = int(m.group(1))
        block_text = m.group(2)
        # Also capture the comment on the if line (e.g. ## Vanilla)
        header_match = re.search(
            r'(?:el)?if\s+\[.*-eq\s+' + str(array_id) + r'.*\].*?##\s*(.+)',
            text,
        )
        overrides = {}
        if header_match:
            overrides["_comment"] = header_match.group(1).strip()
        for line in block_text.strip().splitlines():
            vm = _VAR_ASSIGN_RE.match(line.strip())
            if vm:
                overrides[vm.group(1)] = vm.group(2).strip().strip('"').strip("'")
        blocks[array_id] = overrides
    return blocks


def _parse_variable_assignments(text: str) -> dict[str, str]:
    """Parse top-level VAR=value assignments (outside if blocks)."""
    variables = {}
    # Strip array blocks to avoid picking up overrides as defaults
    cleaned = re.sub(
        r'(?:el)?if\s+\[\s+\$SLURM_ARRAY_ID.*?(?=\nfi)',
        '',
        text,
        flags=re.DOTALL,
    )
    for line in cleaned.splitlines():
        line = line.strip()
        if line.startswith('#'):
            continue
        m = _VAR_ASSIGN_RE.match(line)
        if m:
            val = m.group(2).strip().strip('"').strip("'")
            variables[m.group(1)] = val
    return variables


def _resolve_vars(value: str, variables: dict[str, str], max_passes: int = 5) -> str:
    """Replace $VAR / ${VAR} references using known variables. Strip outer quotes."""
    result = value
    for _ in range(max_passes):
        prev = result
        def replacer(m):
            name = m.group(1)
            return variables.get(name, m.group(0))
        result = _VAR_REF_RE.sub(replacer, result)
        if result == prev:
            break
    # Strip outer quotes
    if len(result) >= 2 and result[0] == result[-1] and result[0] in ('"', "'"):
        result = result[1:-1]
    return result


def _parse_torchrun_args(text: str, variables: dict[str, str]) -> dict[str, str]:
    """Extract CLI args from the torchrun / launch_finetune.py command."""
    # Find the launch command (could span multiple lines with backslash continuation)
    launch_match = re.search(
        r'(?:uv run )?torchrun\s.*?launch_finetune\.py\s*\\?\s*(.*?)(?:\n\s*\n|\nRET_CODE|\Z)',
        text,
        re.DOTALL,
    )
    if not launch_match:
        return {}

    # Join continuation lines
    cmd_text = launch_match.group(0)
    cmd_text = cmd_text.replace('\\\n', ' ')
    cmd_text = ' '.join(cmd_text.split())

    args = {}
    # Match --flag value pairs (skip flags that start with $)
    tokens = cmd_text.split()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith('--') and not tok.startswith('--nproc'):
            key = tok.lstrip('-')
            # Check if next token is a value (not another flag) or if this is a boolean flag
            if i + 1 < len(tokens) and not tokens[i + 1].startswith('--'):
                val = tokens[i + 1]
                # Special case: color-jitter-params takes multiple values
                if key == 'color-jitter-params':
                    jitter_vals = []
                    j = i + 1
                    while j < len(tokens) and not tokens[j].startswith('--') and not tokens[j].startswith('$'):
                        jitter_vals.append(tokens[j])
                        j += 1
                    args[key] = ' '.join(jitter_vals)
                    i = j
                    continue
                val = _resolve_vars(val, variables)
                args[key] = val
                i += 2
            else:
                args[key] = "true"
                i += 1
        elif tok.startswith('$'):
            # Expanded flag variable (e.g. $RANDOM_DIFFUSION_FLAG)
            resolved = _resolve_vars(tok, variables)
            if resolved.startswith('--'):
                args[resolved.lstrip('-')] = "true"
            i += 1
        else:
            i += 1
    return args


def parse_shell_script(text: str, array_id: int | None = None, script_path: str | None = None) -> dict:
    """Parse a finetune shell script and return a normalized config dict."""
    lines = text.splitlines()
    sbatch = _parse_sbatch(lines)
    base_vars = _parse_variable_assignments(text)
    array_blocks = _parse_array_blocks(text)

    # Determine script type
    is_finetune = "launch_finetune.py" in text
    is_pretrain_sh = "launch_train.py" in text

    # Build effective variables for a specific array_id
    effective_vars = dict(base_vars)

    # Infer BASE_PATH from script location if not statically assigned
    bp = effective_vars.get("BASE_PATH", "")
    if script_path and (not bp or bp.startswith("$(") or bp.startswith("`")):
        effective_vars["BASE_PATH"] = _infer_repo_root(script_path)
    if array_id is not None and array_id in array_blocks:
        for k, v in array_blocks[array_id].items():
            if not k.startswith("_"):
                effective_vars[k] = v

    # Resolve conditional flags (e.g. TUNE_VISUAL_FLAG based on TUNE_VISUAL)
    flag_mappings = {
        "TUNE_VISUAL": ("TUNE_VISUAL_FLAG", "--tune-visual"),
        "RANDOM_DIFFUSION": ("RANDOM_DIFFUSION_FLAG", "--random-diffusion"),
        "OVERRIDE_PRETRAINING_STATISTICS": ("OVERRIDE_PRETRAINING_STATISTICS_FLAG", "--override-pretraining-statistics"),
    }
    for var_name, (flag_var, flag_value) in flag_mappings.items():
        if effective_vars.get(var_name) == "true":
            effective_vars[flag_var] = flag_value
        elif effective_vars.get(var_name) == "false":
            effective_vars[flag_var] = ""

    # Resolve conditional learning rate from shell logic
    # Parse `if [ "$EMBODIMENT_TAG" = "GR1" ]; then LEARNING_RATE=3e-5` etc.
    lr_blocks = re.finditer(
        r'if\s+\[\s+"\$EMBODIMENT_TAG"\s*=\s*"(\w+)"\s*\];\s*then\s*\n\s*LEARNING_RATE=(\S+)',
        text,
    )
    for lr_m in lr_blocks:
        if effective_vars.get("EMBODIMENT_TAG") == lr_m.group(1):
            effective_vars["LEARNING_RATE"] = lr_m.group(2)
    elif_lr_blocks = re.finditer(
        r'elif\s+\[\s+"\$EMBODIMENT_TAG"\s*=\s*"(\w+)"\s*\];\s*then\s*\n\s*LEARNING_RATE=(\S+)',
        text,
    )
    for lr_m in elif_lr_blocks:
        if effective_vars.get("EMBODIMENT_TAG") == lr_m.group(1):
            effective_vars["LEARNING_RATE"] = lr_m.group(2)

    # Parse torchrun CLI args
    cli_args = _parse_torchrun_args(text, effective_vars)

    # Build the config dict
    # Normalize CLI arg keys: --global-batch-size -> global_batch_size
    training = {}
    model_keys = {
        "base-model-path", "tune-visual", "random-diffusion",
        "override-pretraining-statistics", "color-jitter-params",
    }
    model = {}
    dataset_path = None
    modality_config_path = None
    embodiment_tag = None

    for k, v in cli_args.items():
        norm_key = k.replace("-", "_")
        if k == "dataset-path":
            dataset_path = v
        elif k == "modality-config-path":
            modality_config_path = v
        elif k == "embodiment-tag":
            embodiment_tag = v
        elif k in model_keys:
            model[norm_key] = v
        else:
            training[norm_key] = v

    # Build dataset list
    datasets = []
    if dataset_path:
        datasets.append({
            "dataset_paths": [dataset_path],
            "embodiment_tag": embodiment_tag or "unknown",
            "mix_ratio": 1.0,
        })

    modality_config_paths = [modality_config_path] if modality_config_path else []

    # Parse SLURM GPU/node info
    num_gpus = int(sbatch.get("gpus-per-node", effective_vars.get("NUM_GPUS", "8")))
    num_nodes = int(sbatch.get("nodes", "1"))

    # Parse array range
    array_range = sbatch.get("array", None)

    # Resolve variable references in array block values for display
    resolved_blocks = {}
    for aid, overrides in array_blocks.items():
        resolved = {}
        for k, v in overrides.items():
            if k.startswith("_"):
                resolved[k] = v
            else:
                resolved[k] = _resolve_vars(v, effective_vars)
        resolved_blocks[aid] = resolved

    return {
        "source_type": "finetune_shell",
        "datasets": datasets,
        "modality_config_paths": modality_config_paths,
        "model": model,
        "training": training,
        "sbatch": sbatch,
        "num_gpus": num_gpus,
        "num_nodes": num_nodes,
        "array_range": array_range,
        "array_blocks": resolved_blocks,
        "selected_array_id": array_id,
    }


# ---------------------------------------------------------------------------
# Module 3: Dataset Stats Aggregator
# ---------------------------------------------------------------------------


def _read_info_json(dataset_path: str) -> dict | None:
    """Try to read meta/info.json from a dataset path."""
    p = Path(dataset_path)
    # Direct: <path>/meta/info.json
    info_path = p / "meta" / "info.json"
    if info_path.exists():
        with open(info_path) as f:
            return json.load(f)
    # Subdirectories: <path>/*/meta/info.json (e.g. resolutions)
    for sub in sorted(p.iterdir()) if p.exists() else []:
        if sub.is_dir():
            info_path = sub / "meta" / "info.json"
            if info_path.exists():
                with open(info_path) as f:
                    return json.load(f)
    return None


def aggregate_dataset_stats(datasets: list[dict]) -> list[dict]:
    """Aggregate stats across all datasets, grouped by embodiment_tag."""
    groups: dict[str, dict] = {}

    for ds in datasets:
        tag = ds.get("embodiment_tag", "unknown")
        if tag not in groups:
            groups[tag] = {
                "embodiment_tag": tag,
                "total_frames": 0,
                "total_episodes": 0,
                "total_tasks": 0,
                "num_paths": 0,
                "num_paths_found": 0,
                "robot_type": None,
                "fps": None,
                "mix_ratio": ds.get("mix_ratio", 1.0),
            }
        group = groups[tag]
        group["mix_ratio"] = ds.get("mix_ratio", group["mix_ratio"])

        for path in ds.get("dataset_paths", []):
            group["num_paths"] += 1
            info = _read_info_json(path)
            if info is None:
                print(f"  WARNING: No meta/info.json found at {path}", file=sys.stderr)
                continue
            group["num_paths_found"] += 1
            group["total_frames"] += info.get("total_frames", 0)
            group["total_episodes"] += info.get("total_episodes", 0)
            group["total_tasks"] += info.get("total_tasks", 0)
            if group["robot_type"] is None:
                group["robot_type"] = info.get("robot_type")
            if group["fps"] is None:
                group["fps"] = info.get("fps")

    return list(groups.values())


# ---------------------------------------------------------------------------
# Module 4: Modality Config Reader (regex-based, no gr00t imports)
# ---------------------------------------------------------------------------

_RANGE_RE = re.compile(r'delta_indices\s*=\s*list\(range\((\d+)\)\)')
_DELTA_LIST_RE = re.compile(r'delta_indices\s*=\s*\[([^\]]*)\]')
_KEYS_RE = re.compile(r'modality_keys\s*=\s*\[(.*?)\]', re.DOTALL)
_REP_RE = re.compile(r'rep\s*=\s*ActionRepresentation\.(\w+)')
_SINCOS_RE = re.compile(r'sin_cos_embedding_keys\s*=\s*\[(.*?)\]', re.DOTALL)


def _extract_strings(text: str) -> list[str]:
    """Extract quoted strings from a list-like text fragment."""
    return re.findall(r'"([^"]+)"', text)


def _find_balanced_parens(text: str, start: int) -> str:
    """Find the balanced parenthesized body starting at `(` at position start."""
    depth = 0
    i = start
    while i < len(text):
        if text[i] == '(':
            depth += 1
        elif text[i] == ')':
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
        i += 1
    return text[start + 1:]


def parse_modality_config(path: str) -> dict | None:
    """Parse a modality config Python file using regex."""
    p = Path(path)
    if not p.exists():
        print(f"  WARNING: Modality config not found: {path}", file=sys.stderr)
        return None
    text = p.read_text()

    result = {"path": path, "filename": p.name, "sections": {}}

    # Find each section by locating "key": ModalityConfig( and then balancing parens
    section_starts = re.compile(r'"(\w+)"\s*:\s*ModalityConfig\s*\(')
    for m in section_starts.finditer(text):
        section_name = m.group(1)
        paren_pos = text.index('(', m.start() + len(m.group(1)))
        body = _find_balanced_parens(text, paren_pos)

        section = {}

        # delta_indices
        range_m = _RANGE_RE.search(body)
        if range_m:
            section["horizon"] = int(range_m.group(1))
        else:
            list_m = _DELTA_LIST_RE.search(body)
            if list_m:
                indices = [x.strip() for x in list_m.group(1).split(",") if x.strip()]
                section["horizon"] = len(indices)

        # modality_keys
        keys_m = _KEYS_RE.search(body)
        if keys_m:
            section["modality_keys"] = _extract_strings(keys_m.group(1))

        # sin_cos_embedding_keys
        sincos_m = _SINCOS_RE.search(body)
        if sincos_m:
            section["sin_cos_embedding_keys"] = _extract_strings(sincos_m.group(1))

        # action_configs (for action section)
        if section_name == "action":
            reps = _REP_RE.findall(body)
            if reps:
                section["action_representations"] = reps

            # Match action_configs comments to keys
            keys = section.get("modality_keys", [])
            if keys and reps and len(keys) == len(reps):
                section["key_representations"] = dict(zip(keys, reps))

        result["sections"][section_name] = section

    return result


# ---------------------------------------------------------------------------
# Module 5: Report Formatter
# ---------------------------------------------------------------------------


def _fmt_num(n: int | float) -> str:
    """Format a number with commas."""
    if isinstance(n, float):
        return f"{n:,.1f}"
    return f"{n:,}"


def format_report(
    config: dict,
    dataset_stats: list[dict],
    modality_configs: list[dict],
    num_gpus: int,
    num_nodes: int,
) -> str:
    """Format the complete training report as markdown."""
    lines = []
    source_type = config.get("source_type", "unknown")
    lines.append(f"# Training Report")
    lines.append(f"")

    # --- Dataset Summary ---
    lines.append("## Dataset Summary")
    lines.append("")
    if dataset_stats:
        lines.append("| Embodiment | Robot Type | Datasets | Episodes | Frames | Tasks | FPS | Mix Ratio |")
        lines.append("|---|---|---|---|---|---|---|---|")
        grand_frames = 0
        grand_episodes = 0
        grand_tasks = 0
        for g in dataset_stats:
            found = g["num_paths_found"]
            total = g["num_paths"]
            ds_str = f"{found}/{total}" if found != total else str(total)
            frames = g["total_frames"]
            episodes = g["total_episodes"]
            tasks = g["total_tasks"]
            grand_frames += frames
            grand_episodes += episodes
            grand_tasks += tasks
            robot = g["robot_type"] or "N/A"
            fps = g["fps"] or "N/A"
            fps_str = str(fps) if fps != "N/A" else fps
            lines.append(
                f"| {g['embodiment_tag']} | {robot} | {ds_str} | "
                f"{_fmt_num(episodes)} | {_fmt_num(frames)} | "
                f"{_fmt_num(tasks)} | {fps_str} | {g['mix_ratio']} |"
            )
        if len(dataset_stats) > 1:
            lines.append(
                f"| **Total** | | | "
                f"**{_fmt_num(grand_episodes)}** | **{_fmt_num(grand_frames)}** | "
                f"**{_fmt_num(grand_tasks)}** | | |"
            )
    else:
        lines.append("_No datasets found._")
    lines.append("")

    # --- Modality Configurations ---
    lines.append("## Modality Configurations")
    lines.append("")
    for mc in modality_configs:
        if mc is None:
            continue
        lines.append(f"### `{mc['filename']}`")
        lines.append("")

        for section_name in ["video", "state", "action", "language"]:
            sec = mc["sections"].get(section_name)
            if not sec:
                continue
            horizon = sec.get("horizon", "N/A")
            keys = sec.get("modality_keys", [])
            lines.append(f"**{section_name}** (horizon={horizon})")

            if section_name == "action" and "key_representations" in sec:
                lines.append("")
                lines.append("| Joint Group | Representation |")
                lines.append("|---|---|")
                for k, r in sec["key_representations"].items():
                    lines.append(f"| {k} | {r} |")
            elif keys:
                lines.append(f"  keys: `{'`, `'.join(keys)}`")

            if "sin_cos_embedding_keys" in sec:
                sincos = sec["sin_cos_embedding_keys"]
                lines.append(f"  sin_cos_embedding: `{'`, `'.join(sincos)}`")

            lines.append("")

    # --- Training Configuration ---
    lines.append("## Training Configuration")
    lines.append("")
    training = config.get("training", {})
    model = config.get("model", {})

    # Compute per-GPU batch size
    # NOTE: global_batch_size = per_device_batch * num_gpus (does NOT include accumulation)
    # The effective batch per optimizer step = global_batch_size * gradient_accumulation_steps
    global_bs = training.get("global_batch_size", training.get("global_batch_size"))
    if global_bs is not None:
        global_bs = int(global_bs)
    grad_accum = int(training.get("gradient_accumulation_steps", 1))
    total_gpus = num_gpus * num_nodes
    per_gpu_bs = None
    if global_bs and total_gpus:
        per_gpu_bs = global_bs // total_gpus

    lines.append("| Parameter | Value |")
    lines.append("|---|---|")

    # Training params to display
    training_display = [
        ("global_batch_size", "Global Batch Size"),
        ("gradient_accumulation_steps", "Gradient Accumulation Steps"),
        ("learning_rate", "Learning Rate"),
        ("max_steps", "Max Steps"),
        ("warmup_ratio", "Warmup Ratio"),
        ("weight_decay", "Weight Decay"),
        ("save_steps", "Save Steps"),
        ("save_total_limit", "Save Total Limit"),
        ("dataloader_num_workers", "Dataloader Workers"),
        ("optim", "Optimizer"),
        ("start_from_checkpoint", "Start From Checkpoint"),
        ("use_wandb", "Use W&B"),
        ("wandb_project", "W&B Project"),
        ("experiment_name", "Experiment Name"),
        ("deepspeed_stage", "DeepSpeed Stage"),
    ]
    for key, label in training_display:
        val = training.get(key)
        if val is not None:
            # Skip values that are mostly unresolved shell expressions
            val_str = str(val)
            if "${" in val_str or "$(" in val_str:
                continue
            lines.append(f"| {label} | {val} |")

    lines.append(f"| Num GPUs | {num_gpus} |")
    lines.append(f"| Num Nodes | {num_nodes} |")
    lines.append(f"| Total GPUs | {total_gpus} |")
    if per_gpu_bs is not None:
        lines.append(f"| Per-GPU Batch Size | {per_gpu_bs} |")
    lines.append("")

    # Base model path (from either model or training section)
    base_model = model.get("base_model_path") or training.get("start_from_checkpoint")
    if base_model:
        lines.append(f"**Base Model**: `{base_model}`")
        lines.append("")

    # --- Trainable Components ---
    trainable_keys = [
        ("tune_llm", "LLM"),
        ("tune_visual", "Visual Encoder"),
        ("tune_projector", "Projector"),
        ("tune_diffusion_model", "Diffusion Model"),
    ]
    has_trainable = any(k in model for k, _ in trainable_keys)
    if has_trainable:
        lines.append("## Trainable Components")
        lines.append("")
        lines.append("| Component | Trainable |")
        lines.append("|---|---|")
        for key, label in trainable_keys:
            val = model.get(key)
            if val is not None:
                display = "Yes" if str(val).lower() == "true" else "No"
                lines.append(f"| {label} | {display} |")
        lines.append("")

    # Other model params
    other_model_keys = [
        ("random_diffusion", "Random Diffusion"),
        ("state_dropout_prob", "State Dropout Prob"),
        ("use_relative_action", "Use Relative Action"),
        ("override_pretraining_statistics", "Override Pretrain Stats"),
        ("color_jitter_params", "Color Jitter"),
    ]
    other_model_items = [(k, l) for k, l in other_model_keys if k in model]
    if other_model_items:
        lines.append("## Model Settings")
        lines.append("")
        lines.append("| Setting | Value |")
        lines.append("|---|---|")
        for key, label in other_model_items:
            lines.append(f"| {label} | {model[key]} |")
        lines.append("")

    # --- Epoch Calculation ---
    # effective_bs = global_batch_size * gradient_accumulation_steps (samples per optimizer step)
    if dataset_stats and global_bs:
        effective_bs = global_bs * grad_accum
        grand_frames = sum(g["total_frames"] for g in dataset_stats)
        if grand_frames > 0:
            steps_per_epoch = grand_frames / effective_bs
            lines.append("## Epoch Estimate")
            lines.append("")
            lines.append(f"- Total dataset frames: {_fmt_num(grand_frames)}")
            lines.append(f"- Effective batch size: {_fmt_num(effective_bs)} ({_fmt_num(global_bs)} global_batch_size x {grad_accum} grad_accum)")
            lines.append(f"- Steps per epoch: **{_fmt_num(int(steps_per_epoch))}** ({_fmt_num(grand_frames)} frames / {_fmt_num(effective_bs)} effective batch)")

            max_steps = training.get("max_steps")
            if max_steps:
                max_steps = int(max_steps)
                total_samples = max_steps * effective_bs
                epochs = total_samples / grand_frames
                lines.append(f"- Total training samples: {_fmt_num(total_samples)} ({_fmt_num(max_steps)} steps x {_fmt_num(effective_bs)} effective batch)")
                lines.append(f"- Effective epochs: **{epochs:.1f}**")
            lines.append("")

    # --- Ablation Variants (for array scripts) ---
    array_blocks = config.get("array_blocks", {})
    if array_blocks:
        selected = config.get("selected_array_id")
        lines.append("## SLURM Array Variants")
        lines.append("")

        # Collect all override keys across blocks
        all_keys = set()
        for overrides in array_blocks.values():
            all_keys.update(k for k in overrides if not k.startswith("_"))
        all_keys = sorted(all_keys)

        header = "| Array ID | Comment | " + " | ".join(all_keys) + " |"
        sep = "|---|---|" + "|".join(["---"] * len(all_keys)) + "|"
        lines.append(header)
        lines.append(sep)
        for aid in sorted(array_blocks.keys()):
            overrides = array_blocks[aid]
            comment = overrides.get("_comment", "")
            marker = " *" if aid == selected else ""
            vals = [overrides.get(k, "") for k in all_keys]
            row = f"| {aid}{marker} | {comment} | " + " | ".join(vals) + " |"
            lines.append(row)
        if selected is not None:
            lines.append("")
            lines.append(f"_* = selected variant (--array-id {selected})_")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _infer_repo_root(filepath: str) -> str:
    """Infer the repo root from a script's path (walk up to find .git or runner/)."""
    p = Path(filepath).resolve().parent
    for _ in range(10):
        if (p / ".git").exists() or (p / "runner").exists():
            return str(p)
        p = p.parent
    return str(Path.cwd())


def detect_and_parse(filepath: str | None, stdin_text: str | None, array_id: int | None) -> dict:
    """Auto-detect input type and parse."""
    if stdin_text is not None:
        return parse_yaml_config(stdin_text)

    if filepath is None:
        print("ERROR: No input file or --stdin provided", file=sys.stderr)
        sys.exit(1)

    ext = Path(filepath).suffix.lower()
    text = Path(filepath).read_text()

    if ext in (".yaml", ".yml"):
        return parse_yaml_config(text)
    elif ext == ".sh":
        return parse_shell_script(text, array_id=array_id, script_path=filepath)
    else:
        # Try YAML first, fall back to shell
        try:
            yaml.safe_load(text)
            return parse_yaml_config(text)
        except yaml.YAMLError:
            return parse_shell_script(text, array_id=array_id, script_path=filepath)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a training report from a YAML config or shell script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to YAML config or shell script",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read YAML config from stdin",
    )
    parser.add_argument(
        "--array-id",
        type=int,
        default=None,
        help="SLURM array task ID for shell scripts with array variants",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="Number of GPUs per node (overrides auto-detection)",
    )
    parser.add_argument(
        "--num-nodes",
        type=int,
        default=None,
        help="Number of nodes (overrides auto-detection)",
    )
    parser.add_argument(
        "--one-epoch",
        action="store_true",
        help="Override max_steps to ~1 epoch (ceiled to nearest 1000)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output file path (default: stdout)",
    )
    args = parser.parse_args()

    stdin_text = None
    if args.stdin:
        stdin_text = sys.stdin.read()

    config = detect_and_parse(args.input, stdin_text, args.array_id)

    # Resolve num_gpus / num_nodes
    num_gpus = args.num_gpus or config.get("num_gpus", 8)
    num_nodes = args.num_nodes or config.get("num_nodes", 1)

    # Aggregate dataset stats
    print("Scanning datasets...", file=sys.stderr)
    dataset_stats = aggregate_dataset_stats(config.get("datasets", []))

    # Override max_steps for ~1 epoch if requested
    if args.one_epoch:
        training_cfg = config.get("training", {})
        global_bs = training_cfg.get("global_batch_size")
        if global_bs is not None:
            global_bs = int(global_bs)
        grad_accum = int(training_cfg.get("gradient_accumulation_steps", 1))
        grand_frames = sum(g["total_frames"] for g in dataset_stats)
        if global_bs and grand_frames > 0:
            effective_bs = global_bs * grad_accum
            steps_per_epoch = grand_frames / effective_bs
            save_steps = int(training_cfg.get("save_steps", 1000))
            one_epoch_steps = round(steps_per_epoch / save_steps) * save_steps
            if one_epoch_steps == 0:
                one_epoch_steps = save_steps
            config["training"]["max_steps"] = str(one_epoch_steps)
            print(f"--one-epoch: setting max_steps={one_epoch_steps} (rounded to save_steps={save_steps}, effective_bs={effective_bs})", file=sys.stderr)
        else:
            print("WARNING: --one-epoch requires global_batch_size and dataset frames", file=sys.stderr)

    # Parse modality configs
    modality_configs = []
    for path in config.get("modality_config_paths", []):
        mc = parse_modality_config(path)
        modality_configs.append(mc)

    # Write back updated max_steps to the source file if --one-epoch was used
    if args.one_epoch and args.input and not args.stdin:
        input_path = Path(args.input)
        text = input_path.read_text()
        one_epoch_steps = config["training"].get("max_steps")
        if one_epoch_steps is not None:
            if input_path.suffix.lower() in (".yaml", ".yml"):
                # Replace max_steps value in YAML
                text = re.sub(
                    r'(max_steps:\s*)\d+',
                    rf'\g<1>{one_epoch_steps}',
                    text,
                )
            elif input_path.suffix.lower() == ".sh":
                # Replace MAX_STEPS variable assignment in shell script
                text = re.sub(
                    r'(MAX_STEPS=)\d+',
                    rf'\g<1>{one_epoch_steps}',
                    text,
                )
            input_path.write_text(text)
            print(f"--one-epoch: updated max_steps={one_epoch_steps} in {args.input}", file=sys.stderr)

    # Format and output
    report = format_report(config, dataset_stats, modality_configs, num_gpus, num_nodes)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(report + "\n")
        print(f"Report written to {args.output}", file=sys.stderr)
    else:
        print(report)


if __name__ == "__main__":
    main()
