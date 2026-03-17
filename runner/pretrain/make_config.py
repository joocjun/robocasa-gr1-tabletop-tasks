#!/usr/bin/env python3
"""Generate pretrain YAML configs from simple flags.

Usage examples:
    # Egodex ALLEX only (matches old egodex_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex --modality human_allex -o runner/pretrain/configs/egodex_allex_dataset.yaml

    # Egodex ALLEX relative (matches old egodex_relative_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex --modality human_allex_relative --relative-action -o runner/pretrain/configs/egodex_allex_relative_dataset.yaml

    # Egodex GR1 only (matches old egodex_gr1_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_gr1 --modality gr1 -o runner/pretrain/configs/egodex_gr1_dataset.yaml



    # Continual (matches old egodex_allex_and_gr1_continual_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1 --modality human_allex_relative,gr1 --no-random-diffusion -o runner/pretrain/configs/egodex_allex_and_gr1_continual_dataset.yaml

    # VITRA ALLEX (matches old vitra_dataset.yaml)
    python runner/pretrain/make_config.py --datasets vitra_allex --modality human_allex --dataloader-num-workers 4 -o runner/pretrain/configs/vitra_allex_dataset.yaml

    # VITRA ALLEX relative (matches old vitra_dataset.yaml)
    python runner/pretrain/make_config.py --datasets vitra_allex --modality human_allex_relative --relative-action --dataloader-num-workers 4 -o runner/pretrain/configs/vitra_allex_relative_dataset.yaml

    # VITRA GR1 (matches old vitra_gr1_dataset.yaml)
    python runner/pretrain/make_config.py --datasets vitra_gr1 --modality gr1 --dataloader-num-workers 4 -o runner/pretrain/configs/vitra_gr1_dataset.yaml



    

 

    # A. Everything + Tabletop
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1,vitra_allex,vitra_gr1,gr1_tabletop --modality human_allex_relative,gr1,gr1_tabletop -o runner/pretrain/configs/egodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml

    # B. Everything (matches old egodex_and_vitra_allex_and_gr1.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1,vitra_allex,vitra_gr1 --modality human_allex_relative,gr1 -o runner/pretrain/configs/egodex_and_vitra_allex_and_gr1_dataset.yaml


    # C. Combined ALLEX+GR1 (matches old egodex_allex_and_gr1_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1 --modality human_allex_relative,gr1 -o runner/pretrain/configs/egodex_allex_and_gr1_dataset.yaml

    # D-abs. VITRA ALLEX and GR1 (matches old vitra_allex_and_gr1_dataset.yaml)
    python runner/pretrain/make_config.py --datasets vitra_allex,vitra_gr1 --modality human_allex,gr1 -o runner/pretrain/configs/vitra_allex_and_gr1_dataset.yaml

    # E-abs. Egodex + VITRA ALLEX (matches old egodex_and_vitra_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,vitra_allex --modality human_allex -o runner/pretrain/configs/egodex_and_vitra_allex_dataset.yaml

    # F. Egodex + VITRA GR1 
    python runner/pretrain/make_config.py --datasets egodex_gr1,vitra_gr1 --modality gr1 -o runner/pretrain/configs/egodex_and_vitra_gr1_dataset.yaml


    --- 

    # A-abs. Everything + Tabletop
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1,vitra_allex,vitra_gr1,gr1_tabletop --modality human_allex,gr1,gr1_tabletop -o runner/pretrain/configs/egodex_and_vitra_allexabs_and_gr1_and_tabletop_dataset.yaml

    # B-abs. Everything (matches old egodex_and_vitra_allex_and_gr1.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1,vitra_allex,vitra_gr1 --modality human_allex,gr1 -o runner/pretrain/configs/egodex_and_vitra_allexabs_and_gr1_dataset.yaml


    # C-abs. Combined ALLEX+GR1 (matches old egodex_allex_and_gr1_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1 --modality human_allex,gr1 -o runner/pretrain/configs/egodex_allexabs_and_gr1_dataset.yaml
    

    # D-rel. VITRA ALLEX and GR1 (matches old vitra_allex_and_gr1_dataset.yaml)
    python runner/pretrain/make_config.py --datasets vitra_allex,vitra_gr1 --modality human_allex_relative,gr1 -o runner/pretrain/configs/vitra_allexrel_and_gr1_dataset.yaml

    # E-rel. Egodex + VITRA ALLEX (matches old egodex_and_vitra_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,vitra_allex --modality human_allex_relative -o runner/pretrain/configs/egodex_and_vitra_allexrel_dataset.yaml



    # A-bsz1024. Everything + Tabletop + global batch size 1024 
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1,vitra_allex,vitra_gr1,gr1_tabletop --modality human_allex_relative,gr1,gr1_tabletop -gbs 1024 -o runner/pretrain/configs/bsz1024_egodex_and_vitra_allex_and_gr1_and_tabletop_dataset.yaml

    # B-bsz1024. Everythin + global batch size 1024 (matches old egodex_and_vitra_allex_and_gr1.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1,vitra_allex,vitra_gr1 --modality human_allex_relative,gr1 -gbs 1024 -o runner/pretrain/configs/bsz1024_egodex_and_vitra_allex_and_gr1_dataset.yaml


    # C-bsz1024. Combined ALLEX+GR1 + global batch size 1024 (matches old egodex_allex_and_gr1_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1 --modality human_allex_relative,gr1 -gbs 1024 -o runner/pretrain/configs/bsz1024_egodex_allex_and_gr1_dataset.yaml

    # D-abs-bsz1024. VITRA ALLEX and GR1 + global batch size 1024 (matches old vitra_allex_and_gr1_dataset.yaml)
    python runner/pretrain/make_config.py --datasets vitra_allex,vitra_gr1 --modality human_allex,gr1 -gbs 1024 -o runner/pretrain/configs/bsz1024_vitra_allex_and_gr1_dataset.yaml

    # E-abs-bsz1024. Egodex + VITRA ALLEX (matches old egodex_and_vitra_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,vitra_allex --modality human_allex -gbs 1024 -o runner/pretrain/configs/bsz1024_egodex_and_vitra_allex_dataset.yaml

    # F-bsz1024. Egodex + VITRA GR1 
    python runner/pretrain/make_config.py --datasets egodex_gr1,vitra_gr1 --modality gr1 -gbs 1024 -o runner/pretrain/configs/bsz1024_egodex_and_vitra_gr1_dataset.yaml


    --- 

    # A-abs-bsz1024. Everything + Tabletop + global batch size 1024
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1,vitra_allex,vitra_gr1,gr1_tabletop --modality human_allex,gr1,gr1_tabletop -gbs 1024 -o runner/pretrain/configs/bsz1024_egodex_and_vitra_allexabs_and_gr1_and_tabletop_dataset.yaml

    # B-abs-bsz1024. Everything + global batch size 1024 (matches old egodex_and_vitra_allex_and_gr1.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1,vitra_allex,vitra_gr1 --modality human_allex,gr1 -gbs 1024 -o runner/pretrain/configs/bsz1024_egodex_and_vitra_allexabs_and_gr1_dataset.yaml


    # C-abs-bsz1024. Combined ALLEX+GR1 + global batch size 1024 (matches old egodex_allex_and_gr1_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1 --modality human_allex,gr1 -gbs 1024 -o runner/pretrain/configs/bsz1024_egodex_allexabs_and_gr1_dataset.yaml
    

    # D-rel-bsz1024. VITRA ALLEX and GR1 + global batch size 1024 (matches old vitra_allex_and_gr1_dataset.yaml)
    python runner/pretrain/make_config.py --datasets vitra_allex,vitra_gr1 --modality human_allex_relative,gr1 -gbs 1024 -o runner/pretrain/configs/bsz1024_vitra_allexrel_and_gr1_dataset.yaml

    # E-rel-bsz1024. Egodex + VITRA ALLEX + global batch size 1024 (matches old egodex_and_vitra_dataset.yaml)
    python runner/pretrain/make_config.py --datasets egodex_allex,vitra_allex --modality human_allex_relative -gbs 1024 -o runner/pretrain/configs/bsz1024_egodex_and_vitra_allexrel_dataset.yaml

"""

import argparse
import sys
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]  # runner/pretrain -> repo root

EGODEX_ALLEX_BASE = "/fsx/ns1/datasets/egodex_RobotName.ALLEX_multi_upper_left_camera_optical_v6_lerobot/allex"
EGODEX_GR1_BASE = "/fsx/ns1/datasets/egodex_RobotName.GR1_multi_egoview_camera_v6_lerobot/gr1"
VITRA_ALLEX_BASE = "/fsx/ns1/datasets/vitra_RobotName.ALLEX_multi_upper_left_camera_optical_v6_lerobot/allex"
VITRA_GR1_BASE = "/fsx/ns1/datasets/vitra_RobotName.GR1_multi_egoview_camera_v6_lerobot/gr1"
GR1_TABLETOP_BASE = "/fsx/ns1/datasets/gr1_mg_gr00t_2400"

# Inpainted variants (same structure, hand-inpainted images)
EGODEX_ALLEX_INPAINTED_BASE = "/fsx/ns1/datasets/egodex_RobotName.ALLEX_multi_upper_left_camera_optical_v6_inpainted_lerobot/allex"
EGODEX_GR1_INPAINTED_BASE = "/fsx/ns1/datasets/egodex_RobotName.GR1_multi_egoview_camera_v6_inpainted_lerobot/gr1"
VITRA_ALLEX_INPAINTED_BASE = "/fsx/ns1/datasets/vitra_RobotName.ALLEX_multi_upper_left_camera_optical_v6_inpainted_lerobot/allex"
VITRA_GR1_INPAINTED_BASE = "/fsx/ns1/datasets/vitra_RobotName.GR1_multi_egoview_camera_v6_inpainted_lerobot/gr1"

INPAINTED_BASE_PATHS = {
    "egodex_allex": EGODEX_ALLEX_INPAINTED_BASE,
    "egodex_gr1": EGODEX_GR1_INPAINTED_BASE,
    "vitra_allex": VITRA_ALLEX_INPAINTED_BASE,
    "vitra_gr1": VITRA_GR1_INPAINTED_BASE,
}

MODALITY_CONFIG_PATHS = {
    ##NOTE(SJ): Old per-source configs kept for backward compatibility
    "human_allex": str(REPO_ROOT / "configs" / "human_allex.py"),
    "human_allex_relative": str(REPO_ROOT / "configs" / "human_allex_relative_config.py"),
    "gr1": str(REPO_ROOT / "configs" / "gr1_config.py"),
    "gr1_tabletop": str(REPO_ROOT / "configs" / "gr1_tabletop_config.py"),
    ##NOTE(SJ): Unified configs — all data sources for the same robot share one embodiment tag.
    ## Use these for cross-dataset transfer (e.g., human retargeting + sim teleop).
    "unified_gr1": str(REPO_ROOT / "configs" / "unified_gr1_config.py"),
    "unified_allex": str(REPO_ROOT / "configs" / "unified_allex_config.py"),
}

# Which embodiment_tags each modality config actually registers via register_modality_config().
# This must match the EmbodimentTag values in each config .py file.
MODALITY_REGISTERED_TAGS = {
    "human_allex": {"allex_human"},
    "human_allex_relative": {"allex_human"},
    "gr1": {"gr1_human"},
    "gr1_tabletop": {"gr1", "new_embodiment"},
    "unified_gr1": {"gr1"},
    "unified_allex": {"allex_human"},
}

DATASET_INFO = {
    "egodex_allex": {
        "base_path": EGODEX_ALLEX_BASE,
        "task_file": "egodex_tasks.txt",
        "embodiment_tag": "allex_human",
    },
    "egodex_gr1": {
        "base_path": EGODEX_GR1_BASE,
        "task_file": "egodex_tasks.txt",
        ##NOTE(SJ): Changed from "gr1_human" to "gr1" for unified embodiment tag.
        ## All GR1 data sources now share slot 20 for cross-dataset transfer.
        "embodiment_tag": "gr1",
    },
    "vitra_allex": {
        "base_path": VITRA_ALLEX_BASE,
        "resolution_file": "vitra_allex_resolutions.txt",
        "embodiment_tag": "allex_human",
    },
    "vitra_gr1": {
        "base_path": VITRA_GR1_BASE,
        "resolution_file": "vitra_gr1_resolutions.txt",
        ##NOTE(SJ): Changed from "gr1_human" to "gr1" for unified embodiment tag.
        "embodiment_tag": "gr1",
    },
    "gr1_tabletop": {
        "base_path": GR1_TABLETOP_BASE,
        "embodiment_tag": "gr1",
    },
}


def _load_lines(filename: str) -> list[str]:
    """Load non-empty lines from a file in the datasets/ directory."""
    path = SCRIPT_DIR / "datasets" / filename
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _build_dataset_paths(dataset_name: str, inpainted: bool = False) -> list[str]:
    """Build the full dataset_paths list for a given dataset source."""
    info = DATASET_INFO[dataset_name]
    if inpainted:
        if dataset_name not in INPAINTED_BASE_PATHS:
            raise ValueError(f"No inpainted variant for dataset: {dataset_name}")
        base = INPAINTED_BASE_PATHS[dataset_name]
    else:
        base = info["base_path"]

    if "task_file" in info:
        tasks = _load_lines(info["task_file"])
        return [f"{base}/{task}" for task in tasks]
    elif "resolution_file" in info:
        resolutions = _load_lines(info["resolution_file"])
        return [f"{base}/{res}" for res in resolutions]
    else:
        return [base]


def build_config(
    datasets: list[str],
    modalities: list[str],
    relative_action: bool = False,
    no_random_diffusion: bool = False,
    dataloader_num_workers: int = 12,
    global_batch_size: int = 4096,
    gradient_accumulation_steps: int = 1,
    max_steps: int = 120000,
    inpainted: bool = False,
) -> dict:
    """Build the full YAML config dict."""

    # --- data section ---
    modality_config_paths = [MODALITY_CONFIG_PATHS[m] for m in modalities]

    dataset_entries = []
    for ds_name in datasets:
        info = DATASET_INFO[ds_name]
        entry = {
            "dataset_paths": _build_dataset_paths(ds_name, inpainted=inpainted),
            "embodiment_tag": info["embodiment_tag"],
            "mix_ratio": 1.0,
            "dataset_type": "physical_embodiment",
        }
        dataset_entries.append(entry)

    data = {
        "modality_config_paths": modality_config_paths,
        "datasets": dataset_entries,
        "shuffle": True,
        "seed": 42,
        "subsample_ratio": 1.0,
        "allow_padding": True,
        "override_pretraining_statistics": True,
    }
    # Always enable relative action — the flag is a no-op when action_configs
    # already specify RELATIVE/ABSOLUTE per joint group, but ensures the
    # processor's relative-action stats path is active for all configs.
    data["use_relative_action"] = True

    # --- model section ---
    model = {
        "load_bf16": False,
        "reproject_vision": False,
        "eagle_collator": True,
        "model_name": "nvidia/Eagle-Block2A-2B-v2",
        "backbone_trainable_params_fp32": True,
        "tune_llm": False,
        "tune_visual": False,
        "tune_projector": True,
        "tune_diffusion_model": True,
        "state_dropout_prob": 0.4,
        "random_diffusion": not no_random_diffusion,
        "use_relative_action": True,
    }

    # --- training section ---
    training = {
        "start_from_checkpoint": "nvidia/GR00T-N1.6-3B",
        "optim": "adamw_torch",
        "global_batch_size": global_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "constant_with_warmup",
        "max_steps": max_steps,
        "warmup_ratio": 0.05,
        "weight_decay": 1.0e-5,
        "save_steps": 20000,
        "save_total_limit": 6,
        "dataloader_num_workers": dataloader_num_workers,
        "use_wandb": True,
        "wandb_project": "vitra-pretrain-gr00t-n1d6",
    }

    return {"data": data, "model": model, "training": training}


def main():
    parser = argparse.ArgumentParser(
        description="Generate pretrain YAML config",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--datasets",
        required=True,
        help="Comma-separated dataset sources: egodex_allex, egodex_gr1, vitra_allex, vitra_gr1",
    )
    parser.add_argument(
        "--modality",
        required=True,
        help="Comma-separated modality configs: human_allex, human_allex_relative, gr1",
    )
    parser.add_argument(
        "--relative-action",
        action="store_true",
        help="Add use_relative_action: true to data section",
    )
    parser.add_argument(
        "--no-random-diffusion",
        action="store_true",
        help="Set random_diffusion: false in model section",
    )
    parser.add_argument(
        "--inpainted",
        action="store_true",
        help="Use inpainted dataset variants (hand-inpainted images)",
    )
    parser.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=12,
        help="Number of dataloader workers (default: 12)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output file path (default: stdout)",
    )
    parser.add_argument(
        '-gbs', "--global-batch-size",
        type=int,
        default=4096,
        help="Global batch size (default: 4096)",
    )
    parser.add_argument(
        '-ga', "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default: 1)",
    )
    parser.add_argument(
        '-ms', "--max-steps",
        type=int,
        default=120000,
        help="Max steps (default: 120000)",
    )
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",")]
    modalities = [m.strip() for m in args.modality.split(",")]

    for ds in datasets:
        if ds not in DATASET_INFO:
            parser.error(f"Unknown dataset: {ds}. Choose from: {list(DATASET_INFO.keys())}")
        if args.inpainted and ds not in INPAINTED_BASE_PATHS:
            parser.error(f"No inpainted variant for dataset: {ds}. Available: {list(INPAINTED_BASE_PATHS.keys())}")
    for m in modalities:
        if m not in MODALITY_CONFIG_PATHS:
            parser.error(f"Unknown modality: {m}. Choose from: {list(MODALITY_CONFIG_PATHS.keys())}")

    # Validate that every dataset's embodiment_tag is covered by at least one modality config.
    # This catches mismatches like using --modality gr1 (registers "gr1_human") with datasets
    # that have embodiment_tag "gr1" (needs unified_gr1).
    all_registered_tags = set()
    for m in modalities:
        all_registered_tags.update(MODALITY_REGISTERED_TAGS[m])
    for ds in datasets:
        tag = DATASET_INFO[ds]["embodiment_tag"]
        if tag not in all_registered_tags:
            parser.error(
                f"Dataset '{ds}' has embodiment_tag='{tag}', but no modality config registers it.\n"
                f"  Selected modalities {modalities} register: {all_registered_tags}\n"
                f"  Hint: modalities that register '{tag}': "
                f"{[m for m, tags in MODALITY_REGISTERED_TAGS.items() if tag in tags]}"
            )

    config = build_config(
        datasets=datasets,
        modalities=modalities,
        relative_action=args.relative_action,
        no_random_diffusion=args.no_random_diffusion,
        dataloader_num_workers=args.dataloader_num_workers,
        global_batch_size=args.global_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        inpainted=args.inpainted,
    )

    yaml_str = yaml.dump(config, default_flow_style=False, sort_keys=False, width=200)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(yaml_str)
        print(f"Config written to {args.output}", file=sys.stderr)
    else:
        print(yaml_str)


if __name__ == "__main__":
    main()
