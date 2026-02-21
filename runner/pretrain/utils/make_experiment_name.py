#!/usr/bin/env python3
"""Generate experiment name from a training YAML config.

Usage:
    python runner/pretrain/utils/make_experiment_name.py <config.yaml> [--base-model MODEL]

Reads training hyperparameters from the YAML and produces a deterministic
experiment name like:
    GR00T-N1.6-3B_BS1024_LR1e-4_MAX120000_RDtrue_TVfalse_DATAegodex_allex_and_gr1_dataset.yaml
"""

import argparse
import re
from pathlib import Path

import yaml


def make_experiment_name(config_path: str, base_model: str | None = None) -> str:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    training = cfg.get("training", {})
    model = cfg.get("model", {})

    global_batch_size = training.get("global_batch_size", 256)
    learning_rate = training.get("learning_rate", 1e-4)
    max_steps = training.get("max_steps", 100000)
    random_diffusion = str(model.get("random_diffusion", False)).lower()
    tune_visual = str(model.get("tune_visual", False)).lower()

    # Format LR: 1e-4 style (strip leading zeros from exponent)
    lr_str = f"{learning_rate:.0e}" if learning_rate < 1 else str(learning_rate)
    lr_str = re.sub(r"e-0*(\d+)", r"e-\1", lr_str)  # 1e-04 -> 1e-4

    base_model_name = base_model.split("/")[-1] if base_model else "unknown"
    dataset_name = Path(config_path).name

    return (
        f"{base_model_name}"
        f"_BS{global_batch_size}"
        f"_LR{lr_str}"
        f"_MAX{max_steps}"
        f"_RD{random_diffusion}"
        f"_TV{tune_visual}"
        f"_DATA{dataset_name}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Path to YAML config file")
    parser.add_argument("--base-model", default=None, help="Base model path (e.g. nvidia/GR00T-N1.6-3B)")
    args = parser.parse_args()

    print(make_experiment_name(args.config, args.base_model))
