# Pretrain Runner

Generate and launch pretraining configs from a small set of flags instead of maintaining many near-identical YAML files.

## Quick start

```bash
# 1. Generate a config
python runner/pretrain/make_config.py \
  --datasets egodex_allex,vitra_allex \
  --modality human_allex \
  -o runner/pretrain/configs/egodex_and_vitra.yaml

# 2. Launch training
sbatch runner/pretrain/pretrain.sh runner/pretrain/configs/egodex_and_vitra.yaml
```

## make_config.py

Generates a complete YAML training config to stdout (or a file with `-o`).

### Arguments

| Flag | Required | Description |
|---|---|---|
| `--datasets` | Yes | Comma-separated dataset sources (see below) |
| `--modality` | Yes | Comma-separated modality configs (see below) |
| `--relative-action` | No | Add `use_relative_action: true` to the data section |
| `--no-random-diffusion` | No | Set `random_diffusion: false` in model section |
| `--dataloader-num-workers` | No | Number of workers (default: 12, use 4 for VITRA-only) |
| `-o` / `--output` | No | Output file path (default: print to stdout) |

### Dataset sources

| Name | Description | Paths |
|---|---|---|
| `egodex_allex` | EgoDex ALLEX tasks | 113 tasks from `egodex_tasks.txt` |
| `egodex_gr1` | EgoDex GR1 tasks | 113 tasks (same names, GR1 embodiment) |
| `vitra_allex` | VITRA ALLEX resolutions | 4 resolution variants |
| `vitra_gr1` | VITRA GR1 resolutions | 4 resolution variants |

### Modality configs

| Name | Config file |
|---|---|
| `human_allex` | `configs/human_allex.py` |
| `human_allex_relative` | `configs/human_allex_relative_config.py` |
| `gr1` | `configs/gr1_config.py` |

### Examples reproducing the old configs

```bash
# egodex_dataset.yaml
python runner/pretrain/make_config.py --datasets egodex_allex --modality human_allex -o runner/pretrain/configs/egodex_allex.yaml

# egodex_relative_dataset.yaml
python runner/pretrain/make_config.py --datasets egodex_allex --modality human_allex_relative --relative-action -o runner/pretrain/configs/egodex_allex_relative.yaml

# egodex_gr1_dataset.yaml
python runner/pretrain/make_config.py --datasets egodex_gr1 --modality gr1 -o runner/pretrain/configs/egodex_gr1.yaml

# egodex_allex_and_gr1_dataset.yaml
python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1 --modality human_allex_relative,gr1 -o runner/pretrain/configs/egodex_allex_and_gr1.yaml

# egodex_allex_and_gr1_continual_dataset.yaml
python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1 --modality human_allex_relative,gr1 --no-random-diffusion -o runner/pretrain/configs/egodex_allex_and_gr1_continual.yaml

# vitra_dataset.yaml
python runner/pretrain/make_config.py --datasets vitra_allex --modality human_allex --dataloader-num-workers 4 -o runner/pretrain/configs/vitra_allex.yaml

# vitra_relative_dataset.yaml
python runner/pretrain/make_config.py --datasets vitra_allex --modality human_allex_relative --dataloader-num-workers 4 -o runner/pretrain/configs/vitra_allex_relative.yaml

# vitra_gr1_dataset.yaml
python runner/pretrain/make_config.py --datasets vitra_gr1 --modality gr1 --dataloader-num-workers 4 -o runner/pretrain/configs/vitra_gr1.yaml

# egodex_and_vitra_dataset.yaml
python runner/pretrain/make_config.py --datasets egodex_allex,vitra_allex --modality human_allex -o runner/pretrain/configs/egodex_and_vitra_allex.yaml

# egodex_and_vitra_relative_dataset.yaml
python runner/pretrain/make_config.py --datasets egodex_allex,vitra_allex --modality human_allex_relative -o runner/pretrain/configs/egodex_and_vitra_allex_relative.yaml

# egodex_and_vitra_allex_and_gr1.yaml
python runner/pretrain/make_config.py --datasets egodex_allex,egodex_gr1,vitra_allex,vitra_gr1 --modality human_allex_relative,gr1 -o runner/pretrain/configs/egodex_and_vitra_allex_and_gr1.yaml
```

## pretrain.sh

Single parameterized SLURM script. Pass the config as the first argument:

```bash
sbatch runner/pretrain/pretrain.sh <config.yaml>
```

Experiment names are auto-generated from the YAML by `utils/make_experiment_name.py`.

## resume_pretrain.sh

Resume from a checkpoint. Requires both the checkpoint directory and the config path:

```bash
sbatch runner/pretrain/resume_pretrain.sh <checkpoint_dir> <config.yaml>
```

## File structure

```
runner/pretrain/
├── README.md
├── make_config.py          # Config generator
├── pretrain.sh             # SLURM launch script
├── resume_pretrain.sh      # SLURM resume script
├── datasets/
│   ├── egodex_tasks.txt            # 113 task names
│   ├── vitra_allex_resolutions.txt # 4 resolution dirs
│   └── vitra_gr1_resolutions.txt   # 4 resolution dirs
├── configs/                # Generated configs go here (gitignored)
└── utils/
    ├── make_experiment_name.py
    ├── generate_stats.py
    ├── generate_stats.sh
    └── slurm_gen_stats.sh
```