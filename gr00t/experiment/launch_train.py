import importlib
import logging
import os
import sys
from pathlib import Path

import tyro

from gr00t.configs.base_config import Config, get_default_config
from gr00t.experiment.experiment import run


def load_modality_configs(config_paths: list[str]) -> None:
    """Load external modality config Python files.
    
    Each Python file should call register_modality_config() to register
    its modality configuration for a specific embodiment tag.
    """
    for config_path in config_paths:
        path = Path(config_path)
        if path.exists() and path.suffix == ".py":
            # Add parent directory to path so imports work
            sys.path.insert(0, str(path.parent))
            importlib.import_module(path.stem)
            logging.info(f"Loaded modality config: {path}")
        else:
            raise FileNotFoundError(f"Modality config not found: {config_path}")


if __name__ == "__main__":
    # Set LOGURU_LEVEL environment variable if not already set (default: INFO)
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"
    # Use tyro for clean CLI
    config = tyro.cli(Config, default=get_default_config(), description=__doc__)
    # Load config from path if provided
    if config.load_config_path:
        assert Path(config.load_config_path).exists(), (
            f"Config path does not exist: {config.load_config_path}"
        )
        config = config.load(Path(config.load_config_path))  # inplace loading
        config.load_config_path = None
        logging.info(f"Loaded config from {config.load_config_path}")

        # Override with command-line.
        config = tyro.cli(Config, default=config, description=__doc__)

    # Load external modality configs specified in YAML
    if config.data.modality_config_paths:
        load_modality_configs(config.data.modality_config_paths)
        # Update config.data.modality_configs with newly registered entries
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
        config.data.modality_configs = MODALITY_CONFIGS

    run(config)
