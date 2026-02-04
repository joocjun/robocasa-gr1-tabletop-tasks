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


def _prescan_config_path() -> Path | None:
    """Pre-scan sys.argv for --load-config-path before tyro parses.

    This lets us load the YAML *first* and feed it as the default to a
    single tyro.cli() call, so CLI args cleanly override YAML values
    without a second tyro pass that could reset fields to class defaults.
    """
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--load-config-path" and i + 1 < len(args):
            return Path(args[i + 1])
        if arg.startswith("--load-config-path="):
            return Path(arg.split("=", 1)[1])
    return None


if __name__ == "__main__":
    # Set LOGURU_LEVEL environment variable if not already set (default: INFO)
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"

    # If a YAML config path is provided, load it first so that its values
    # become the defaults for the single tyro.cli() call below.  This avoids
    # the previous double-parse issue where a second tyro.cli() could silently
    # overwrite YAML-provided values (e.g. random_diffusion) with class defaults.
    default_config = get_default_config()
    config_path = _prescan_config_path()
    if config_path is not None:
        assert config_path.exists(), f"Config path does not exist: {config_path}"
        default_config = default_config.load(config_path)
        logging.info(f"Loaded default config from {config_path}")

    # Single tyro.cli() call – CLI args override the (possibly YAML-loaded) defaults.
    config = tyro.cli(Config, default=default_config, description=__doc__)

    # Load external modality configs specified in YAML
    if config.data.modality_config_paths:
        load_modality_configs(config.data.modality_config_paths)
        # Update config.data.modality_configs with newly registered entries
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
        config.data.modality_configs = MODALITY_CONFIGS

    run(config)
