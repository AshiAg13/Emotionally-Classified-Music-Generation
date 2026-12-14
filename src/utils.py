"""Shared configuration and reproducibility helpers."""

from pathlib import Path
import random
import numpy as np
import yaml


def load_config(config_path: str | Path = "configs/default.yaml") -> dict:
    """Load YAML project configuration into a dictionary."""
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch (when installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
