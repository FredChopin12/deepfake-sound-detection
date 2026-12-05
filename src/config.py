"""Read configs/config.yaml and turn the relative paths into absolute ones."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Paths are stored relative to the project root so the folder can be moved.
    cfg["paths"] = {name: PROJECT_ROOT / p for name, p in cfg["paths"].items()}
    for name, p in cfg["paths"].items():
        if name != "raw_dir":  # output folders are created on demand
            p.mkdir(parents=True, exist_ok=True)
    return cfg
