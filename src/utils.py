"""Small helpers shared by all scripts: seeding, JSON saving, timing."""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    """Fix every random number generator so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_builtin(obj):
    # json cannot write numpy numbers or Path objects directly.
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Cannot serialise {type(obj)}")


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_to_builtin)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Timer:
    """Usage: `with Timer() as t: ...` then read t.seconds."""

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start


def rel(path, root):
    """Path relative to the project root, for readable printing."""
    return Path(path).relative_to(root).as_posix()
