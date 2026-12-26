#!/usr/bin/env python
"""Write the software and hardware used for a run to ROOT/environment.json.

If the file exists and the setup differs, stop: conditions that are compared with
each other must come from the same setup.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

PACKAGES = ["lerobot", "torch", "transformers", "mujoco", "robosuite", "numpy"]


def current() -> dict:
    import torch

    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in PACKAGES},
        "render": {k: os.environ.get(k) for k in ("MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID", "GALLIUM_DRIVER")},
        "extra_args": os.environ.get("EXTRA_ARGS", ""),
    }


def check(path: Path, now: dict) -> None:
    if path.exists():
        before = json.loads(path.read_text())
        changed = [k for k in now if before.get(k) != now[k]]
        if changed:
            raise SystemExit(f"{path}: setup changed in {changed}: {before} -> {now}")
    else:
        path.write_text(json.dumps(now, indent=2) + "\n")


if __name__ == "__main__":
    check(Path(sys.argv[1]) / "environment.json", current())
