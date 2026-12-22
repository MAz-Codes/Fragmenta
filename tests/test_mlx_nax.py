"""On an M5 with macOS 26.0 or 26.1, MLX must be told to skip its M5 kernels (issue 24).

Runs anywhere: the Mac is faked. Run:
    venv/bin/python tests/test_mlx_nax.py
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.generation import mlx_engine as M  # noqa: E402

CASES = [
    ("26.1", "Apple M5", "applegpu_g16g"),
    ("26.0.1", "Apple M5 Pro", "applegpu_g16g"),
    ("26.1", "Apple M5 Max", "applegpu_g16s"),
    ("26.1", "Apple M6 Ultra", "applegpu_g16d"),
    ("26.2", "Apple M5", None),
    ("26.10", "Apple M5", None),
    ("27.0", "Apple M5", None),
    ("15.6", "Apple M4", None),
    ("26.1", "Apple M1 Max", None),
    ("26.1", "Intel(R) Core(TM) i7", None),
]


def run(stdout, preset=None, platform="darwin"):
    env = {"MLX_METAL_GPU_ARCH": preset} if preset else {}
    with mock.patch.dict(os.environ, env), mock.patch.object(M.sys, "platform", platform), \
            mock.patch.object(M.subprocess, "run", return_value=SimpleNamespace(stdout=stdout)):
        if not preset:
            os.environ.pop("MLX_METAL_GPU_ARCH", None)
        M._avoid_missing_nax_kernels()
        return os.environ.get("MLX_METAL_GPU_ARCH")


if __name__ == "__main__":
    for macos, chip, want in CASES:
        assert M._nax_override(macos, chip) == want, (macos, chip)
        assert run(f"{macos}\n{chip}\n") == want, (macos, chip)
    assert run("26.1\nApple M5\n", preset="mine") == "mine", "a value the user set wins"
    assert run("26.1\nApple M5\n", platform="linux") is None
    assert run("") is None, "an unreadable answer changes nothing"
    print("all passed")
