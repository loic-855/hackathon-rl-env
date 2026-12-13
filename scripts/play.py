# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play the newest RSL-RL checkpoint for ``Forgis-Balance-Sun-Gear`` on 5 envs (safe to run while training).

Usage:
    # Browser 3D viewer over SSH (forward port 8080):
    uv run --extra isaacsim --extra viser python scripts/play.py --viz viser

    # Rerun viewer:
    uv run --extra isaacsim --extra rerun python scripts/play.py --viz rerun

    # Headless or explicit checkpoint / env count:
    uv run --extra isaacsim python scripts/play.py --num_envs 8 --checkpoint logs/rsl_rl/forgis_sun_gear_ppo/.../model_200.pt
"""

from __future__ import annotations

import pathlib
import sys


def _has_flag(argv: list[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in argv)


def find_latest_checkpoint(log_root: pathlib.Path | None = None) -> str:
    """Return the most recently saved ``model_*.pt`` under ``logs/rsl_rl/forgis_sun_gear_ppo`` (or ``'latest'``)."""
    root = log_root or (pathlib.Path(__file__).resolve().parents[1] / "logs" / "rsl_rl" / "forgis_sun_gear_ppo")
    if not root.is_dir():
        return "latest"
    ckpts = [p for p in root.rglob("model_*.pt") if p.is_file()]
    if not ckpts:
        return "latest"
    newest = max(ckpts, key=lambda p: p.stat().st_mtime)
    return str(newest)


def build_play_argv(user_argv: list[str], log_root: pathlib.Path | None = None) -> list[str]:
    """Inject default sun-gear play flags (5 envs, newest checkpoint) without overriding user flags."""
    args = list(user_argv)
    prefix: list[str] = []

    if not _has_flag(args, "--rl_library"):
        prefix.extend(["--rl_library", "rsl_rl"])
    if not _has_flag(args, "--task"):
        prefix.extend(["--task", "Forgis-Balance-Sun-Gear"])
    if not _has_flag(args, "--num_envs"):
        prefix.extend(["--num_envs", "5"])
    if not _has_flag(args, "--checkpoint"):
        ckpt = find_latest_checkpoint(log_root)
        print(f"[play.py] Loading checkpoint: {ckpt}")
        prefix.extend(["--checkpoint", ckpt])

    return ["isaaclab", "play", *prefix, *args]


def main() -> None:
    from isaaclab.cli import cli

    sys.argv = build_play_argv(sys.argv[1:])
    cli()


if __name__ == "__main__":
    main()
