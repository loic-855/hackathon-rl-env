# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained RSL-RL checkpoint for ``Forgis-Balance-Sun-Gear`` on 5 parallel environments.

Usage:
    # Browser visualizer (best on remote Brev GPU — forward port 8080):
    uv run --extra isaacsim --extra viser python scripts/play.py --viz viser

    # Rerun visualizer:
    uv run --extra isaacsim --extra rerun python scripts/play.py --viz rerun

    # Specific checkpoint or custom env count:
    uv run --extra isaacsim --extra viser python scripts/play.py --viz viser --checkpoint logs/rsl_rl/forgis_sun_gear_ppo/.../model_500.pt
"""

from __future__ import annotations

import sys


def _has_flag(argv: list[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in argv)


def build_play_argv(user_argv: list[str]) -> list[str]:
    """Inject default sun-gear play arguments (5 envs, latest checkpoint) without overriding user flags."""
    defaults: list[tuple[str, str]] = [
        ("--rl_library", "rsl_rl"),
        ("--task", "Forgis-Balance-Sun-Gear"),
        ("--num_envs", "5"),
        ("--checkpoint", "latest"),
    ]
    args = list(user_argv)
    prefix: list[str] = []
    for flag, value in defaults:
        if not _has_flag(args, flag):
            prefix.extend([flag, value])
    return ["isaaclab", "play", *prefix, *args]


def main() -> None:
    from isaaclab.cli import cli

    sys.argv = build_play_argv(sys.argv[1:])
    cli()


if __name__ == "__main__":
    main()
