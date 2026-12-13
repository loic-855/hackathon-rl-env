#!/usr/bin/env python3
"""Cycle through the 5 latest trained Ring-Gear RL variants (5 assemblies each) in one Isaac Lab session.

Usage (on cluster, e.g. on a free GPU with Viser):
    unset CUDA_VISIBLE_DEVICES
    uv run --extra isaacsim --extra viser python scripts/play_cycle_ring.py --device cuda:6 --vis viser --real-time

    # Filter to only v2 runs or loop continuously:
    uv run --extra isaacsim --extra viser python scripts/play_cycle_ring.py --device cuda:6 --vis viser --pattern v2 --loop
"""

from __future__ import annotations

import sys

from cycle_eval import run_cycle

if __name__ == "__main__":
    run_cycle(sys.argv[1:], default_task="Forgis-Balance-Ring-Gear", default_num_envs=1)
