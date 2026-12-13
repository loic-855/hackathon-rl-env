# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination conditions for loose-carrier sun-gear insertion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def seated_success(env: ManagerBasedRLEnv, hold_steps: int = 5) -> torch.Tensor:
    """Terminate with success once sun stays stably seated on carrier face for ``hold_steps``."""
    s = env.sun_gear_state
    s.refresh(env)
    return s.seated_hold_steps >= hold_steps


def carrier_pushed_away(env: ManagerBasedRLEnv, max_slide_m: float = 0.012) -> torch.Tensor:
    """Terminate if the loose carrier slides farther than ``max_slide_m`` from start."""
    s = env.sun_gear_state
    s.refresh(env)
    pushed = s.slide_m > max_slide_m
    s.episode_carrier_pushed |= pushed
    return pushed


def planet_dislodged(
    env: ManagerBasedRLEnv,
    max_lift_m: float = 0.004,
    max_radial_m: float = 0.003,
) -> torch.Tensor:
    """Terminate if any planet lifts or knocks off its carrier peg."""
    s = env.sun_gear_state
    s.refresh(env)
    bad = (s.planet_lift_m > max_lift_m).any(dim=-1) | (s.planet_radial_m > max_radial_m).any(dim=-1)
    s.episode_planet_dislodged |= bad
    return bad


def force_abort(env: ManagerBasedRLEnv, max_force_n: float = 35.0) -> torch.Tensor:
    """Terminate as safety abort if peak contact force exceeds ``max_force_n``."""
    s = env.sun_gear_state
    s.refresh(env)
    aborted = s.peak_force_n > max_force_n
    s.episode_force_aborted |= aborted
    return aborted
