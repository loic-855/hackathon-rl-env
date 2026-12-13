# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination conditions for loose-carrier sun-gear insertion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .d6_mount import get_sun_gear_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def seated_success(env: ManagerBasedRLEnv, hold_steps: int = 5) -> torch.Tensor:
    """Terminate with success once the sun gear stays stably seated on the carrier face for ``hold_steps``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    return state.seated_hold_steps >= int(hold_steps)


def carrier_pushed_away(env: ManagerBasedRLEnv, max_slide_m: float = 0.012) -> torch.Tensor:
    """Terminate as failure if the loose carrier slides farther than ``max_slide_m`` from its start pose."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    pushed = state.carrier_slide_m() > float(max_slide_m)
    state.episode_carrier_pushed |= pushed
    return pushed


def planet_dislodged(
    env: ManagerBasedRLEnv,
    max_lift_m: float = 0.004,
    max_radial_m: float = 0.003,
) -> torch.Tensor:
    """Terminate as failure if any of the 4 planets is lifted or knocked off its carrier peg."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    lift_m, radial_m = state.planet_peg_errors()
    bad = (lift_m > float(max_lift_m)).any(dim=-1) | (radial_m > float(max_radial_m)).any(dim=-1)
    state.episode_planet_dislodged |= bad
    return bad


def force_abort(env: ManagerBasedRLEnv, max_force_n: float = 35.0) -> torch.Tensor:
    """Terminate as safety abort if peak wrist contact force exceeds ``max_force_n`` (below UR12e protective stop)."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    f_peak = torch.maximum(torch.linalg.norm(state.wrench_true_w[:, :3], dim=-1), state.substep_peak_force_n)
    aborted = f_peak > float(max_force_n)
    state.episode_force_aborted |= aborted
    return aborted


# Backward-compatible alias
termination = seated_success
