# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Symmetry-respecting, loose-carrier-safe reward terms for sun-gear insertion."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def xy_pocket_align(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Multi-scale horizontal centering reward relative to the live carrier center."""
    s = env.sun_gear_state
    s.refresh(env)
    return 0.5 * torch.exp(-s.xy_err_m / 0.010) + 0.5 * torch.exp(-s.xy_err_m / 0.0015)


def pre_mesh_hover(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Smooth descent reward down to 1 mm above planet tops; saturates at 1.0 once engaged."""
    s = env.sun_gear_state
    s.refresh(env)
    z_planet_top_w = s.carrier_pos_w[:, 2] + s.planet_top_z
    excess = (s.sun_pos_w[:, 2] - (z_planet_top_w + 0.001)).clamp(min=0.0)
    return torch.exp(-excess / 0.006)


def axial_engagement(env: ManagerBasedRLEnv) -> torch.Tensor:
    """XY-gated nonlinear axial insertion depth reward from planet tops (0) to carrier plate (1)."""
    s = env.sun_gear_state
    s.refresh(env)
    xy_gate = torch.exp(-((s.xy_err_m / 0.0025) ** 2))
    return xy_gate * (0.35 * s.depth_frac + 0.65 * s.depth_frac.square())


def seated_hold_bonus(env: ManagerBasedRLEnv, hold_steps: int = 5) -> torch.Tensor:
    """Dense seating reward while stably seated, plus completion bonus at ``hold_steps``."""
    s = env.sun_gear_state
    s.refresh(env)
    return (s.seated_hold_steps > 0).float() + 5.0 * (s.seated_hold_steps >= hold_steps).float()


def carrier_drift_penalty(env: ManagerBasedRLEnv, deadband_m: float = 0.0015) -> torch.Tensor:
    """Positive cost penalizing sliding or spinning the loose carrier."""
    s = env.sun_gear_state
    s.refresh(env)
    slide_excess = (s.slide_m - deadband_m).clamp(min=0.0)
    return (slide_excess / 0.005).square() + 0.5 * s.carrier_yaw_drift.square()


def lateral_force_l2(env: ManagerBasedRLEnv, soft_limit_n: float = 2.0) -> torch.Tensor:
    """Positive cost penalizing substep peak lateral force above carrier breakaway risk."""
    s = env.sun_gear_state
    s.refresh(env)
    return (s.peak_lat_force_n - soft_limit_n).clamp(min=0.0).square()


def axial_force_l2(env: ManagerBasedRLEnv, soft_limit_n: float = 10.0) -> torch.Tensor:
    """Positive cost penalizing excessive axial slamming while allowing 2-8 N preload."""
    s = env.sun_gear_state
    s.refresh(env)
    return (s.peak_axial_force_n - soft_limit_n).clamp(min=0.0).square()


def sun_tilt_and_planet_lift_penalty(
    env: ManagerBasedRLEnv,
    tilt_deadband_deg: float = 2.0,
    lift_deadband_m: float = 0.001,
) -> torch.Tensor:
    """Positive cost penalizing sun cocking (>2 deg) or lifting planets off pegs."""
    s = env.sun_gear_state
    s.refresh(env)
    sin_tilt = torch.linalg.norm(s.sun_tilt_xy, dim=-1)
    tilt_excess = (sin_tilt - math.sin(math.radians(tilt_deadband_deg))).clamp(min=0.0)
    lift_excess = (s.planet_lift_m - lift_deadband_m).clamp(min=0.0)
    return (tilt_excess * 10.0).square() + (lift_excess / 0.003).square().sum(dim=-1)


def time_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Constant per-step term (use negative weight to penalize hovering and reward fast seating)."""
    return torch.ones(env.num_envs, device=env.device)
