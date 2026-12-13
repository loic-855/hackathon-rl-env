# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Symmetry-respecting and loose-carrier-safe reward terms for sun-gear insertion.

Key properties:
- **Zero artificial target yaw**: Because the sun gear has ``z_S in {19, 20, 22, 24}`` identical
  teeth, any meshing slot is valid — the policy is free to rotate left or right to the nearest slot.
- **Live carrier tracking + drift penalty**: Alignment and axial depth are measured against the
  live moving carrier ``p_carrier(t)``, while sliding or spinning the loose 165-290 g carrier is
  strongly penalized.
- **Asymmetric force shaping**: Lateral forces above 2 N (carrier breakaway risk) are penalized much
  more steeply than gentle 2-8 N axial preload (which pins the loose carrier against the table).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# Pure-NumPy scalar reference functions (offline unit-testable without Torch)
# ---------------------------------------------------------------------------


def compute_sun_gear_reward_components_np(
    *,
    xy_err_m: float,
    z_sun_bot_over_carrier_m: float,
    planet_top_z_m: float,
    gear_height_m: float,
    carrier_slide_m: float,
    carrier_yaw_drift_rad: float,
    lateral_force_n: float,
    axial_force_n: float,
    sun_tilt_rad: float,
    max_planet_lift_m: float,
    seated_hold_steps: int,
) -> dict[str, float]:
    """Reference scalar computation of all task reward components for unit testing & analysis."""
    xy_align = 0.5 * math.exp(-xy_err_m / 0.010) + 0.5 * math.exp(-xy_err_m / 0.0015)

    excess_above = max(0.0, z_sun_bot_over_carrier_m - (planet_top_z_m + 0.001))
    pre_hover = math.exp(-excess_above / 0.006)

    depth_frac = float(np.clip((planet_top_z_m - z_sun_bot_over_carrier_m) / max(gear_height_m, 1.0e-4), 0.0, 1.0))
    xy_gate = math.exp(-((xy_err_m / 0.0025) ** 2))
    axial_eng = xy_gate * (0.35 * depth_frac + 0.65 * (depth_frac**2))

    seated_bonus = (1.0 if seated_hold_steps > 0 else 0.0) + (5.0 if seated_hold_steps >= 5 else 0.0)

    slide_excess = max(0.0, carrier_slide_m - 0.0015)
    carrier_drift = (slide_excess / 0.005) ** 2 + 0.5 * (carrier_yaw_drift_rad**2)

    lat_f_pen = max(0.0, lateral_force_n - 2.0) ** 2
    ax_f_pen = max(0.0, axial_force_n - 10.0) ** 2

    tilt_excess = max(0.0, math.sin(abs(sun_tilt_rad)) - math.sin(math.radians(2.0)))
    lift_excess = max(0.0, max_planet_lift_m - 0.001)
    tilt_planet_pen = (tilt_excess * 10.0) ** 2 + (lift_excess / 0.003) ** 2

    return {
        "xy_pocket_align": xy_align,
        "pre_mesh_hover": pre_hover,
        "axial_engagement": axial_eng,
        "seated_hold_bonus": seated_bonus,
        "carrier_drift_penalty": carrier_drift,
        "lateral_force_l2": lat_f_pen,
        "axial_force_l2": ax_f_pen,
        "sun_tilt_and_planet_lift": tilt_planet_pen,
    }


# ---------------------------------------------------------------------------
# Isaac Lab 3.0 Batched GPU Reward Terms
# ---------------------------------------------------------------------------


def xy_pocket_align(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Multi-scale horizontal centering reward relative to the LIVE carrier center."""
    import torch

    from .d6_mount import get_sun_gear_state

    state = get_sun_gear_state(env)
    state.refresh(env)
    xy_err = state.sun_xy_error_m()
    return 0.5 * torch.exp(-xy_err / 0.010) + 0.5 * torch.exp(-xy_err / 0.0015)


def pre_mesh_hover(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Smooth descent reward down to 1 mm above planet tops; saturates at 1.0 once engaged (no tug-of-war)."""
    import torch

    from .d6_mount import get_sun_gear_state

    state = get_sun_gear_state(env)
    state.refresh(env)
    z_planet_top_w = state.carrier_pos_w[:, 2] + state.planet_top_z
    excess_above = (state.sun_pos_w[:, 2] - (z_planet_top_w + 0.001)).clamp(min=0.0)
    return torch.exp(-excess_above / 0.006)


def axial_engagement(env: ManagerBasedRLEnv) -> torch.Tensor:
    """XY-gated nonlinear axial insertion depth reward from planet top face (0) down to carrier plate (1)."""
    import torch

    from .d6_mount import get_sun_gear_state

    state = get_sun_gear_state(env)
    state.refresh(env)
    xy_err = state.sun_xy_error_m()
    depth = state.axial_depth_frac()
    xy_gate = torch.exp(-((xy_err / 0.0025) ** 2))
    return xy_gate * (0.35 * depth + 0.65 * depth.square())


def seated_hold_bonus(env: ManagerBasedRLEnv, hold_steps: int = 5) -> torch.Tensor:
    """Dense seating reward while stably seated on the carrier face, plus completion bonus at ``hold_steps``."""
    from .d6_mount import get_sun_gear_state

    state = get_sun_gear_state(env)
    state.refresh(env)
    in_seat = (state.seated_hold_steps > 0).float()
    completed = (state.seated_hold_steps >= int(hold_steps)).float()
    return in_seat + 5.0 * completed


def carrier_drift_penalty(env: ManagerBasedRLEnv, deadband_m: float = 0.0015) -> torch.Tensor:
    """Positive cost term (use negative weight) penalizing sliding or spinning the loose carrier."""
    from .d6_mount import get_sun_gear_state

    state = get_sun_gear_state(env)
    state.refresh(env)
    slide_excess = (state.carrier_slide_m() - float(deadband_m)).clamp(min=0.0)
    yaw_drift = state.carrier_yaw_drift_rad()
    return (slide_excess / 0.005).square() + 0.5 * yaw_drift.square()


def lateral_force_l2(env: ManagerBasedRLEnv, soft_limit_n: float = 2.0) -> torch.Tensor:
    """Positive cost term (use negative weight) penalizing substep peak lateral force above carrier slide risk."""
    import torch

    from .d6_mount import get_sun_gear_state

    state = get_sun_gear_state(env)
    state.refresh(env)
    f_lat = torch.maximum(torch.linalg.norm(state.wrench_true_w[:, :2], dim=-1), state.substep_peak_lat_force_n)
    return (f_lat - float(soft_limit_n)).clamp(min=0.0).square()


def axial_force_l2(env: ManagerBasedRLEnv, soft_limit_n: float = 10.0) -> torch.Tensor:
    """Positive cost term (use negative weight) penalizing excessive axial slamming while allowing 2-8 N preload."""
    import torch

    from .d6_mount import get_sun_gear_state

    state = get_sun_gear_state(env)
    state.refresh(env)
    f_ax = torch.maximum(torch.abs(state.wrench_true_w[:, 2]), state.substep_peak_axial_force_n)
    return (f_ax - float(soft_limit_n)).clamp(min=0.0).square()


def sun_tilt_and_planet_lift_penalty(
    env: ManagerBasedRLEnv,
    tilt_deadband_deg: float = 2.0,
    lift_deadband_m: float = 0.001,
) -> torch.Tensor:
    """Positive cost term (use negative weight) penalizing sun cocking (>2 deg) or lifting planets off pegs."""
    import torch

    from .d6_mount import get_sun_gear_state

    state = get_sun_gear_state(env)
    state.refresh(env)
    sin_tilt = torch.sqrt(state.sun_tilt_sin_sq() + 1.0e-12)
    tilt_excess = (sin_tilt - math.sin(math.radians(tilt_deadband_deg))).clamp(min=0.0)

    lift_m, _ = state.planet_peg_errors()
    lift_excess = (lift_m - float(lift_deadband_m)).clamp(min=0.0)
    return (tilt_excess * 10.0).square() + (lift_excess / 0.003).square().sum(dim=-1)


# Backward-compatible alias
reward = axial_engagement
