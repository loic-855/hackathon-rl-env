# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observations, rewards, terminations, and XY curriculum for ring-gear insertion."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .d6_mount import resolve_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# Actor Observations (Real-Robot Observables Only, 21 dims/step × 8 = 168)
# ---------------------------------------------------------------------------


def ring_pos_rel_est(env: ManagerBasedRLEnv, scale_m: float = 0.020) -> torch.Tensor:
    """Estimated ring bottom center relative to vision carrier seat estimate ``(N, 3)``."""
    s = env.ring_gear_state
    s.refresh(env)
    return ((s.ring_center_from_tcp_w - s.p_goal_est_w) / scale_m).clamp(-5.0, 5.0)


def ring_yaw_rel_sincos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Cumulative ring yaw from episode start as ``[sin(dyaw), cos(dyaw)]`` ``(N, 2)``."""
    s = env.ring_gear_state
    s.refresh(env)
    dyaw = s.wrist_yaw_now - s.ring_yaw_init
    return torch.stack((torch.sin(dyaw), torch.cos(dyaw)), dim=-1)


def ring_tcp_lin_vel(env: ManagerBasedRLEnv, scale_m_s: float = 0.05) -> torch.Tensor:
    """Scaled TCP linear velocity in world frame ``(N, 3)``."""
    s = env.ring_gear_state
    s.refresh(env)
    return (s.tcp_lin_vel_w / scale_m_s).clamp(-5.0, 5.0)


def ring_tcp_ang_vel(env: ManagerBasedRLEnv, scale_rad_s: float = 1.0) -> torch.Tensor:
    """Scaled TCP angular velocity in world frame ``(N, 3)``."""
    s = env.ring_gear_state
    s.refresh(env)
    return (s.tcp_ang_vel_w / scale_rad_s).clamp(-5.0, 5.0)


def ring_wrench_tared_ema(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalized tared, noisy, EMA-filtered 6D rim-pinch wrist wrench ``(N, 6)``."""
    s = env.ring_gear_state
    s.refresh(env)
    return (s.wrench_ema_w / s.wrench_norm_scales).clamp(-2.5, 2.5)


# ---------------------------------------------------------------------------
# Privileged Critic Observations (Simulation Only, 32 dims)
# ---------------------------------------------------------------------------


def ring_pos_rel_live_seat(env: ManagerBasedRLEnv, scale_m: float = 0.020) -> torch.Tensor:
    """True ring bottom center relative to live carrier plate seat ``(N, 3)``."""
    s = env.ring_gear_state
    s.refresh(env)
    seat = s.carrier_pos_w.clone()
    seat[:, 2] += s.plate_thickness
    return ((s.ring_pos_w - seat) / scale_m).clamp(-5.0, 5.0)


def ring_ori_rel_carrier(env: ManagerBasedRLEnv, tilt_gain: float = 10.0) -> torch.Tensor:
    """Privileged ring tilt ``(2)`` + relative yaw ``[sin, cos](yaw_ring - yaw_carrier)`` ``(N, 4)``."""
    s = env.ring_gear_state
    s.refresh(env)
    dyaw = s.ring_yaw_now - s.carrier_yaw_now
    tilt = (s.ring_tilt_xy * tilt_gain).clamp(-5.0, 5.0)
    return torch.cat((tilt, torch.sin(dyaw).unsqueeze(-1), torch.cos(dyaw).unsqueeze(-1)), dim=-1)


def ring_carrier_drift_state(env: ManagerBasedRLEnv, xy_scale_m: float = 0.010) -> torch.Tensor:
    """Loose-carrier displacement from start ``[dx, dy, dz, sin(dyaw_carrier)]`` ``(N, 4)``."""
    s = env.ring_gear_state
    s.refresh(env)
    dpos = ((s.carrier_pos_w - s.p_carrier_init_w) / xy_scale_m).clamp(-5.0, 5.0)
    return torch.cat((dpos, torch.sin(s.carrier_yaw_drift).unsqueeze(-1)), dim=-1)


def ring_velocity(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Scaled true ring linear and angular velocity ``(N, 6)``."""
    s = env.ring_gear_state
    s.refresh(env)
    return torch.cat(((s.ring_lin_vel_w / 0.05).clamp(-5.0, 5.0), s.ring_ang_vel_w.clamp(-5.0, 5.0)), dim=-1)


def ring_wrench_true_scaled(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalized noiseless analytical 6D D6 wrench ``(N, 6)``."""
    s = env.ring_gear_state
    s.refresh(env)
    return (s.wrench_true_w / s.wrench_norm_scales).clamp(-3.0, 3.0)


def ring_planet_tooth_phase_err(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalized signed ring yaw error in ``[-1, 1]`` to nearest meshing valley on each planet ``(N, 4)``."""
    s = env.ring_gear_state
    s.refresh(env)
    half_pitch = (0.5 * s.ring_tooth_pitch_rad).unsqueeze(-1)
    return (s.ring_planet_tooth_phase_errors_rad() / half_pitch).clamp(-1.0, 1.0)


def ring_finger_planet_clearance(env: ManagerBasedRLEnv, scale_m: float = 0.050) -> torch.Tensor:
    """Horizontal distance from inner pink fingertip to each of the 4 planets ``(N, 4)``."""
    s = env.ring_gear_state
    s.refresh(env)
    return (s.finger_planet_dist_m / scale_m).clamp(0.0, 3.0)


def ring_action_delay_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalized per-episode servo action delay ``(N, 1)``."""
    return env.ring_gear_state.action_delay_steps.float().unsqueeze(-1) / 2.0


# ---------------------------------------------------------------------------
# Rewards (Symmetry-Free, Tight Ring Clearance, +-10 deg Carrier Slip Allowed)
# ---------------------------------------------------------------------------


def ring_xy_align(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Multi-scale horizontal centering reward (live ring center vs live carrier center)."""
    s = env.ring_gear_state
    s.refresh(env)
    return 0.5 * torch.exp(-s.xy_err_m / 0.008) + 0.5 * torch.exp(-s.xy_err_m / 0.0010)


def ring_pre_mesh_hover(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Smooth descent reward down to 1 mm above planet tops; saturates at 1.0 once engaged."""
    s = env.ring_gear_state
    s.refresh(env)
    z_planet_top_w = s.carrier_pos_w[:, 2] + s.planet_top_z
    excess = (s.ring_pos_w[:, 2] - (z_planet_top_w + 0.001)).clamp(min=0.0)
    return torch.exp(-excess / 0.006)


def ring_axial_engagement(env: ManagerBasedRLEnv) -> torch.Tensor:
    """XY-gated nonlinear axial insertion depth reward across the 16 mm engagement stroke."""
    s = env.ring_gear_state
    s.refresh(env)
    xy_gate = torch.exp(-((s.xy_err_m / 0.0020) ** 2))
    return xy_gate * (0.35 * s.depth_frac + 0.65 * s.depth_frac.square())


def ring_seated_hold_bonus(env: ManagerBasedRLEnv, hold_steps: int = 5) -> torch.Tensor:
    """Dense seating reward while stably seated, plus completion bonus at ``hold_steps``."""
    s = env.ring_gear_state
    s.refresh(env)
    return (s.seated_hold_steps > 0).float() + 5.0 * (s.seated_hold_steps >= hold_steps).float()


def ring_carrier_slip_penalty(
    env: ManagerBasedRLEnv,
    slide_deadband_m: float = 0.003,
    yaw_deadband_deg: float = 10.0,
) -> torch.Tensor:
    """Allows up to +-10 deg carrier rotation and 3 mm self-centering slide; penalizes excess slip."""
    s = env.ring_gear_state
    s.refresh(env)
    slide_excess = (s.slide_m - slide_deadband_m).clamp(min=0.0)
    yaw_excess = (torch.abs(s.carrier_yaw_drift) - math.radians(yaw_deadband_deg)).clamp(min=0.0)
    return (slide_excess / 0.008).square() + (yaw_excess / math.radians(5.0)).square()


def ring_lateral_force_l2(env: ManagerBasedRLEnv, soft_limit_n: float = 2.0) -> torch.Tensor:
    """Positive cost penalizing substep peak lateral force above soft limit."""
    s = env.ring_gear_state
    s.refresh(env)
    return (s.peak_lat_force_n - soft_limit_n).clamp(min=0.0).square()


def ring_axial_force_l2(env: ManagerBasedRLEnv, soft_limit_n: float = 10.0) -> torch.Tensor:
    """Positive cost penalizing excessive axial slamming while allowing gentle carrier-pinning preload."""
    s = env.ring_gear_state
    s.refresh(env)
    return (s.peak_axial_force_n - soft_limit_n).clamp(min=0.0).square()


def ring_tilt_penalty(env: ManagerBasedRLEnv, tilt_deadband_deg: float = 1.5) -> torch.Tensor:
    """Positive cost penalizing cantilevered ring cocking (>1.5 deg)."""
    s = env.ring_gear_state
    s.refresh(env)
    sin_tilt = torch.linalg.norm(s.ring_tilt_xy, dim=-1)
    excess = (sin_tilt - math.sin(math.radians(tilt_deadband_deg))).clamp(min=0.0)
    return (excess * 10.0).square()


# ---------------------------------------------------------------------------
# Terminations & Adaptive XY Curriculum
# ---------------------------------------------------------------------------


def ring_seated_success(env: ManagerBasedRLEnv, hold_steps: int = 5) -> torch.Tensor:
    """Terminate with success once ring stays stably seated on carrier face for ``hold_steps``."""
    s = env.ring_gear_state
    s.refresh(env)
    return s.seated_hold_steps >= hold_steps


def ring_carrier_excess_slip(
    env: ManagerBasedRLEnv,
    max_yaw_deg: float = 12.0,
    max_slide_m: float = 0.018,
) -> torch.Tensor:
    """Terminate if the loose carrier slips past +-12 deg rotation or 18 mm horizontal slide."""
    s = env.ring_gear_state
    s.refresh(env)
    slipped = (torch.abs(s.carrier_yaw_drift) > math.radians(max_yaw_deg)) | (s.slide_m > max_slide_m)
    s.episode_carrier_slipped |= slipped
    return slipped


def ring_force_abort(env: ManagerBasedRLEnv, max_force_n: float = 35.0) -> torch.Tensor:
    """Terminate as safety abort if peak contact force exceeds ``max_force_n``."""
    s = env.ring_gear_state
    s.refresh(env)
    aborted = s.peak_force_n > max_force_n
    s.episode_force_aborted |= aborted
    return aborted


def ring_adaptive_xy_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    *,
    min_radius_m: float = 0.0015,
    max_radius_m: float = 0.0060,
    step_up_m: float = 0.0005,
    step_down_m: float = 0.0005,
    promote_threshold: float = 0.75,
    demote_threshold: float = 0.40,
    min_episodes_between_updates: int = 128,
) -> float:
    """Adjust ring ``curriculum_xy_radius_m`` (1.5 mm -> 6.0 mm) based on rolling success rate."""
    s = env.ring_gear_state
    s.harvest_completed_episodes(env, resolve_env_ids(env_ids, s.all_env_ids))

    if s.completed_episodes_count - s.last_curriculum_episode_count >= min_episodes_between_updates:
        r = s.curriculum_xy_radius_m
        if s.rolling_success_ema >= promote_threshold:
            r += step_up_m
        elif s.rolling_success_ema <= demote_threshold:
            r -= step_down_m
        s.curriculum_xy_radius_m = min(max_radius_m, max(min_radius_m, r))
        s.last_curriculum_episode_count = s.completed_episodes_count

    return s.curriculum_xy_radius_m * 1000.0
