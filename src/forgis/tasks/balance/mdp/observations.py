# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Asymmetric Actor-Critic observation terms (21-dim size-blind actor + 34-dim privileged critic)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# Size-Blind Actor Observations (Real-Robot cell.state() Observables Only)
# ---------------------------------------------------------------------------


def tcp_pos_rel_est(env: ManagerBasedRLEnv, scale_m: float = 0.020) -> torch.Tensor:
    """TCP offset relative to fixed pre-contact goal estimate ``(N, 3)``."""
    s = env.sun_gear_state
    s.refresh(env)
    return ((s.tcp_pos_w - s.p_goal_est_w) / scale_m).clamp(-5.0, 5.0)


def wrist_yaw_rel_sincos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Cumulative wrist yaw from episode start as ``[sin(dyaw), cos(dyaw)]`` ``(N, 2)``."""
    s = env.sun_gear_state
    s.refresh(env)
    dyaw = s.wrist_yaw_now - s.wrist_yaw_init
    return torch.stack((torch.sin(dyaw), torch.cos(dyaw)), dim=-1)


def tcp_lin_vel(env: ManagerBasedRLEnv, scale_m_s: float = 0.05) -> torch.Tensor:
    """Scaled TCP linear velocity in world frame ``(N, 3)``."""
    s = env.sun_gear_state
    s.refresh(env)
    return (s.tcp_lin_vel_w / scale_m_s).clamp(-5.0, 5.0)


def tcp_ang_vel(env: ManagerBasedRLEnv, scale_rad_s: float = 1.0) -> torch.Tensor:
    """Scaled TCP angular velocity in world frame ``(N, 3)``."""
    s = env.sun_gear_state
    s.refresh(env)
    return (s.tcp_ang_vel_w / scale_rad_s).clamp(-5.0, 5.0)


def wrench_tared_ema(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalized tared, noisy, EMA-filtered 6D wrist wrench ``(N, 6)``."""
    s = env.sun_gear_state
    s.refresh(env)
    return (s.wrench_ema_w / s.wrench_norm_scales).clamp(-2.5, 2.5)


def last_servo_action(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Previous 4-DoF policy action ``(N, 4)``."""
    return env.action_manager.action


# ---------------------------------------------------------------------------
# Privileged Critic Observations (Simulation Only)
# ---------------------------------------------------------------------------


def sun_pos_rel_live_seat(env: ManagerBasedRLEnv, scale_m: float = 0.020) -> torch.Tensor:
    """True sun bottom offset relative to the live carrier plate seat ``(N, 3)``."""
    s = env.sun_gear_state
    s.refresh(env)
    seat = s.carrier_pos_w.clone()
    seat[:, 2] += s.plate_thickness
    return ((s.sun_pos_w - seat) / scale_m).clamp(-5.0, 5.0)


def carrier_drift_state(env: ManagerBasedRLEnv, xy_scale_m: float = 0.010) -> torch.Tensor:
    """Loose-carrier displacement from start ``[dx, dy, dz, sin(dyaw)]`` ``(N, 4)``."""
    s = env.sun_gear_state
    s.refresh(env)
    dpos = ((s.carrier_pos_w - s.p_carrier_init_w) / xy_scale_m).clamp(-5.0, 5.0)
    return torch.cat((dpos, torch.sin(s.carrier_yaw_drift).unsqueeze(-1)), dim=-1)


def sun_tilt_vector(env: ManagerBasedRLEnv, gain: float = 10.0) -> torch.Tensor:
    """Scaled horizontal projection ``(z_x, z_y)`` of sun local +Z axis ``(N, 2)``."""
    s = env.sun_gear_state
    s.refresh(env)
    return (s.sun_tilt_xy * gain).clamp(-5.0, 5.0)


def sun_velocity(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Scaled true sun linear and angular velocity ``(N, 6)``."""
    s = env.sun_gear_state
    s.refresh(env)
    return torch.cat(((s.sun_lin_vel_w / 0.05).clamp(-5.0, 5.0), s.sun_ang_vel_w.clamp(-5.0, 5.0)), dim=-1)


def wrench_true_scaled(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalized noiseless analytical 6D D6 wrench ``(N, 6)``."""
    s = env.sun_gear_state
    s.refresh(env)
    return (s.wrench_true_w / s.wrench_norm_scales).clamp(-3.0, 3.0)


def planet_tooth_phase_err(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalized signed angular error in ``[-1, 1]`` to nearest meshing valley on each planet ``(N, 4)``."""
    s = env.sun_gear_state
    s.refresh(env)
    half_pitch = (0.5 * s.tooth_pitch_rad).unsqueeze(-1)
    return (s.planet_tooth_phase_errors_rad() / half_pitch).clamp(-1.0, 1.0)


def planet_peg_disturbance(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vertical lift (/5 mm) and radial peg offset (/3 mm) of all 4 planets ``(N, 8)``."""
    s = env.sun_gear_state
    s.refresh(env)
    return torch.cat(((s.planet_lift_m / 0.005).clamp(0.0, 5.0), (s.planet_radial_m / 0.003).clamp(0.0, 5.0)), dim=-1)


def action_delay_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalized per-episode servo action delay ``(N, 1)``."""
    return env.sun_gear_state.action_delay_steps.float().unsqueeze(-1) / 2.0
