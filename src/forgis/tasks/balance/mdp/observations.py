# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Asymmetric Actor-Critic observation terms for size-blind loose-carrier sun-gear insertion.

- **Actor (`policy`)**: 100% real-robot ``cell.state()`` observables, completely blind to ``kit_size``
  (21 dims per frame × 8 stacked history frames = 168 dims → stateless ONNX export).
- **Critic (`critic`)**: Privileged simulation state (live carrier pose & slide, exact 4-planet
  tooth-valley angular errors, noiseless D6 wrench, planet peg disturbance, latency steps).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .d6_mount import get_sun_gear_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_WRENCH_NORM_SCALES = (10.0, 10.0, 20.0, 1.5, 1.5, 1.5)


# ---------------------------------------------------------------------------
# Size-Blind Actor Observations (Real-Robot cell.state() Observables Only)
# ---------------------------------------------------------------------------


def tcp_pos_rel_est(env: ManagerBasedRLEnv, scale_m: float = 0.020) -> torch.Tensor:
    """TCP offset ``(p_tcp - p_goal_est) / scale_m`` relative to fixed size-blind pre-contact estimate ``(N, 3)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    return ((state.tcp_pos_w - state.p_goal_est_w) / float(scale_m)).clamp(-5.0, 5.0)


def wrist_yaw_rel_sincos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Cumulative wrist yaw from approach start encoded as ``[sin(dyaw), cos(dyaw)]`` ``(N, 2)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    dyaw = state.wrist_yaw_now - state.wrist_yaw_init
    return torch.stack((torch.sin(dyaw), torch.cos(dyaw)), dim=-1)


def tcp_lin_vel(env: ManagerBasedRLEnv, scale_m_s: float = 0.05) -> torch.Tensor:
    """TCP linear velocity in base frame scaled by ``scale_m_s`` ``(N, 3)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    return (state.tcp_lin_vel_w / float(scale_m_s)).clamp(-5.0, 5.0)


def tcp_ang_vel(env: ManagerBasedRLEnv, scale_rad_s: float = 1.0) -> torch.Tensor:
    """TCP angular velocity in base frame scaled by ``scale_rad_s`` ``(N, 3)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    return (state.tcp_ang_vel_w / float(scale_rad_s)).clamp(-5.0, 5.0)


def wrench_tared_ema(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Tared, corrupted, EMA-filtered 6D wrist wrench ``[Fx/10, Fy/10, Fz/20, Tx/1.5, Ty/1.5, Tz/1.5]`` ``(N, 6)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    scales = torch.tensor(_WRENCH_NORM_SCALES, device=env.device, dtype=torch.float32)
    return (state.wrench_ema_w / scales).clamp(-2.5, 2.5)


def last_servo_action(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Previous 4-DoF policy action ``a_{t-1}`` ``(N, 4)``."""
    return env.action_manager.action


# Backward-compatible alias
observation = tcp_pos_rel_est


# ---------------------------------------------------------------------------
# Privileged Critic Observations (Simulation Only)
# ---------------------------------------------------------------------------


def sun_pos_rel_live_seat(env: ManagerBasedRLEnv, scale_m: float = 0.020) -> torch.Tensor:
    """True sun bottom offset relative to the LIVE carrier plate seat ``(N, 3)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    seat_pos = state.carrier_pos_w.clone()
    seat_pos[:, 2] = seat_pos[:, 2] + state.plate_thickness
    return ((state.sun_pos_w - seat_pos) / float(scale_m)).clamp(-5.0, 5.0)


def carrier_drift_state(env: ManagerBasedRLEnv, xy_scale_m: float = 0.010) -> torch.Tensor:
    """Loose-carrier displacement from start pose ``[dx, dy, dz, sin(dyaw)]`` ``(N, 4)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    dpos = ((state.carrier_pos_w - state.p_carrier_init_w) / float(xy_scale_m)).clamp(-5.0, 5.0)
    dyaw = torch.sin(state.carrier_yaw_drift_rad()).unsqueeze(-1)
    return torch.cat((dpos, dyaw), dim=-1)


def sun_tilt_vector(env: ManagerBasedRLEnv, gain: float = 10.0) -> torch.Tensor:
    """Horizontal projection ``(z_x, z_y)`` of sun local +Z axis scaled by ``gain`` ``(N, 2)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    return (state.sun_tilt_xy() * float(gain)).clamp(-5.0, 5.0)


def sun_velocity(env: ManagerBasedRLEnv) -> torch.Tensor:
    """True sun linear (scaled by 0.05 m/s) and angular (scaled by 1.0 rad/s) velocities ``(N, 6)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    v_lin = (state.sun_lin_vel_w / 0.05).clamp(-5.0, 5.0)
    v_ang = (state.sun_ang_vel_w / 1.0).clamp(-5.0, 5.0)
    return torch.cat((v_lin, v_ang), dim=-1)


def wrench_true_scaled(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Noiseless analytical 6D D6 spring-damper wrench ``(N, 6)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    scales = torch.tensor(_WRENCH_NORM_SCALES, device=env.device, dtype=torch.float32)
    return (state.wrench_true_w / scales).clamp(-3.0, 3.0)


def planet_tooth_phase_err(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalized signed angular error in ``[-1, 1]`` to nearest meshing valley on each of the 4 planets ``(N, 4)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    err = state.planet_tooth_phase_errors_rad()
    half_pitch = (0.5 * state.tooth_pitch_rad).clamp(min=1.0e-4).unsqueeze(-1)
    return (err / half_pitch).clamp(-1.0, 1.0)


def planet_peg_disturbance(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vertical lift (/5 mm) and radial peg offset (/3 mm) of all 4 planets ``(N, 8)``."""
    state = get_sun_gear_state(env)
    state.refresh(env)
    lift_m, radial_m = state.planet_peg_errors()
    return torch.cat(((lift_m / 0.005).clamp(0.0, 5.0), (radial_m / 0.003).clamp(0.0, 5.0)), dim=-1)


def action_delay_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalized per-episode servo action delay ``(N, 1)``."""
    state = get_sun_gear_state(env)
    return state.action_delay_steps.float().unsqueeze(-1) / 2.0
