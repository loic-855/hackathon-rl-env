# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compliant 6-DoF D6 mount, analytical virtual wrench, shared GPU state, and Torch math helpers."""

from __future__ import annotations

import dataclasses
import math
import re
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import isaaclab.sim as sim_utils

from forgis.assets.gears import GEAR_KITS, GEAR_SIZES, GearSize
from forgis.assets.ur12e_cell import (
    D6_GRASP_ECC_TILT_RAD,
    D6_GRASP_ECC_XY_M,
    D6_GRASP_ECC_Z_M,
    D6_MOUNT_LIN_DAMPING_NS_M,
    D6_MOUNT_LIN_LIMIT_M,
    D6_MOUNT_LIN_STIFFNESS_N_M,
    D6_MOUNT_ROT_DAMPING_NMS_RAD,
    D6_MOUNT_ROT_LIMIT_RAD,
    D6_MOUNT_ROT_STIFFNESS_NM_RAD,
    ROBOTIQ_FINGER_LINK_NAMES,
    TOP_DOWN_WRIST_QUAT_XYZW,
    WRIST_TO_TCP_Z_M,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObjectCollection
    from isaaclab.envs import ManagerBasedEnv

_ENV_INDEX_RE = re.compile(r"/env_(\d+)/")
_GRAVITY_M_S2: float = 9.81
_RAD_TO_DEG: float = 180.0 / math.pi
_DEG_TO_RAD: float = math.pi / 180.0


# ---------------------------------------------------------------------------
# Shared Torch Quaternion, IK, and Isaac Lab 3.0 Helpers
# ---------------------------------------------------------------------------


def resolve_env_ids(env_ids: torch.Tensor | slice | None, all_env_ids: torch.Tensor) -> torch.Tensor:
    """Normalize Isaac Lab manager ``env_ids`` (``None``, ``slice``, or ``Tensor``) to a 1D long tensor."""
    if env_ids is None:
        return all_env_ids
    if isinstance(env_ids, slice):
        return all_env_ids[env_ids]
    return env_ids.to(device=all_env_ids.device, dtype=torch.long)


def set_robot_targets(
    robot: Articulation,
    target_pos: torch.Tensor,
    target_vel: torch.Tensor,
    joint_ids: Sequence[int],
    env_ids: torch.Tensor,
) -> None:
    """Stage joint position and velocity targets via Isaac Lab 3.0 actuator commands."""
    cmd = robot.actuators.target_command
    cmd.set_position_index(value=target_pos, joint_ids=joint_ids, env_ids=env_ids)
    cmd.set_velocity_index(value=target_vel, joint_ids=joint_ids, env_ids=env_ids)


def quat_mul_xyzw(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Batched Hamilton product ``q1 * q2`` in XYZW order."""
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        dim=-1,
    )


def quat_conj_xyzw(q: torch.Tensor) -> torch.Tensor:
    """Batched quaternion conjugate in XYZW order."""
    return torch.cat((-q[..., :3], q[..., 3:4]), dim=-1)


def quat_apply_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate batched 3D vectors ``v`` by unit XYZW quaternions ``q``."""
    qv, qw = q[..., :3], q[..., 3:4]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * t + torch.linalg.cross(qv, t, dim=-1)


def axis_angle_from_quat_xyzw(q: torch.Tensor) -> torch.Tensor:
    """Convert unit XYZW quaternions to shortest-arc 3D rotation vectors [rad]."""
    q = torch.where(q[..., 3:4] < 0.0, -q, q)
    v, w = q[..., :3], q[..., 3:4].clamp(-1.0, 1.0)
    sin_half = torch.linalg.norm(v, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, w)
    scale = torch.where(sin_half > 1.0e-6, angle / sin_half.clamp(min=1.0e-6), torch.full_like(sin_half, 2.0))
    return v * scale


def yaw_from_quat_xyzw(q: torch.Tensor) -> torch.Tensor:
    """Extract base-frame Z yaw [rad] from XYZW unit quaternion."""
    x, y, z, w = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw_xyzw(yaw: torch.Tensor) -> torch.Tensor:
    """Build XYZW unit quaternions for pure base-Z yaw rotation."""
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack((zeros, zeros, torch.sin(half), torch.cos(half)), dim=-1)


def skew_symmetric(v: torch.Tensor) -> torch.Tensor:
    """Return batch of 3x3 skew-symmetric matrices ``[v]_x`` for ``v`` of shape ``(B, 3)``."""
    z = torch.zeros_like(v[:, 0])
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    return torch.stack(
        (
            torch.stack((z, -vz, vy), dim=-1),
            torch.stack((vz, z, -vx), dim=-1),
            torch.stack((-vy, vx, z), dim=-1),
        ),
        dim=1,
    )


def dls_ik_step(jacobian: torch.Tensor, delta_pose: torch.Tensor, lam2_eye6: torch.Tensor) -> torch.Tensor:
    """Solve one damped-least-squares IK step ``dq = J^T (J J^T + lam^2 I)^-1 dx``."""
    j_t = jacobian.transpose(-2, -1)
    sol = torch.linalg.solve(torch.bmm(jacobian, j_t) + lam2_eye6, delta_pose.unsqueeze(-1))
    return torch.bmm(j_t, sol).squeeze(-1)


# ---------------------------------------------------------------------------
# Shared GPU Runtime State
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class KitCollectionBinding:
    """Mapping between one per-size ``RigidObjectCollection`` and global env IDs."""

    size: GearSize
    collection: RigidObjectCollection
    carrier_idx: int
    planet_idxs: tuple[int, ...]
    planet_idxs_t: torch.Tensor  # (4,) long
    sun_idx: int
    global_env_ids: torch.Tensor  # (M,) long
    env_to_local: torch.Tensor  # (N,) long, -1 where kit is absent


class SunGearRuntimeState:
    """Centralized GPU tensor cache shared across actions, observations, rewards, terminations, and curriculum."""

    def __init__(
        self,
        env: ManagerBasedEnv,
        robot: Articulation,
        eef_body_idx: int,
        kit_bindings: list[KitCollectionBinding],
        active_size_indices: torch.Tensor,
        active_sizes: list[GearSize],
    ) -> None:
        n = int(env.num_envs)
        dev = env.device
        self.num_envs = n
        self.device = dev
        self.robot = robot
        self.eef_body_idx = int(eef_body_idx)
        self.kit_bindings = kit_bindings
        self.active_size_indices = active_size_indices
        self.active_sizes = active_sizes

        # Pre-cached constant tensors
        self.all_env_ids = torch.arange(n, device=dev, dtype=torch.long)
        self.wrench_norm_scales = torch.tensor((10.0, 10.0, 20.0, 1.5, 1.5, 1.5), device=dev, dtype=torch.float32)
        self.peg_angles_offset = torch.tensor(
            [[0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi]], device=dev, dtype=torch.float32
        )
        self._size_arange = torch.arange(len(GEAR_SIZES), device=dev, dtype=torch.long).unsqueeze(0)
        self._wrist_to_tcp_batch = torch.tensor([[0.0, 0.0, WRIST_TO_TCP_Z_M]], device=dev).expand(n, 3)

        # Static per-env gear specs
        specs = [GEAR_KITS[s] for s in active_sizes]
        self.plate_thickness = torch.tensor([s.plate_thickness_m for s in specs], device=dev, dtype=torch.float32)
        self.planet_seat_z = torch.tensor([s.planet_seat_z_m for s in specs], device=dev, dtype=torch.float32)
        self.planet_top_z = torch.tensor([s.planet_top_z_m for s in specs], device=dev, dtype=torch.float32)
        self.gear_height = torch.tensor([s.gear_height_m for s in specs], device=dev, dtype=torch.float32)
        self.gear_half_height = torch.tensor([s.gear_half_height_m for s in specs], device=dev, dtype=torch.float32)
        self.tooth_pitch_rad = torch.tensor([s.tooth_pitch_rad for s in specs], device=dev, dtype=torch.float32)
        self.sun_gravity_z = torch.tensor(
            [s.mass_sun_kg * _GRAVITY_M_S2 for s in specs], device=dev, dtype=torch.float32
        )
        self.peg_local_xy = torch.tensor([s.peg_local_xy for s in specs], device=dev, dtype=torch.float32)
        self.sun_center_local = torch.zeros((n, 3), device=dev, dtype=torch.float32)
        self.sun_center_local[:, 2] = self.gear_half_height

        # Per-env D6 mount parameters (overwritten in-place by startup event)
        nom_pos0, nom_quat0 = _compute_d6_local_frames(
            np.zeros((1, 2)), np.zeros(1), np.zeros((1, 2))
        )
        self.mount_local_pos0 = torch.tensor(nom_pos0, device=dev).repeat(n, 1)
        self.mount_local_quat0_xyzw = torch.tensor(nom_quat0, device=dev).repeat(n, 1)
        self.k_lin = torch.tensor(D6_MOUNT_LIN_STIFFNESS_N_M, device=dev).unsqueeze(0).repeat(n, 1)
        self.d_lin = torch.tensor(D6_MOUNT_LIN_DAMPING_NS_M, device=dev).unsqueeze(0).repeat(n, 1)
        self.k_rot = torch.tensor(D6_MOUNT_ROT_STIFFNESS_NM_RAD, device=dev).unsqueeze(0).repeat(n, 1)
        self.d_rot = torch.tensor(D6_MOUNT_ROT_DAMPING_NMS_RAD, device=dev).unsqueeze(0).repeat(n, 1)

        # Per-episode reset anchors & virtual wrench DR
        self.p_goal_est_w = torch.zeros((n, 3), device=dev)
        self.p_carrier_init_w = torch.zeros((n, 3), device=dev)
        self.yaw_carrier_init = torch.zeros(n, device=dev)
        self.wrist_yaw_init = torch.zeros(n, device=dev)
        self.table_z_w = torch.zeros(n, device=dev)

        self.wrench_ema_alpha: float = 0.30
        self.wrench_scale = torch.ones((n, 6), device=dev)
        self.wrench_bias = torch.zeros((n, 6), device=dev)
        self.wrench_noise_std_f: float = 0.40
        self.wrench_noise_std_t: float = 0.02

        # Live body states
        self.eef_pos_w = torch.zeros((n, 3), device=dev)
        self.eef_quat_w = torch.zeros((n, 4), device=dev)
        self.eef_quat_w[:, 3] = 1.0
        self.eef_lin_vel_w = torch.zeros((n, 3), device=dev)
        self.eef_ang_vel_w = torch.zeros((n, 3), device=dev)

        self.tcp_pos_w = torch.zeros((n, 3), device=dev)
        self.tcp_lin_vel_w = torch.zeros((n, 3), device=dev)
        self.tcp_ang_vel_w = torch.zeros((n, 3), device=dev)
        self.wrist_yaw_now = torch.zeros(n, device=dev)

        self.carrier_pos_w = torch.zeros((n, 3), device=dev)
        self.carrier_quat_w = torch.zeros((n, 4), device=dev)
        self.carrier_quat_w[:, 3] = 1.0
        self.carrier_yaw_now = torch.zeros(n, device=dev)

        self.planets_pos_w = torch.zeros((n, 4, 3), device=dev)
        self.planets_quat_w = torch.zeros((n, 4, 4), device=dev)
        self.planets_quat_w[:, :, 3] = 1.0

        self.sun_pos_w = torch.zeros((n, 3), device=dev)
        self.sun_quat_w = torch.zeros((n, 4), device=dev)
        self.sun_quat_w[:, 3] = 1.0
        self.sun_lin_vel_w = torch.zeros((n, 3), device=dev)
        self.sun_ang_vel_w = torch.zeros((n, 3), device=dev)

        self.wrench_true_w = torch.zeros((n, 6), device=dev)
        self.wrench_ema_w = torch.zeros((n, 6), device=dev)

        # Precomputed per-step derived tensors (shared across obs, rewards, terminations)
        self.xy_err_m = torch.zeros(n, device=dev)
        self.depth_frac = torch.zeros(n, device=dev)
        self.slide_m = torch.zeros(n, device=dev)
        self.carrier_yaw_drift = torch.zeros(n, device=dev)
        self.sun_tilt_xy = torch.zeros((n, 2), device=dev)
        self.planet_lift_m = torch.zeros((n, 4), device=dev)
        self.planet_radial_m = torch.zeros((n, 4), device=dev)
        self.peak_force_n = torch.zeros(n, device=dev)
        self.peak_lat_force_n = torch.zeros(n, device=dev)
        self.peak_axial_force_n = torch.zeros(n, device=dev)

        # Substep peaks, action latency, and episode accumulators
        self.action_delay_steps = torch.ones(n, device=dev, dtype=torch.long)
        self.force_clamped_step = torch.zeros(n, device=dev, dtype=torch.bool)
        self.substep_peak_force_n = torch.zeros(n, device=dev)
        self.substep_peak_lat_force_n = torch.zeros(n, device=dev)
        self.substep_peak_axial_force_n = torch.zeros(n, device=dev)

        self.seated_hold_steps = torch.zeros(n, device=dev, dtype=torch.long)
        self.episode_succeeded = torch.zeros(n, device=dev, dtype=torch.bool)
        self.episode_planet_dislodged = torch.zeros(n, device=dev, dtype=torch.bool)
        self.episode_carrier_pushed = torch.zeros(n, device=dev, dtype=torch.bool)
        self.episode_force_aborted = torch.zeros(n, device=dev, dtype=torch.bool)
        self.episode_peak_force_n = torch.zeros(n, device=dev)
        self.episode_peak_lat_force_n = torch.zeros(n, device=dev)
        self.episode_peak_axial_force_n = torch.zeros(n, device=dev)
        self.episode_max_depth_frac = torch.zeros(n, device=dev)
        self.episode_max_carrier_slide_m = torch.zeros(n, device=dev)
        self.episode_force_clamp_steps = torch.zeros(n, device=dev)
        self.episode_steps_taken = torch.zeros(n, device=dev)

        # Curriculum & rolling telemetry
        self.curriculum_xy_radius_m: float = 0.002
        self.rolling_success_ema: float = 0.0
        self.rolling_success_by_size: dict[GearSize, float] = {s: 0.0 for s in GEAR_SIZES}
        self.completed_episodes_count: int = 0
        self.completed_by_size: dict[GearSize, int] = {s: 0 for s in GEAR_SIZES}
        self.last_curriculum_episode_count: int = 0

        self._last_refresh_step: int = -1
        self._last_substep_step: int = -1

    def _gather_eef_and_sun(self) -> None:
        """Fast substep gather: only wrist_3_link and sun gear states."""
        rdata = self.robot.data
        self.eef_pos_w = rdata.body_pos_w.torch[:, self.eef_body_idx]
        self.eef_quat_w = rdata.body_quat_w.torch[:, self.eef_body_idx]
        self.eef_lin_vel_w = rdata.body_lin_vel_w.torch[:, self.eef_body_idx]
        self.eef_ang_vel_w = rdata.body_ang_vel_w.torch[:, self.eef_body_idx]

        for b in self.kit_bindings:
            cdata = b.collection.data
            g = b.global_env_ids
            self.sun_pos_w[g] = cdata.body_pos_w.torch[:, b.sun_idx]
            self.sun_quat_w[g] = cdata.body_quat_w.torch[:, b.sun_idx]
            self.sun_lin_vel_w[g] = cdata.body_lin_vel_w.torch[:, b.sun_idx]
            self.sun_ang_vel_w[g] = cdata.body_ang_vel_w.torch[:, b.sun_idx]

    def _gather_all_bodies(self) -> None:
        """Control-step gather: wrist, TCP, sun, loose carrier, and 4 planets."""
        self._gather_eef_and_sun()

        tcp_offset_w = quat_apply_xyzw(self.eef_quat_w, self._wrist_to_tcp_batch)
        self.tcp_pos_w = self.eef_pos_w + tcp_offset_w
        self.tcp_lin_vel_w = self.eef_lin_vel_w + torch.linalg.cross(self.eef_ang_vel_w, tcp_offset_w, dim=-1)
        self.tcp_ang_vel_w = self.eef_ang_vel_w
        self.wrist_yaw_now = yaw_from_quat_xyzw(quat_mul_xyzw(self.eef_quat_w, self.mount_local_quat0_xyzw))

        for b in self.kit_bindings:
            cdata = b.collection.data
            pos_all = cdata.body_pos_w.torch
            quat_all = cdata.body_quat_w.torch
            g = b.global_env_ids
            self.carrier_pos_w[g] = pos_all[:, b.carrier_idx]
            self.carrier_quat_w[g] = quat_all[:, b.carrier_idx]
            self.planets_pos_w[g] = pos_all[:, b.planet_idxs_t]
            self.planets_quat_w[g] = quat_all[:, b.planet_idxs_t]

        self.carrier_yaw_now = yaw_from_quat_xyzw(self.carrier_quat_w)

    def _compute_wrench(self) -> None:
        """Analytical tared 6D D6 spring-damper wrench exerted by the sun gear on the wrist in world frame."""
        r0_w = quat_apply_xyzw(self.eef_quat_w, self.mount_local_pos0)
        p0_w = self.eef_pos_w + r0_w
        q0_w = quat_mul_xyzw(self.eef_quat_w, self.mount_local_quat0_xyzw)
        q0_w = q0_w / torch.linalg.norm(q0_w, dim=-1, keepdim=True).clamp(min=1.0e-8)
        v0_w = self.eef_lin_vel_w + torch.linalg.cross(self.eef_ang_vel_w, r0_w, dim=-1)

        r1_w = quat_apply_xyzw(self.sun_quat_w, self.sun_center_local)
        p1_w = self.sun_pos_w + r1_w
        v1_w = self.sun_lin_vel_w + torch.linalg.cross(self.sun_ang_vel_w, r1_w, dim=-1)

        q0_inv = quat_conj_xyzw(q0_w)
        dp_0 = quat_apply_xyzw(q0_inv, p1_w - p0_w)
        dv_0 = quat_apply_xyzw(q0_inv, v1_w - v0_w)
        dtheta_0 = axis_angle_from_quat_xyzw(quat_mul_xyzw(q0_inv, self.sun_quat_w))
        dw_0 = quat_apply_xyzw(q0_inv, self.sun_ang_vel_w - self.eef_ang_vel_w)

        f_w = quat_apply_xyzw(q0_w, self.k_lin * dp_0 + self.d_lin * dv_0)
        t_w = quat_apply_xyzw(q0_w, self.k_rot * dtheta_0 + self.d_rot * dw_0)
        f_w[:, 2] += self.sun_gravity_z
        self.wrench_true_w = torch.cat((f_w, t_w), dim=-1)

    def _update_derived(self) -> None:
        """Compute all stateless geometry and peak-force tensors once per control step."""
        self.xy_err_m = torch.linalg.norm(self.sun_pos_w[:, :2] - self.carrier_pos_w[:, :2], dim=-1)
        z_planet_top_w = self.carrier_pos_w[:, 2] + self.planet_top_z
        self.depth_frac = ((z_planet_top_w - self.sun_pos_w[:, 2]) / self.gear_height).clamp(0.0, 1.0)

        self.slide_m = torch.linalg.norm(self.carrier_pos_w[:, :2] - self.p_carrier_init_w[:, :2], dim=-1)
        diff = self.carrier_yaw_now - self.yaw_carrier_init
        self.carrier_yaw_drift = torch.atan2(torch.sin(diff), torch.cos(diff))

        # Horizontal projection (z_x, z_y) of sun local +Z axis from unit XYZW quaternion
        sx, sy, sz, sw = self.sun_quat_w.unbind(-1)
        self.sun_tilt_xy = torch.stack((2.0 * (sx * sz + sw * sy), 2.0 * (sy * sz - sw * sx)), dim=-1)

        cos_c = torch.cos(self.carrier_yaw_now).unsqueeze(-1)
        sin_c = torch.sin(self.carrier_yaw_now).unsqueeze(-1)
        px, py = self.peg_local_xy[:, :, 0], self.peg_local_xy[:, :, 1]
        dx = self.planets_pos_w[:, :, 0] - (self.carrier_pos_w[:, 0:1] + cos_c * px - sin_c * py)
        dy = self.planets_pos_w[:, :, 1] - (self.carrier_pos_w[:, 1:2] + sin_c * px + cos_c * py)
        self.planet_radial_m = torch.hypot(dx, dy)
        expected_z = self.carrier_pos_w[:, 2:3] + self.planet_seat_z.unsqueeze(-1)
        self.planet_lift_m = (self.planets_pos_w[:, :, 2] - expected_z).clamp(min=0.0)

        f_true = self.wrench_true_w[:, :3]
        self.peak_force_n = torch.maximum(torch.linalg.norm(f_true, dim=-1), self.substep_peak_force_n)
        self.peak_lat_force_n = torch.maximum(torch.linalg.norm(f_true[:, :2], dim=-1), self.substep_peak_lat_force_n)
        self.peak_axial_force_n = torch.maximum(torch.abs(f_true[:, 2]), self.substep_peak_axial_force_n)

    def record_substep(self, common_step_counter: int) -> None:
        """Track peak D6 contact forces across physics substeps."""
        if common_step_counter != self._last_substep_step:
            self.substep_peak_force_n.zero_()
            self.substep_peak_lat_force_n.zero_()
            self.substep_peak_axial_force_n.zero_()
            self._last_substep_step = common_step_counter

        self._gather_eef_and_sun()
        self._compute_wrench()
        f_true = self.wrench_true_w[:, :3]
        self.substep_peak_force_n = torch.maximum(self.substep_peak_force_n, torch.linalg.norm(f_true, dim=-1))
        self.substep_peak_lat_force_n = torch.maximum(
            self.substep_peak_lat_force_n, torch.linalg.norm(f_true[:, :2], dim=-1)
        )
        self.substep_peak_axial_force_n = torch.maximum(self.substep_peak_axial_force_n, torch.abs(f_true[:, 2]))

    def refresh(self, env: ManagerBasedEnv) -> None:
        """Refresh live poses, wrench EMA, derived tensors, and episode accumulators once per step."""
        step_now = env.common_step_counter
        if step_now == self._last_refresh_step:
            return

        self._gather_all_bodies()
        self._compute_wrench()

        if step_now > 0:
            noise = torch.empty_like(self.wrench_true_w)
            noise[:, :3].normal_(0.0, self.wrench_noise_std_f)
            noise[:, 3:].normal_(0.0, self.wrench_noise_std_t)
            measured = self.wrench_true_w * self.wrench_scale + self.wrench_bias + noise
            alpha = self.wrench_ema_alpha
            self.wrench_ema_w = (1.0 - alpha) * self.wrench_ema_w + alpha * measured

        self._update_derived()

        if step_now > 0:
            self.episode_peak_force_n = torch.maximum(self.episode_peak_force_n, self.peak_force_n)
            self.episode_peak_lat_force_n = torch.maximum(self.episode_peak_lat_force_n, self.peak_lat_force_n)
            self.episode_peak_axial_force_n = torch.maximum(self.episode_peak_axial_force_n, self.peak_axial_force_n)
            self.episode_max_depth_frac = torch.maximum(self.episode_max_depth_frac, self.depth_frac)
            self.episode_max_carrier_slide_m = torch.maximum(self.episode_max_carrier_slide_m, self.slide_m)

            z_err = torch.abs(self.sun_pos_w[:, 2] - (self.carrier_pos_w[:, 2] + self.plate_thickness))
            sun_speed = torch.linalg.norm(self.sun_lin_vel_w, dim=-1)
            is_seated = (
                (z_err < 0.0008)
                & (self.xy_err_m < 0.0015)
                & (self.peak_force_n < 12.0)
                & (self.slide_m < 0.006)
                & (sun_speed < 0.025)
            )
            self.seated_hold_steps = torch.where(
                is_seated, self.seated_hold_steps + 1, torch.zeros_like(self.seated_hold_steps)
            )
            self.episode_succeeded |= self.seated_hold_steps >= 5
            self.episode_force_clamp_steps += self.force_clamped_step.float()
            self.episode_steps_taken += 1.0

        self._last_refresh_step = step_now

    def sync_after_reset(self, env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
        """Reset episode buffers for ``env_ids`` and refresh kinematic cache without double-stepping running envs."""
        n = len(env_ids)
        self.wrench_scale[env_ids] = 0.70 + 0.60 * torch.rand((n, 6), device=self.device)
        bias = torch.empty((n, 6), device=self.device)
        bias[:, :3] = (2.0 * torch.rand((n, 3), device=self.device) - 1.0) * 1.5
        bias[:, 3:] = (2.0 * torch.rand((n, 3), device=self.device) - 1.0) * 0.08
        self.wrench_bias[env_ids] = bias
        self.wrench_ema_w[env_ids] = 0.0

        self.force_clamped_step[env_ids] = False
        self.substep_peak_force_n[env_ids] = 0.0
        self.substep_peak_lat_force_n[env_ids] = 0.0
        self.substep_peak_axial_force_n[env_ids] = 0.0

        self.seated_hold_steps[env_ids] = 0
        self.episode_succeeded[env_ids] = False
        self.episode_planet_dislodged[env_ids] = False
        self.episode_carrier_pushed[env_ids] = False
        self.episode_force_aborted[env_ids] = False
        self.episode_peak_force_n[env_ids] = 0.0
        self.episode_peak_lat_force_n[env_ids] = 0.0
        self.episode_peak_axial_force_n[env_ids] = 0.0
        self.episode_max_depth_frac[env_ids] = 0.0
        self.episode_max_carrier_slide_m[env_ids] = 0.0
        self.episode_force_clamp_steps[env_ids] = 0.0
        self.episode_steps_taken[env_ids] = 0.0

        self._gather_all_bodies()
        self._compute_wrench()
        self._update_derived()
        self._last_refresh_step = env.common_step_counter

    def planet_tooth_phase_errors_rad(self) -> torch.Tensor:
        """Signed angular distance [rad] from sun to nearest planet meshing valley in ``[-pitch/2, pitch/2]``."""
        sun_yaw = yaw_from_quat_xyzw(self.sun_quat_w).unsqueeze(-1)
        planet_yaws = yaw_from_quat_xyzw(self.planets_quat_w)
        peg_angles = self.carrier_yaw_now.unsqueeze(-1) + self.peg_angles_offset
        pitch = self.tooth_pitch_rad.unsqueeze(-1)
        raw = (sun_yaw - peg_angles) + (planet_yaws - peg_angles) + 0.5 * pitch
        return torch.remainder(raw + 0.5 * pitch, pitch) - 0.5 * pitch

    def harvest_completed_episodes(self, env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
        """Log batch metrics for completed episodes into ``env.extras['log']`` (idempotent, 1 GPU->CPU sync)."""
        if len(env_ids) == 0:
            return
        done_ids = env_ids[self.episode_steps_taken[env_ids] > 0.0]
        n_done = len(done_ids)
        if n_done == 0:
            return

        succ = self.episode_succeeded[done_ids].float()
        done_steps = self.episode_steps_taken[done_ids]
        one_hot = self.active_size_indices[done_ids].unsqueeze(1) == self._size_arange
        size_counts = one_hot.sum(dim=0).float()
        size_succ_sums = (one_hot * succ.unsqueeze(1)).sum(dim=0)
        succ_count = succ.sum()
        succ_time_sum = (done_steps * succ).sum() * float(env.step_dt)

        # Single batched GPU->CPU transfer for all metrics
        packed = torch.cat(
            (
                torch.stack(
                    (
                        succ.mean(),
                        self.episode_max_depth_frac[done_ids].mean(),
                        self.xy_err_m[done_ids].mean() * 1000.0,
                        self.episode_max_carrier_slide_m[done_ids].mean() * 1000.0,
                        self.episode_peak_force_n[done_ids].mean(),
                        self.episode_peak_lat_force_n[done_ids].mean(),
                        self.episode_peak_axial_force_n[done_ids].mean(),
                        (self.episode_force_clamp_steps[done_ids] / done_steps).mean(),
                        self.episode_planet_dislodged[done_ids].float().mean(),
                        self.episode_carrier_pushed[done_ids].float().mean(),
                        self.episode_force_aborted[done_ids].float().mean(),
                        succ_count,
                        succ_time_sum,
                    )
                ),
                size_counts,
                size_succ_sums,
            )
        ).tolist()

        metric_keys = (
            "Metrics/batch_success_rate",
            "Metrics/max_engagement_depth_frac",
            "Metrics/final_xy_err_mm",
            "Metrics/carrier_slide_mm",
            "Metrics/peak_force_N",
            "Metrics/peak_lateral_force_N",
            "Metrics/peak_axial_force_N",
            "Metrics/force_ceiling_rate",
            "Metrics/planet_dislodged_rate",
            "Metrics/carrier_pushed_fail_rate",
            "Metrics/force_abort_rate",
        )
        n_m = len(metric_keys)
        mean_succ = packed[0]
        n_succ, time_sum = packed[n_m], packed[n_m + 1]
        n_sizes = len(GEAR_SIZES)
        counts_list = packed[n_m + 2 : n_m + 2 + n_sizes]
        sums_list = packed[n_m + 2 + n_sizes :]

        beta = min(0.25, max(0.02, n_done / max(64.0, float(self.num_envs))))
        if self.completed_episodes_count == 0:
            self.rolling_success_ema = mean_succ
        else:
            self.rolling_success_ema = (1.0 - beta) * self.rolling_success_ema + beta * mean_succ
        self.completed_episodes_count += n_done

        log = env.extras.setdefault("log", {})
        log["Metrics/success_rate"] = self.rolling_success_ema
        for key, val in zip(metric_keys, packed[:n_m]):
            log[key] = val
        for sz, sn_f, s_sum in zip(GEAR_SIZES, counts_list, sums_list):
            sn = int(sn_f)
            if sn > 0:
                s_val = s_sum / sn
                if self.completed_by_size[sz] == 0:
                    self.rolling_success_by_size[sz] = s_val
                else:
                    s_beta = min(0.25, max(0.05, sn / 32.0))
                    prev = self.rolling_success_by_size[sz]
                    self.rolling_success_by_size[sz] = (1.0 - s_beta) * prev + s_beta * s_val
                self.completed_by_size[sz] += sn
            if self.completed_by_size[sz] > 0:
                log[f"Metrics/success_rate_{sz}"] = self.rolling_success_by_size[sz]
        log["Curriculum/xy_error_radius_mm"] = self.curriculum_xy_radius_m * 1000.0
        if n_succ > 0.0:
            log["Metrics/mean_time_to_seat_s"] = time_sum / n_succ

        self.episode_steps_taken[done_ids] = 0.0


# ---------------------------------------------------------------------------
# Startup USD Event: Author D6 Mounts, Collision Filters & Shared Friction DR
# ---------------------------------------------------------------------------


def _compute_d6_local_frames(
    ecc_xy: np.ndarray,
    ecc_z: np.ndarray,
    tilt_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ``(local_pos0 (N, 3), local_quat0_xyzw (N, 4))`` aligning Frame0 with upright sun."""
    pos0 = np.empty((len(ecc_z), 3), dtype=np.float32)
    pos0[:, :2] = ecc_xy
    pos0[:, 2] = WRIST_TO_TCP_Z_M + ecc_z

    cr, sr = np.cos(0.5 * tilt_xy[:, 0]), np.sin(0.5 * tilt_xy[:, 0])
    cp, sp = np.cos(0.5 * tilt_xy[:, 1]), np.sin(0.5 * tilt_xy[:, 1])
    x2, y2, z2, w2 = sr * cp, cr * sp, -sr * sp, cr * cp

    # Hamilton product q_top_conj * q_tilt
    x1 = -TOP_DOWN_WRIST_QUAT_XYZW[0]
    y1 = -TOP_DOWN_WRIST_QUAT_XYZW[1]
    z1 = -TOP_DOWN_WRIST_QUAT_XYZW[2]
    w1 = TOP_DOWN_WRIST_QUAT_XYZW[3]
    q = np.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        axis=-1,
    )
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[:, 3:4] < 0.0, -q, q)
    return pos0, q.astype(np.float32)


def _define_friction_buckets(stage, prefix: str, mu_range: tuple[float, float], num_buckets: int) -> list[Any]:
    """Create ``num_buckets`` shared USD physics materials spanning ``mu_range``."""
    from pxr import UsdPhysics, UsdShade

    mats = []
    for i, mu_d in enumerate(np.linspace(mu_range[0], mu_range[1], num_buckets)):
        pmat = UsdShade.Material.Define(stage, f"{prefix}_{i}")
        pm = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
        pm.CreateStaticFrictionAttr().Set(float(mu_d + 0.05))
        pm.CreateDynamicFrictionAttr().Set(float(mu_d))
        pm.CreateRestitutionAttr().Set(0.0)
        mats.append(pmat)
    return mats


def _env_idx_from_path(prim_path: str) -> int:
    m = _ENV_INDEX_RE.search(prim_path)
    if m is None:
        raise RuntimeError(f"Could not parse /env_<id>/ from prim path '{prim_path}'")
    return int(m.group(1))


def prestartup_sun_collision_filters(env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> None:
    """Pre-startup USD collision filters for sun-gear insertion (runs BEFORE sim.reset())."""
    from pxr import Sdf, UsdPhysics

    t0 = time.perf_counter()
    stage = sim_utils.get_current_stage()
    robot0_prefix = "/World/envs/env_0/Robot/"
    robot_rel_paths: list[str] = []
    for p in stage.Traverse():
        ps = str(p.GetPath())
        if ps.startswith(robot0_prefix) and (p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI)):
            robot_rel_paths.append(ps[len(robot0_prefix) :])

    for eid in range(env.num_envs):
        ep = f"/World/envs/env_{eid}"
        robot_targets = [Sdf.Path(f"{ep}/Robot/{rel}") for rel in robot_rel_paths]
        for sz in GEAR_SIZES:
            sun_p = stage.GetPrimAtPath(f"{ep}/Gear_{sz}_Sun")
            if not sun_p.IsValid():
                continue
            sun_m = stage.GetPrimAtPath(f"{ep}/Gear_{sz}_Sun/mesh")
            UsdPhysics.FilteredPairsAPI.Apply(sun_p).CreateFilteredPairsRel().SetTargets(robot_targets)
            if sun_m.IsValid():
                UsdPhysics.FilteredPairsAPI.Apply(sun_m).CreateFilteredPairsRel().SetTargets(robot_targets)

            car_p = stage.GetPrimAtPath(f"{ep}/Gear_{sz}_Carrier")
            car_m = stage.GetPrimAtPath(f"{ep}/Gear_{sz}_Carrier/mesh")
            p_targets = [Sdf.Path(f"{ep}/Gear_{sz}_Planet_{k}") for k in range(4)] + [
                Sdf.Path(f"{ep}/Gear_{sz}_Planet_{k}/mesh") for k in range(4)
            ]
            UsdPhysics.FilteredPairsAPI.Apply(car_p).CreateFilteredPairsRel().SetTargets(p_targets)
            if car_m.IsValid():
                UsdPhysics.FilteredPairsAPI.Apply(car_m).CreateFilteredPairsRel().SetTargets(p_targets)
            break

    print(
        f"[INFO] SunGear prestartup filters: {env.num_envs} envs ({len(robot_rel_paths)} robot prims) "
        f"in {time.perf_counter() - t0:.2f}s"
    )


def setup_sun_gear_d6_mount_and_friction(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    *,
    ecc_xy_m: float = D6_GRASP_ECC_XY_M,
    ecc_z_m: float = D6_GRASP_ECC_Z_M,
    ecc_tilt_rad: float = D6_GRASP_ECC_TILT_RAD,
    compliance_scale_range: tuple[float, float] = (0.70, 1.30),
    tooth_mu_range: tuple[float, float] = (0.15, 0.35),
    table_mu_range: tuple[float, float] = (0.35, 0.65),
    planet_peg_damping_range: tuple[float, float] = (0.015, 0.060),
    num_friction_buckets: int = 8,
    seed: int = 42,
) -> None:
    """Startup event authoring per-env D6 mounts, finger-sun collision filters, and shared friction buckets."""
    from pxr import Gf, PhysxSchema, Sdf, UsdPhysics, UsdShade

    t0 = time.perf_counter()
    state: SunGearRuntimeState = env.sun_gear_state
    stage = sim_utils.get_current_stage()
    num_envs = state.num_envs
    rng = np.random.default_rng(seed)

    # Guarantee PhysX GPU patch/contact buffers on the USD PhysicsScene fit high env counts (4096 on L40S)
    patch_cap = max(1 << 18, num_envs * 512)
    contact_cap = max(1 << 22, num_envs * 2048)
    pairs_cap = max(1 << 21, num_envs * 2048)
    stack_bytes = 1 << 28 if num_envs >= 1024 else 1 << 26
    heap_bytes = 1 << 28 if num_envs >= 1024 else 1 << 26
    temp_bytes = 1 << 26 if num_envs >= 1024 else 1 << 24
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            ps_api = PhysxSchema.PhysxSceneAPI.Apply(prim)
            ps_api.CreateGpuMaxRigidPatchCountAttr().Set(patch_cap)
            ps_api.CreateGpuMaxRigidContactCountAttr().Set(contact_cap)
            ps_api.CreateGpuFoundLostPairsCapacityAttr().Set(pairs_cap)
            ps_api.CreateGpuFoundLostAggregatePairsCapacityAttr().Set(pairs_cap)
            ps_api.CreateGpuTotalAggregatePairsCapacityAttr().Set(pairs_cap)
            ps_api.CreateGpuCollisionStackSizeAttr().Set(stack_bytes)
            ps_api.CreateGpuHeapCapacityAttr().Set(heap_bytes)
            ps_api.CreateGpuTempBufferCapacityAttr().Set(temp_bytes)
            break

    # Collect per-env prim paths once across active kits
    env_sun_paths: dict[int, str] = {}
    env_carrier_paths: dict[int, str] = {}
    env_planet_paths: dict[int, list[str]] = {i: [] for i in range(num_envs)}
    for b in state.kit_bindings:
        sz = b.size
        objs = b.collection.cfg.rigid_objects
        for p in sim_utils.find_matching_prim_paths(objs[f"gear_{sz}_sun"].prim_path):
            env_sun_paths[_env_idx_from_path(p)] = p
        for p in sim_utils.find_matching_prim_paths(objs[f"gear_{sz}_carrier"].prim_path):
            env_carrier_paths[_env_idx_from_path(p)] = p
        for k in range(4):
            for p in sim_utils.find_matching_prim_paths(objs[f"gear_{sz}_planet_{k}"].prim_path):
                env_planet_paths[_env_idx_from_path(p)].append(p)

    env_robot_roots = {
        _env_idx_from_path(rp): rp for rp in sim_utils.find_matching_prim_paths(env.scene["robot"].cfg.prim_path)
    }
    if len(env_robot_roots) != num_envs or len(env_sun_paths) != num_envs or len(env_carrier_paths) != num_envs:
        raise RuntimeError(
            f"Prim count mismatch for num_envs={num_envs}: "
            f"robots={len(env_robot_roots)}, suns={len(env_sun_paths)}, carriers={len(env_carrier_paths)}"
        )

    # Resolve wrist_3_link and Robotiq finger relative paths once on env 0
    root0 = env_robot_roots[0]
    if stage.GetPrimAtPath(f"{root0}/wrist_3_link").IsValid():
        wrist_rel = "wrist_3_link"
    else:
        cands = sim_utils.find_matching_prim_paths(f"{root0}/.*/wrist_3_link")
        if len(cands) != 1:
            raise RuntimeError(f"Expected 1 wrist_3_link under {root0}, found {cands}")
        wrist_rel = cands[0][len(root0) + 1 :]

    finger_rels: list[str] = []
    for fname in ROBOTIQ_FINGER_LINK_NAMES:
        for rel in (f"ee_link/{fname}", fname):
            if stage.GetPrimAtPath(f"{root0}/{rel}").IsValid():
                finger_rels.append(rel)
                break
    if not finger_rels:
        raise RuntimeError(f"No Robotiq finger link prims found under {root0}")

    tooth_mats = _define_friction_buckets(stage, "/World/ForgisPhysMats/ToothMu", tooth_mu_range, num_friction_buckets)
    table_mats = _define_friction_buckets(stage, "/World/ForgisPhysMats/TableMu", table_mu_range, num_friction_buckets)

    # Pre-fetch and validate all prims
    env_work = []
    for eid in range(num_envs):
        robot_root = env_robot_roots[eid]
        wrist_path = f"{robot_root}/{wrist_rel}"
        sun_path = env_sun_paths[eid]
        c_path = env_carrier_paths[eid]
        p_paths = env_planet_paths[eid]
        sun_prim = stage.GetPrimAtPath(sun_path)
        c_prim = stage.GetPrimAtPath(c_path)
        p_prims = [stage.GetPrimAtPath(p) for p in p_paths]
        if (
            not stage.GetPrimAtPath(wrist_path).IsValid()
            or not sun_prim.IsValid()
            or not c_prim.IsValid()
            or len(p_prims) != 4
            or not all(p.IsValid() for p in p_prims)
        ):
            raise RuntimeError(f"Invalid gear/wrist prims in env_{eid}")
        env_work.append(
            (eid, state.active_sizes[eid], robot_root, wrist_path, sun_path, c_path, p_paths, sun_prim, c_prim, p_prims)
        )

    # Vectorized sampling of per-env D6 mount geometry, compliance, planet peg drag, and friction buckets
    ecc_xy = rng.uniform(-ecc_xy_m, ecc_xy_m, size=(num_envs, 2))
    ecc_z = rng.uniform(-ecc_z_m, ecc_z_m, size=(num_envs,))
    tilt_xy = rng.uniform(-ecc_tilt_rad, ecc_tilt_rad, size=(num_envs, 2))
    c_scale = rng.uniform(compliance_scale_range[0], compliance_scale_range[1], size=(num_envs, 1))
    sqrt_c = np.sqrt(c_scale)
    planet_peg_damping = rng.uniform(planet_peg_damping_range[0], planet_peg_damping_range[1], size=num_envs)

    local_pos0, local_quat0 = _compute_d6_local_frames(ecc_xy, ecc_z, tilt_xy)
    k_lin = (np.asarray(D6_MOUNT_LIN_STIFFNESS_N_M) * c_scale).astype(np.float32)
    d_lin = (np.asarray(D6_MOUNT_LIN_DAMPING_NS_M) * sqrt_c).astype(np.float32)
    k_rot = (np.asarray(D6_MOUNT_ROT_STIFFNESS_NM_RAD) * c_scale).astype(np.float32)
    d_rot = (np.asarray(D6_MOUNT_ROT_DAMPING_NMS_RAD) * sqrt_c).astype(np.float32)
    tooth_buckets = rng.integers(0, num_friction_buckets, size=num_envs)
    table_buckets = rng.integers(0, num_friction_buckets, size=num_envs)

    lin_axes = ("transX", "transY", "transZ")
    rot_axes = ("rotX", "rotY", "rotZ")
    rot_lim_deg = [float(v * _RAD_TO_DEG) for v in D6_MOUNT_ROT_LIMIT_RAD]
    ident_q = Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0))

    for eid, sz, robot_root, wrist_path, sun_path, c_path, p_paths, sun_prim, c_prim, p_prims in env_work:
        spec = GEAR_KITS[sz]
        lp0, lq0 = local_pos0[eid], local_quat0[eid]

        # 1. 6-DoF compliant D6 UsdPhysics.Joint (wrist_3_link -> Gear_<size>_Sun)
        env_prefix = robot_root.rsplit("/Robot", 1)[0]
        joint = UsdPhysics.Joint.Define(stage, f"{env_prefix}/SunGearCompliantMount")
        jprim = joint.GetPrim()
        joint.CreateBody0Rel().SetTargets([Sdf.Path(wrist_path)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(sun_path)])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(lp0[0]), float(lp0[1]), float(lp0[2])))
        joint.CreateLocalRot0Attr().Set(
            Gf.Quatf(float(lq0[3]), Gf.Vec3f(float(lq0[0]), float(lq0[1]), float(lq0[2])))
        )
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, float(spec.gear_half_height_m)))
        joint.CreateLocalRot1Attr().Set(ident_q)
        joint.CreateCollisionEnabledAttr().Set(False)
        joint.CreateBreakForceAttr().Set(1.0e6)
        joint.CreateBreakTorqueAttr().Set(1.0e6)
        PhysxSchema.PhysxJointAPI.Apply(jprim)

        for idx, axis in enumerate(lin_axes):
            lim = UsdPhysics.LimitAPI.Apply(jprim, axis)
            lim.CreateLowAttr().Set(-float(D6_MOUNT_LIN_LIMIT_M[idx]))
            lim.CreateHighAttr().Set(float(D6_MOUNT_LIN_LIMIT_M[idx]))
            drv = UsdPhysics.DriveAPI.Apply(jprim, axis)
            drv.CreateTypeAttr().Set("force")
            drv.CreateStiffnessAttr().Set(float(k_lin[eid, idx]))
            drv.CreateDampingAttr().Set(float(d_lin[eid, idx]))
            drv.CreateTargetPositionAttr().Set(0.0)
            drv.CreateTargetVelocityAttr().Set(0.0)

        for idx, axis in enumerate(rot_axes):
            # USD LimitAPI & DriveAPI rotational units are DEGREES (Nm/deg, Nm*s/deg)
            lim = UsdPhysics.LimitAPI.Apply(jprim, axis)
            lim.CreateLowAttr().Set(-rot_lim_deg[idx])
            lim.CreateHighAttr().Set(rot_lim_deg[idx])
            drv = UsdPhysics.DriveAPI.Apply(jprim, axis)
            drv.CreateTypeAttr().Set("force")
            drv.CreateStiffnessAttr().Set(float(k_rot[eid, idx] * _DEG_TO_RAD))
            drv.CreateDampingAttr().Set(float(d_rot[eid, idx] * _DEG_TO_RAD))
            drv.CreateTargetPositionAttr().Set(0.0)
            drv.CreateTargetVelocityAttr().Set(0.0)

        # 2. Replace 4 expensive planet-on-carrier-peg SDF contacts with damped Z-RevoluteJoints + collision filter
        #    (stiffness=0 allows any tooth phase; angular damping models snug 3D-printed peg rotational friction)
        peg_damp_deg = float(planet_peg_damping[eid] * _DEG_TO_RAD)
        for k, (px, py) in enumerate(spec.peg_local_xy):
            pjoint = UsdPhysics.RevoluteJoint.Define(stage, f"{env_prefix}/PlanetPegJoint_{k}")
            pjprim = pjoint.GetPrim()
            pjoint.CreateAxisAttr().Set("Z")
            pjoint.CreateBody0Rel().SetTargets([Sdf.Path(c_path)])
            pjoint.CreateBody1Rel().SetTargets([Sdf.Path(p_paths[k])])
            pjoint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(px), float(py), float(spec.planet_seat_z_m)))
            pjoint.CreateLocalRot0Attr().Set(ident_q)
            pjoint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            pjoint.CreateLocalRot1Attr().Set(ident_q)
            pjoint.CreateCollisionEnabledAttr().Set(False)
            pjoint.CreateBreakForceAttr().Set(1.0e6)
            pjoint.CreateBreakTorqueAttr().Set(1.0e6)
            PhysxSchema.PhysxJointAPI.Apply(pjprim)
            pdrv = UsdPhysics.DriveAPI.Apply(pjprim, "angular")
            pdrv.CreateTypeAttr().Set("force")
            pdrv.CreateStiffnessAttr().Set(0.0)
            pdrv.CreateDampingAttr().Set(peg_damp_deg)
            pdrv.CreateTargetVelocityAttr().Set(0.0)

        # 3. Bind shared tooth & carrier table friction materials (collision filters authored in mode="prestartup")
        t_mat = tooth_mats[int(tooth_buckets[eid])]
        c_mat = table_mats[int(table_buckets[eid])]
        UsdShade.MaterialBindingAPI.Apply(sun_prim).Bind(t_mat, UsdShade.Tokens.strongerThanDescendants, "physics")
        for p_prim in p_prims:
            UsdShade.MaterialBindingAPI.Apply(p_prim).Bind(
                t_mat, UsdShade.Tokens.strongerThanDescendants, "physics"
            )
        UsdShade.MaterialBindingAPI.Apply(c_prim).Bind(c_mat, UsdShade.Tokens.strongerThanDescendants, "physics")

    # Push sampled D6 parameters directly onto GPU runtime state
    state.mount_local_pos0.copy_(torch.as_tensor(local_pos0, device=state.device))
    state.mount_local_quat0_xyzw.copy_(torch.as_tensor(local_quat0, device=state.device))
    state.k_lin.copy_(torch.as_tensor(k_lin, device=state.device))
    state.d_lin.copy_(torch.as_tensor(d_lin, device=state.device))
    state.k_rot.copy_(torch.as_tensor(k_rot, device=state.device))
    state.d_rot.copy_(torch.as_tensor(d_rot, device=state.device))
    print(
        f"[INFO] SunGear D6 startup: {num_envs} envs authored in {time.perf_counter() - t0:.2f}s "
        f"(PhysX patch_cap={patch_cap}, contact_cap={contact_cap})"
    )
