# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compliant rim-pinch D6 mount, 5-joint pre-meshed base assembly, and GPU state for ring-gear insertion."""

from __future__ import annotations

import dataclasses
import math
import time
from typing import TYPE_CHECKING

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
    RING_D6_MOUNT_ROT_DAMPING_NMS_RAD,
    RING_D6_MOUNT_ROT_LIMIT_RAD,
    RING_D6_MOUNT_ROT_STIFFNESS_NM_RAD,
    ROBOTIQ_FINGER_LINK_NAMES,
    TOP_DOWN_WRIST_QUAT_XYZW,
    WRIST_TO_TCP_Z_M,
)

from .d6_mount import (
    _DEG_TO_RAD,
    _GRAVITY_M_S2,
    _RAD_TO_DEG,
    _compute_d6_local_frames,
    _define_friction_buckets,
    _env_idx_from_path,
    axis_angle_from_quat_xyzw,
    quat_apply_xyzw,
    quat_conj_xyzw,
    quat_mul_xyzw,
    yaw_from_quat_xyzw,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObjectCollection
    from isaaclab.envs import ManagerBasedEnv


@dataclasses.dataclass
class RingKitBinding:
    """Mapping between one per-size ``RigidObjectCollection`` (carrier + 4 planets + sun + ring) and global env IDs."""

    size: GearSize
    collection: RigidObjectCollection
    carrier_idx: int
    planet_idxs: tuple[int, ...]
    planet_idxs_t: torch.Tensor  # (4,) long
    sun_idx: int
    ring_idx: int
    global_env_ids: torch.Tensor  # (M,) long
    env_to_local: torch.Tensor  # (N,) long, -1 where kit is absent


class RingGearRuntimeState:
    """Centralized GPU tensor cache for ring-gear insertion (shared across action, obs, rewards, terminations)."""

    def __init__(
        self,
        env: ManagerBasedEnv,
        robot: Articulation,
        eef_body_idx: int,
        kit_bindings: list[RingKitBinding],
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
        self.sun_teeth = torch.tensor([float(s.sun_teeth) for s in specs], device=dev, dtype=torch.float32)
        self.ring_teeth = torch.tensor([float(s.ring_teeth) for s in specs], device=dev, dtype=torch.float32)
        self.ring_tooth_pitch_rad = torch.tensor(
            [s.ring_tooth_pitch_rad for s in specs], device=dev, dtype=torch.float32
        )
        self.sun_tip_phase_rad = torch.tensor([s.sun_tip_phase_rad for s in specs], device=dev, dtype=torch.float32)
        self.ring_tip_phase_rad = torch.tensor([s.ring_tip_phase_rad for s in specs], device=dev, dtype=torch.float32)
        self.ring_grasp_radius = torch.tensor([s.ring_grasp_radius_m for s in specs], device=dev, dtype=torch.float32)
        self.ring_gravity_z = torch.tensor(
            [s.mass_ring_kg * _GRAVITY_M_S2 for s in specs], device=dev, dtype=torch.float32
        )

        # Per-env D6 rim-pinch mount parameters (overwritten in-place by startup event)
        nom_pos0, nom_quat0 = _compute_d6_local_frames(np.zeros((1, 2)), np.zeros(1), np.zeros((1, 2)))
        self.mount_local_pos0 = torch.tensor(nom_pos0, device=dev).repeat(n, 1)
        self.mount_local_quat0_xyzw = torch.tensor(nom_quat0, device=dev).repeat(n, 1)
        # Rim pinch point in ring local frame: (r_grasp * cos(jaw_angle), r_grasp * sin(jaw_angle), gear_half_height)
        self.jaw_angle_frame0: float = 0.0
        self.ring_grasp_local1 = torch.zeros((n, 3), device=dev, dtype=torch.float32)
        self.ring_grasp_local1[:, 0] = self.ring_grasp_radius
        self.ring_grasp_local1[:, 2] = self.gear_half_height
        self.inner_finger_offset_local = torch.tensor((-0.008, 0.0, 0.0), device=dev, dtype=torch.float32)

        self.k_lin = torch.tensor(D6_MOUNT_LIN_STIFFNESS_N_M, device=dev).unsqueeze(0).repeat(n, 1)
        self.d_lin = torch.tensor(D6_MOUNT_LIN_DAMPING_NS_M, device=dev).unsqueeze(0).repeat(n, 1)
        self.k_rot = torch.tensor(RING_D6_MOUNT_ROT_STIFFNESS_NM_RAD, device=dev).unsqueeze(0).repeat(n, 1)
        self.d_rot = torch.tensor(RING_D6_MOUNT_ROT_DAMPING_NMS_RAD, device=dev).unsqueeze(0).repeat(n, 1)

        # Per-episode reset anchors & virtual wrench DR
        self.p_goal_est_w = torch.zeros((n, 3), device=dev)
        self.p_carrier_init_w = torch.zeros((n, 3), device=dev)
        self.yaw_carrier_init = torch.zeros(n, device=dev)
        self.ring_yaw_init = torch.zeros(n, device=dev)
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
        # Ring center estimated purely from wrist TCP + known rim grasp vector (real-robot observable)
        self.ring_center_from_tcp_w = torch.zeros((n, 3), device=dev)

        self.carrier_pos_w = torch.zeros((n, 3), device=dev)
        self.carrier_quat_w = torch.zeros((n, 4), device=dev)
        self.carrier_quat_w[:, 3] = 1.0
        self.carrier_yaw_now = torch.zeros(n, device=dev)

        self.planets_pos_w = torch.zeros((n, 4, 3), device=dev)
        self.planets_quat_w = torch.zeros((n, 4, 4), device=dev)
        self.planets_quat_w[:, :, 3] = 1.0

        self.ring_pos_w = torch.zeros((n, 3), device=dev)
        self.ring_quat_w = torch.zeros((n, 4), device=dev)
        self.ring_quat_w[:, 3] = 1.0
        self.ring_lin_vel_w = torch.zeros((n, 3), device=dev)
        self.ring_ang_vel_w = torch.zeros((n, 3), device=dev)
        self.ring_yaw_now = torch.zeros(n, device=dev)

        self.wrench_true_w = torch.zeros((n, 6), device=dev)
        self.wrench_ema_w = torch.zeros((n, 6), device=dev)

        # Precomputed per-step derived tensors
        self.xy_err_m = torch.zeros(n, device=dev)
        self.depth_frac = torch.zeros(n, device=dev)
        self.slide_m = torch.zeros(n, device=dev)
        self.carrier_yaw_drift = torch.zeros(n, device=dev)
        self.ring_tilt_xy = torch.zeros((n, 2), device=dev)
        self.finger_planet_dist_m = torch.zeros((n, 4), device=dev)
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
        self.episode_carrier_slipped = torch.zeros(n, device=dev, dtype=torch.bool)
        self.episode_force_aborted = torch.zeros(n, device=dev, dtype=torch.bool)
        self.episode_peak_force_n = torch.zeros(n, device=dev)
        self.episode_peak_lat_force_n = torch.zeros(n, device=dev)
        self.episode_peak_axial_force_n = torch.zeros(n, device=dev)
        self.episode_max_depth_frac = torch.zeros(n, device=dev)
        self.episode_max_carrier_slide_m = torch.zeros(n, device=dev)
        self.episode_max_carrier_yaw_rad = torch.zeros(n, device=dev)
        self.episode_force_clamp_steps = torch.zeros(n, device=dev)
        self.episode_steps_taken = torch.zeros(n, device=dev)

        # Curriculum (1.5 mm -> 6.0 mm) & rolling telemetry
        self.curriculum_xy_radius_m: float = 0.0015
        self.rolling_success_ema: float = 0.0
        self.rolling_success_by_size: dict[GearSize, float] = {s: 0.0 for s in GEAR_SIZES}
        self.completed_episodes_count: int = 0
        self.completed_by_size: dict[GearSize, int] = {s: 0 for s in GEAR_SIZES}
        self.last_curriculum_episode_count: int = 0

        self._last_refresh_step: int = -1
        self._last_substep_step: int = -1

    def _gather_eef_and_ring(self) -> None:
        rdata = self.robot.data
        self.eef_pos_w = rdata.body_pos_w.torch[:, self.eef_body_idx]
        self.eef_quat_w = rdata.body_quat_w.torch[:, self.eef_body_idx]
        self.eef_lin_vel_w = rdata.body_lin_vel_w.torch[:, self.eef_body_idx]
        self.eef_ang_vel_w = rdata.body_ang_vel_w.torch[:, self.eef_body_idx]

        for b in self.kit_bindings:
            cdata = b.collection.data
            g = b.global_env_ids
            self.ring_pos_w[g] = cdata.body_pos_w.torch[:, b.ring_idx]
            self.ring_quat_w[g] = cdata.body_quat_w.torch[:, b.ring_idx]
            self.ring_lin_vel_w[g] = cdata.body_lin_vel_w.torch[:, b.ring_idx]
            self.ring_ang_vel_w[g] = cdata.body_ang_vel_w.torch[:, b.ring_idx]

    def _gather_all_bodies(self) -> None:
        self._gather_eef_and_ring()

        tcp_offset_w = quat_apply_xyzw(self.eef_quat_w, self._wrist_to_tcp_batch)
        self.tcp_pos_w = self.eef_pos_w + tcp_offset_w
        self.tcp_lin_vel_w = self.eef_lin_vel_w + torch.linalg.cross(self.eef_ang_vel_w, tcp_offset_w, dim=-1)
        self.tcp_ang_vel_w = self.eef_ang_vel_w

        q_mount_w = quat_mul_xyzw(self.eef_quat_w, self.mount_local_quat0_xyzw)
        self.wrist_yaw_now = yaw_from_quat_xyzw(q_mount_w)
        # Ring bottom center estimated purely from TCP + rim grasp vector (real-robot observable)
        self.ring_center_from_tcp_w = self.tcp_pos_w - quat_apply_xyzw(q_mount_w, self.ring_grasp_local1)
        self.ring_yaw_now = yaw_from_quat_xyzw(self.ring_quat_w)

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
        """Analytical tared 6D D6 spring-damper wrench at the rim pinch point in world frame."""
        r0_w = quat_apply_xyzw(self.eef_quat_w, self.mount_local_pos0)
        p0_w = self.eef_pos_w + r0_w
        q0_w = quat_mul_xyzw(self.eef_quat_w, self.mount_local_quat0_xyzw)
        q0_w = q0_w / torch.linalg.norm(q0_w, dim=-1, keepdim=True).clamp(min=1.0e-8)
        v0_w = self.eef_lin_vel_w + torch.linalg.cross(self.eef_ang_vel_w, r0_w, dim=-1)

        r1_w = quat_apply_xyzw(self.ring_quat_w, self.ring_grasp_local1)
        p1_w = self.ring_pos_w + r1_w
        v1_w = self.ring_lin_vel_w + torch.linalg.cross(self.ring_ang_vel_w, r1_w, dim=-1)

        q0_inv = quat_conj_xyzw(q0_w)
        dp_0 = quat_apply_xyzw(q0_inv, p1_w - p0_w)
        dv_0 = quat_apply_xyzw(q0_inv, v1_w - v0_w)
        dtheta_0 = axis_angle_from_quat_xyzw(quat_mul_xyzw(q0_inv, self.ring_quat_w))
        dw_0 = quat_apply_xyzw(q0_inv, self.ring_ang_vel_w - self.eef_ang_vel_w)

        f_w = quat_apply_xyzw(q0_w, self.k_lin * dp_0 + self.d_lin * dv_0)
        t_w = quat_apply_xyzw(q0_w, self.k_rot * dtheta_0 + self.d_rot * dw_0)
        # Tare out static gravity weight & cantilever torque of the ring gear in free air
        f_w[:, 2] += self.ring_gravity_z
        # Gravity at ring center (offset -r1_w from pinch point) creates torque (-r1_w) x (0, 0, -m*g) on the wrist
        g_vec = torch.zeros_like(f_w)
        g_vec[:, 2] = -self.ring_gravity_z
        t_grav = torch.linalg.cross(-r1_w, g_vec, dim=-1)
        t_w = t_w - t_grav
        self.wrench_true_w = torch.cat((f_w, t_w), dim=-1)

    def _update_derived(self) -> None:
        self.xy_err_m = torch.linalg.norm(self.ring_pos_w[:, :2] - self.carrier_pos_w[:, :2], dim=-1)
        z_planet_top_w = self.carrier_pos_w[:, 2] + self.planet_top_z
        self.depth_frac = ((z_planet_top_w - self.ring_pos_w[:, 2]) / self.gear_height).clamp(0.0, 1.0)

        self.slide_m = torch.linalg.norm(self.carrier_pos_w[:, :2] - self.p_carrier_init_w[:, :2], dim=-1)
        diff = self.carrier_yaw_now - self.yaw_carrier_init
        self.carrier_yaw_drift = torch.atan2(torch.sin(diff), torch.cos(diff))

        rx, ry, rz, rw = self.ring_quat_w.unbind(-1)
        self.ring_tilt_xy = torch.stack((2.0 * (rx * rz + rw * ry), 2.0 * (ry * rz - rw * rx)), dim=-1)

        # Horizontal distance from inner pink fingertip to each of the 4 planets
        q_mount_w = quat_mul_xyzw(self.eef_quat_w, self.mount_local_quat0_xyzw)
        p_inner_w = self.tcp_pos_w + quat_apply_xyzw(q_mount_w, self.inner_finger_offset_local.expand(self.num_envs, 3))
        self.finger_planet_dist_m = torch.linalg.norm(
            p_inner_w[:, None, :2] - self.planets_pos_w[:, :, :2], dim=-1
        )

        f_true = self.wrench_true_w[:, :3]
        self.peak_force_n = torch.maximum(torch.linalg.norm(f_true, dim=-1), self.substep_peak_force_n)
        self.peak_lat_force_n = torch.maximum(torch.linalg.norm(f_true[:, :2], dim=-1), self.substep_peak_lat_force_n)
        self.peak_axial_force_n = torch.maximum(torch.abs(f_true[:, 2]), self.substep_peak_axial_force_n)

    def record_substep(self, common_step_counter: int) -> None:
        if common_step_counter != self._last_substep_step:
            self.substep_peak_force_n.zero_()
            self.substep_peak_lat_force_n.zero_()
            self.substep_peak_axial_force_n.zero_()
            self._last_substep_step = common_step_counter

        self._gather_eef_and_ring()
        self._compute_wrench()
        f_true = self.wrench_true_w[:, :3]
        self.substep_peak_force_n = torch.maximum(self.substep_peak_force_n, torch.linalg.norm(f_true, dim=-1))
        self.substep_peak_lat_force_n = torch.maximum(
            self.substep_peak_lat_force_n, torch.linalg.norm(f_true[:, :2], dim=-1)
        )
        self.substep_peak_axial_force_n = torch.maximum(self.substep_peak_axial_force_n, torch.abs(f_true[:, 2]))

    def refresh(self, env: ManagerBasedEnv) -> None:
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
            self.episode_max_carrier_yaw_rad = torch.maximum(
                self.episode_max_carrier_yaw_rad, torch.abs(self.carrier_yaw_drift)
            )

            z_err = torch.abs(self.ring_pos_w[:, 2] - (self.carrier_pos_w[:, 2] + self.plate_thickness))
            ring_speed = torch.linalg.norm(self.ring_lin_vel_w, dim=-1)
            is_seated = (
                (z_err < 0.0008)
                & (self.xy_err_m < 0.0012)
                & (self.peak_force_n < 12.0)
                & (torch.abs(self.carrier_yaw_drift) <= math.radians(10.0))
                & (self.slide_m < 0.012)
                & (ring_speed < 0.025)
            )
            self.seated_hold_steps = torch.where(
                is_seated, self.seated_hold_steps + 1, torch.zeros_like(self.seated_hold_steps)
            )
            self.episode_succeeded |= self.seated_hold_steps >= 5
            self.episode_force_clamp_steps += self.force_clamped_step.float()
            self.episode_steps_taken += 1.0

        self._last_refresh_step = step_now

    def sync_after_reset(self, env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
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
        self.episode_carrier_slipped[env_ids] = False
        self.episode_force_aborted[env_ids] = False
        self.episode_peak_force_n[env_ids] = 0.0
        self.episode_peak_lat_force_n[env_ids] = 0.0
        self.episode_peak_axial_force_n[env_ids] = 0.0
        self.episode_max_depth_frac[env_ids] = 0.0
        self.episode_max_carrier_slide_m[env_ids] = 0.0
        self.episode_max_carrier_yaw_rad[env_ids] = 0.0
        self.episode_force_clamp_steps[env_ids] = 0.0
        self.episode_steps_taken[env_ids] = 0.0

        self._gather_all_bodies()
        self._compute_wrench()
        self._update_derived()
        self._last_refresh_step = env.common_step_counter

    def ring_planet_tooth_phase_errors_rad(self) -> torch.Tensor:
        """Exact signed ring yaw error [rad] to nearest meshing valley on each of the 4 planets."""
        peg_angles = self.carrier_yaw_now.unsqueeze(-1) + self.peg_angles_offset
        planet_yaws = yaw_from_quat_xyzw(self.planets_quat_w)
        z_r = self.ring_teeth.unsqueeze(-1)
        z_p = self.sun_teeth.unsqueeze(-1)
        phi_r = self.ring_tip_phase_rad.unsqueeze(-1)
        phi_s = self.sun_tip_phase_rad.unsqueeze(-1)
        ring_yaw = self.ring_yaw_now.unsqueeze(-1)
        # Internal mesh: z_R*(yaw_R + phi_R - alpha_k) - z_P*(yaw_P + phi_S - alpha_k) == pi (mod 2pi)
        phase_diff = z_r * (ring_yaw + phi_r - peg_angles) - z_p * (planet_yaws + phi_s - peg_angles) - math.pi
        wrapped = torch.remainder(phase_diff + math.pi, 2.0 * math.pi) - math.pi
        return wrapped / z_r

    def harvest_completed_episodes(self, env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
        """Log batch metrics for completed ring-insertion episodes (idempotent, 1 GPU->CPU sync)."""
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

        packed = torch.cat(
            (
                torch.stack(
                    (
                        succ.mean(),
                        self.episode_max_depth_frac[done_ids].mean(),
                        self.xy_err_m[done_ids].mean() * 1000.0,
                        self.episode_max_carrier_slide_m[done_ids].mean() * 1000.0,
                        self.episode_max_carrier_yaw_rad[done_ids].mean() * _RAD_TO_DEG,
                        self.episode_peak_force_n[done_ids].mean(),
                        self.episode_peak_lat_force_n[done_ids].mean(),
                        self.episode_peak_axial_force_n[done_ids].mean(),
                        (self.episode_force_clamp_steps[done_ids] / done_steps).mean(),
                        self.episode_carrier_slipped[done_ids].float().mean(),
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
            "Metrics/carrier_yaw_drift_deg",
            "Metrics/peak_force_N",
            "Metrics/peak_lateral_force_N",
            "Metrics/peak_axial_force_N",
            "Metrics/force_ceiling_rate",
            "Metrics/carrier_excess_slip_rate",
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


def _detect_jaw_axis_in_frame0(stage, wrist_path: str, robot_root: str) -> tuple[float, float, float, float]:
    """Measure the exact Robotiq 2F-140 prong-to-prong closing axis ``(ux, uy, angle_rad, sep_m)`` in Frame0.

    Uses the actual ``PinkFingertip`` mesh extent centers (never the finger link origins, which can be
    coincident or rotated relative to the pads) so the two pink prongs always straddle the ring rim radially.
    """
    from pxr import Gf, UsdGeom

    xcache = UsdGeom.XformCache()
    w_prim = stage.GetPrimAtPath(wrist_path)
    l_tip = stage.GetPrimAtPath(f"{robot_root}/ee_link/left_inner_finger/PinkFingertip")
    r_tip = stage.GetPrimAtPath(f"{robot_root}/ee_link/right_inner_finger/PinkFingertip")
    if not (w_prim.IsValid() and l_tip.IsValid() and r_tip.IsValid()):
        return 0.0, 1.0, 0.5 * math.pi, 0.0

    def _tip_world_center(tip_prim) -> Gf.Vec3d:
        ext = UsdGeom.Mesh(tip_prim).GetExtentAttr().Get()
        c_local = Gf.Vec3d(0.5 * (ext[0] + ext[1])) if ext and len(ext) == 2 else Gf.Vec3d(0.0, 0.0, 0.0)
        return xcache.GetLocalToWorldTransform(tip_prim).Transform(c_local)

    m_w = xcache.GetLocalToWorldTransform(w_prim)
    p_l = _tip_world_center(l_tip)
    p_r = _tip_world_center(r_tip)
    sep_m = float((p_l - p_r).GetLength())
    d_w3 = m_w.GetInverse().TransformDir(p_l - p_r)
    # Frame0 = R_top_down^T @ d_w3 = (d_w3.y, d_w3.x, -d_w3.z)
    ux, uy = float(d_w3[1]), float(d_w3[0])
    norm = math.hypot(ux, uy)
    if norm < 1.0e-6:
        return 0.0, 1.0, 0.5 * math.pi, sep_m
    ux /= norm
    uy /= norm
    return ux, uy, math.atan2(uy, ux), sep_m


def _author_damped_revolute_z(
    stage,
    joint_path: str,
    body0_path: str,
    body1_path: str,
    local_pos0: tuple[float, float, float],
    damping_deg: float,
) -> None:
    """Author a zero-stiffness damped Z-RevoluteJoint (carrier -> planet/sun) with collision disabled."""
    from pxr import Gf, PhysxSchema, Sdf, UsdPhysics

    ident_q = Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0))
    j = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
    jprim = j.GetPrim()
    j.CreateAxisAttr().Set("Z")
    j.CreateBody0Rel().SetTargets([Sdf.Path(body0_path)])
    j.CreateBody1Rel().SetTargets([Sdf.Path(body1_path)])
    j.CreateLocalPos0Attr().Set(Gf.Vec3f(*local_pos0))
    j.CreateLocalRot0Attr().Set(ident_q)
    j.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateLocalRot1Attr().Set(ident_q)
    j.CreateCollisionEnabledAttr().Set(False)
    j.CreateBreakForceAttr().Set(1.0e6)
    j.CreateBreakTorqueAttr().Set(1.0e6)
    PhysxSchema.PhysxJointAPI.Apply(jprim)
    drv = UsdPhysics.DriveAPI.Apply(jprim, "angular")
    drv.CreateTypeAttr().Set("force")
    drv.CreateStiffnessAttr().Set(0.0)
    drv.CreateDampingAttr().Set(float(damping_deg))
    drv.CreateTargetVelocityAttr().Set(0.0)


def prestartup_ring_collision_filters(env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> None:
    """Pre-startup USD collision filters (must run BEFORE sim.reset() so PhysX compiles them)."""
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
            ring_p = stage.GetPrimAtPath(f"{ep}/Gear_{sz}_Ring")
            if not ring_p.IsValid():
                continue
            ring_m = stage.GetPrimAtPath(f"{ep}/Gear_{sz}_Ring/mesh")
            UsdPhysics.FilteredPairsAPI.Apply(ring_p).CreateFilteredPairsRel().SetTargets(robot_targets)
            if ring_m.IsValid():
                UsdPhysics.FilteredPairsAPI.Apply(ring_m).CreateFilteredPairsRel().SetTargets(robot_targets)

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
        f"[INFO] RingGear prestartup filters: {env.num_envs} envs ({len(robot_rel_paths)} robot prims) "
        f"in {time.perf_counter() - t0:.2f}s"
    )


def setup_ring_gear_d6_mount_and_friction(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    *,
    ecc_xy_m: float = D6_GRASP_ECC_XY_M,
    ecc_z_m: float = D6_GRASP_ECC_Z_M,
    ecc_tilt_rad: float = D6_GRASP_ECC_TILT_RAD,
    compliance_scale_range: tuple[float, float] = (0.80, 1.40),
    tooth_mu_range: tuple[float, float] = (0.15, 0.35),
    table_mu_range: tuple[float, float] = (0.30, 0.65),
    planet_peg_damping_range: tuple[float, float] = (0.015, 0.060),
    jaw_angle_offset_rad: float = 0.0,
    num_friction_buckets: int = 8,
    seed: int = 43,
) -> None:
    """Startup event authoring rim-pinch D6 mounts, 5 base RevoluteJoints, collision filters, and friction DR."""
    from pxr import Gf, PhysxSchema, Sdf, UsdPhysics, UsdShade

    t0 = time.perf_counter()
    state: RingGearRuntimeState = env.ring_gear_state
    stage = sim_utils.get_current_stage()
    num_envs = state.num_envs
    rng = np.random.default_rng(seed)

    # Collect per-env prim paths once across active kits
    env_ring_paths: dict[int, str] = {}
    env_sun_paths: dict[int, str] = {}
    env_carrier_paths: dict[int, str] = {}
    env_planet_paths: dict[int, list[str]] = {i: [] for i in range(num_envs)}
    for b in state.kit_bindings:
        sz = b.size
        objs = b.collection.cfg.rigid_objects
        for p in sim_utils.find_matching_prim_paths(objs[f"gear_{sz}_ring"].prim_path):
            env_ring_paths[_env_idx_from_path(p)] = p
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
    if len(env_robot_roots) != num_envs or len(env_ring_paths) != num_envs or len(env_carrier_paths) != num_envs:
        raise RuntimeError(
            f"Prim count mismatch for num_envs={num_envs}: "
            f"robots={len(env_robot_roots)}, rings={len(env_ring_paths)}, carriers={len(env_carrier_paths)}"
        )

    # Resolve wrist_3_link, Robotiq finger relative paths, and jaw-closing axis ONCE on env 0
    root0 = env_robot_roots[0]
    if stage.GetPrimAtPath(f"{root0}/wrist_3_link").IsValid():
        wrist_rel = "wrist_3_link"
    else:
        cands = sim_utils.find_matching_prim_paths(f"{root0}/.*/wrist_3_link")
        if len(cands) != 1:
            raise RuntimeError(f"Expected 1 wrist_3_link under {root0}, found {cands}")
        wrist_rel = cands[0][len(root0) + 1 :]

    ux, uy, jaw_angle, sep_m = _detect_jaw_axis_in_frame0(stage, f"{root0}/{wrist_rel}", root0)
    jaw_angle = jaw_angle + float(jaw_angle_offset_rad)
    ux, uy = math.cos(jaw_angle), math.sin(jaw_angle)
    state.jaw_angle_frame0 = jaw_angle
    state.inner_finger_offset_local = torch.tensor((-0.008 * ux, -0.008 * uy, 0.0), device=state.device)

    finger_rels: list[str] = []
    for fname in ROBOTIQ_FINGER_LINK_NAMES:
        for rel in (f"ee_link/{fname}", fname):
            if stage.GetPrimAtPath(f"{root0}/{rel}").IsValid():
                finger_rels.append(rel)
                break

    tooth_mats = _define_friction_buckets(
        stage, "/World/ForgisRingPhysMats/ToothMu", tooth_mu_range, num_friction_buckets
    )
    table_mats = _define_friction_buckets(
        stage, "/World/ForgisRingPhysMats/TableMu", table_mu_range, num_friction_buckets
    )

    # Vectorized per-env sampling
    ecc_xy = rng.uniform(-ecc_xy_m, ecc_xy_m, size=(num_envs, 2))
    ecc_z = rng.uniform(-ecc_z_m, ecc_z_m, size=(num_envs,))
    tilt_xy = rng.uniform(-ecc_tilt_rad, ecc_tilt_rad, size=(num_envs, 2))
    c_scale = rng.uniform(compliance_scale_range[0], compliance_scale_range[1], size=(num_envs, 1))
    sqrt_c = np.sqrt(c_scale)
    peg_damp = rng.uniform(planet_peg_damping_range[0], planet_peg_damping_range[1], size=num_envs)

    local_pos0, local_quat0 = _compute_d6_local_frames(ecc_xy, ecc_z, tilt_xy)
    k_lin = (np.asarray(D6_MOUNT_LIN_STIFFNESS_N_M) * c_scale).astype(np.float32)
    d_lin = (np.asarray(D6_MOUNT_LIN_DAMPING_NS_M) * sqrt_c).astype(np.float32)
    k_rot = (np.asarray(RING_D6_MOUNT_ROT_STIFFNESS_NM_RAD) * c_scale).astype(np.float32)
    d_rot = (np.asarray(RING_D6_MOUNT_ROT_DAMPING_NMS_RAD) * sqrt_c).astype(np.float32)
    tooth_buckets = rng.integers(0, num_friction_buckets, size=num_envs)
    table_buckets = rng.integers(0, num_friction_buckets, size=num_envs)

    ring_grasp_local1 = np.zeros((num_envs, 3), dtype=np.float32)
    lin_axes = ("transX", "transY", "transZ")
    rot_axes = ("rotX", "rotY", "rotZ")
    rot_lim_deg = [float(v * _RAD_TO_DEG) for v in RING_D6_MOUNT_ROT_LIMIT_RAD]
    ident_q = Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0))

    for eid in range(num_envs):
        spec = GEAR_KITS[state.active_sizes[eid]]
        robot_root = env_robot_roots[eid]
        wrist_path = f"{robot_root}/{wrist_rel}"
        ring_path = env_ring_paths[eid]
        sun_path = env_sun_paths[eid]
        c_path = env_carrier_paths[eid]
        p_paths = env_planet_paths[eid]
        env_prefix = robot_root.rsplit("/Robot", 1)[0]

        r_g = spec.ring_grasp_radius_m
        gx, gy, gz = r_g * ux, r_g * uy, spec.gear_half_height_m
        ring_grasp_local1[eid] = (gx, gy, gz)
        lp0, lq0 = local_pos0[eid], local_quat0[eid]

        # 1. Rim-pinch 6-DoF compliant D6 joint (wrist_3_link -> Gear_<size>_Ring)
        joint = UsdPhysics.Joint.Define(stage, f"{env_prefix}/RingGearCompliantMount")
        jprim = joint.GetPrim()
        joint.CreateBody0Rel().SetTargets([Sdf.Path(wrist_path)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(ring_path)])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(lp0[0]), float(lp0[1]), float(lp0[2])))
        joint.CreateLocalRot0Attr().Set(
            Gf.Quatf(float(lq0[3]), Gf.Vec3f(float(lq0[0]), float(lq0[1]), float(lq0[2])))
        )
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(float(gx), float(gy), float(gz)))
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
            lim = UsdPhysics.LimitAPI.Apply(jprim, axis)
            lim.CreateLowAttr().Set(-rot_lim_deg[idx])
            lim.CreateHighAttr().Set(rot_lim_deg[idx])
            drv = UsdPhysics.DriveAPI.Apply(jprim, axis)
            drv.CreateTypeAttr().Set("force")
            drv.CreateStiffnessAttr().Set(float(k_rot[eid, idx] * _DEG_TO_RAD))
            drv.CreateDampingAttr().Set(float(d_rot[eid, idx] * _DEG_TO_RAD))
            drv.CreateTargetPositionAttr().Set(0.0)
            drv.CreateTargetVelocityAttr().Set(0.0)

        # 2. 5 damped Z-RevoluteJoints for the pre-assembled base (4 planets + sun on loose carrier)
        damp_deg = float(peg_damp[eid] * _DEG_TO_RAD)
        for k, (px, py) in enumerate(spec.peg_local_xy):
            _author_damped_revolute_z(
                stage, f"{env_prefix}/PlanetPegJoint_{k}", c_path, p_paths[k], (px, py, spec.planet_seat_z_m), damp_deg
            )
        _author_damped_revolute_z(
            stage, f"{env_prefix}/SunCenterJoint", c_path, sun_path, (0.0, 0.0, spec.plate_thickness_m), damp_deg
        )

        # 3. Bind shared friction buckets (collision filters already authored in mode="prestartup")
        c_prim = stage.GetPrimAtPath(c_path)
        ring_prim = stage.GetPrimAtPath(ring_path)
        sun_prim = stage.GetPrimAtPath(sun_path)
        p_prims = [stage.GetPrimAtPath(p) for p in p_paths]

        t_mat = tooth_mats[int(tooth_buckets[eid])]
        c_mat = table_mats[int(table_buckets[eid])]
        UsdShade.MaterialBindingAPI.Apply(ring_prim).Bind(t_mat, UsdShade.Tokens.strongerThanDescendants, "physics")
        UsdShade.MaterialBindingAPI.Apply(sun_prim).Bind(t_mat, UsdShade.Tokens.strongerThanDescendants, "physics")
        for p_prim in p_prims:
            UsdShade.MaterialBindingAPI.Apply(p_prim).Bind(t_mat, UsdShade.Tokens.strongerThanDescendants, "physics")
        UsdShade.MaterialBindingAPI.Apply(c_prim).Bind(c_mat, UsdShade.Tokens.strongerThanDescendants, "physics")

    # Push startup mount parameters onto GPU state
    state.mount_local_pos0.copy_(torch.as_tensor(local_pos0, device=state.device))
    state.mount_local_quat0_xyzw.copy_(torch.as_tensor(local_quat0, device=state.device))
    state.ring_grasp_local1.copy_(torch.as_tensor(ring_grasp_local1, device=state.device))
    state.k_lin.copy_(torch.as_tensor(k_lin, device=state.device))
    state.d_lin.copy_(torch.as_tensor(d_lin, device=state.device))
    state.k_rot.copy_(torch.as_tensor(k_rot, device=state.device))
    state.d_rot.copy_(torch.as_tensor(d_rot, device=state.device))
    print(
        f"[INFO] RingGear startup: {num_envs} envs authored in {time.perf_counter() - t0:.2f}s "
        f"(prong_sep={sep_m * 1000.0:.1f} mm, jaw_angle={math.degrees(jaw_angle):.1f} deg)"
    )
