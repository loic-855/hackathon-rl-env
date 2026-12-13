# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compliant 6-DoF D6 TCP-to-sun-gear mount, analytical virtual wrench, and shared GPU task state.

Key design points:
- Authoring one ``UsdPhysics.Joint`` + 6 ``DriveAPI`` / ``LimitAPI`` axes per environment ONCE at
  startup (``mode="startup"``) eliminates inner-bore convex-vs-SDF collisions and guarantees zero
  dropped gears while modeling the ~1-2 mm / ~1-2 deg passive compliance of the 3D-printed pink
  fingertips at 80 N outward expansion.
- Per-env grasp eccentricity/tilt and friction buckets are baked in once at startup so episode
  resets run purely in GPU PhysX tensors with zero CPU/USD stage mutations.
- Analytical 6-DoF spring-damper wrench is evaluated in PyTorch on GPU directly from wrist and sun
  rigid-body states, matching ``cell.state()["wrench"]`` conventions (+Fz upward on downward contact).
"""

from __future__ import annotations

import dataclasses
import math
import re
from typing import TYPE_CHECKING, Any

import numpy as np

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
    import torch

    from isaaclab.assets import Articulation, RigidObjectCollection
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg

_ENV_INDEX_RE = re.compile(r"/env_(\d+)/")
_GRAVITY_M_S2: float = 9.81
_RAD_TO_DEG: float = 180.0 / math.pi
_DEG_TO_RAD: float = math.pi / 180.0


# ---------------------------------------------------------------------------
# Pure-NumPy XYZW quaternion helpers (offline unit-testable without Isaac Sim)
# ---------------------------------------------------------------------------


def quat_mul_xyzw_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two XYZW quaternions (Hamilton product ``q1 * q2``)."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        axis=-1,
    )


def quat_conj_xyzw_np(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternion) in XYZW order."""
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., :3] = -out[..., :3]
    return out


def quat_apply_xyzw_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector ``v`` by unit XYZW quaternion ``q``."""
    qv = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def quat_from_euler_xy_np(roll: float, pitch: float) -> np.ndarray:
    """Small roll/pitch XYZW quaternion (yaw = 0)."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    q = np.array([sr * cp, cr * sp, -sr * sp, cr * cp], dtype=np.float64)
    return q / float(np.linalg.norm(q))


def compute_d6_mount_local_frame_xyzw(
    ecc_xy_m: tuple[float, float] = (0.0, 0.0),
    ecc_z_m: float = 0.0,
    tilt_xy_rad: tuple[float, float] = (0.0, 0.0),
    wrist_to_tcp_z_m: float = WRIST_TO_TCP_Z_M,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Compute ``(local_pos0, local_quat0_xyzw)`` on ``wrist_3_link`` so Frame0 matches upright sun Frame1.

    At nominal top-down wrist orientation ``R_w3 = R_z(psi) @ R_top_down`` and upright sun gear
    ``R_sun = R_z(psi)``, choosing ``R_local0 = R_top_down^T @ R_tilt`` ensures:
    - ``R_frame0_w = R_w3 @ R_local0 = R_z(psi) @ R_tilt`` (zero preload for all yaw angles ``psi``!)
    - Joint axes ``X, Y`` are horizontal lateral compliance, ``Z`` is vertical (+Z up),
      ``rotX, rotY`` are tilt compliance, and ``rotZ`` is pure yaw torsion.
    """
    local_pos0 = (float(ecc_xy_m[0]), float(ecc_xy_m[1]), float(wrist_to_tcp_z_m + ecc_z_m))
    q_top_conj = quat_conj_xyzw_np(np.asarray(TOP_DOWN_WRIST_QUAT_XYZW, dtype=np.float64))
    q_tilt = quat_from_euler_xy_np(float(tilt_xy_rad[0]), float(tilt_xy_rad[1]))
    q_local0 = quat_mul_xyzw_np(q_top_conj, q_tilt)
    q_local0 = q_local0 / float(np.linalg.norm(q_local0))
    if q_local0[3] < 0.0:
        q_local0 = -q_local0
    return local_pos0, (float(q_local0[0]), float(q_local0[1]), float(q_local0[2]), float(q_local0[3]))


def compute_d6_spring_wrench_np(
    *,
    eef_pos_w: np.ndarray,
    eef_quat_xyzw: np.ndarray,
    eef_lin_vel_w: np.ndarray,
    eef_ang_vel_w: np.ndarray,
    sun_pos_w: np.ndarray,
    sun_quat_xyzw: np.ndarray,
    sun_lin_vel_w: np.ndarray,
    sun_ang_vel_w: np.ndarray,
    local_pos0: np.ndarray,
    local_quat0_xyzw: np.ndarray,
    gear_half_height_m: float,
    k_lin: np.ndarray,
    d_lin: np.ndarray,
    k_rot: np.ndarray,
    d_rot: np.ndarray,
    sun_mass_kg: float,
) -> np.ndarray:
    """Pure-NumPy reference implementation of the analytical tared 6D wrist wrench in world frame."""
    p0_w = eef_pos_w + quat_apply_xyzw_np(eef_quat_xyzw, local_pos0)
    q0_w = quat_mul_xyzw_np(eef_quat_xyzw, local_quat0_xyzw)
    q0_w = q0_w / np.linalg.norm(q0_w, axis=-1, keepdims=True)
    v0_w = eef_lin_vel_w + np.cross(eef_ang_vel_w, p0_w - eef_pos_w)
    w0_w = eef_ang_vel_w

    local_pos1 = np.array([0.0, 0.0, gear_half_height_m], dtype=np.float64)
    r1_w = quat_apply_xyzw_np(sun_quat_xyzw, local_pos1)
    p1_w = sun_pos_w + r1_w
    q1_w = sun_quat_xyzw
    v1_w = sun_lin_vel_w + np.cross(sun_ang_vel_w, r1_w)
    w1_w = sun_ang_vel_w

    q0_inv = quat_conj_xyzw_np(q0_w)
    dp_0 = quat_apply_xyzw_np(q0_inv, p1_w - p0_w)
    dv_0 = quat_apply_xyzw_np(q0_inv, v1_w - v0_w)

    q_rel = quat_mul_xyzw_np(q0_inv, q1_w)
    if q_rel[..., 3] < 0.0:
        q_rel = -q_rel
    sin_half = float(np.linalg.norm(q_rel[..., :3]))
    if sin_half < 1.0e-8:
        dtheta_0 = 2.0 * q_rel[..., :3]
    else:
        angle = 2.0 * math.atan2(sin_half, float(np.clip(q_rel[..., 3], -1.0, 1.0)))
        dtheta_0 = (angle / sin_half) * q_rel[..., :3]
    dw_0 = quat_apply_xyzw_np(q0_inv, w1_w - w0_w)

    f_0 = k_lin * dp_0 + d_lin * dv_0
    t_0 = k_rot * dtheta_0 + d_rot * dw_0

    f_w = quat_apply_xyzw_np(q0_w, f_0)
    t_w = quat_apply_xyzw_np(q0_w, t_0)
    # Tare out static sun gear weight so free-air equilibrium reads 0.0 N
    f_w = f_w + np.array([0.0, 0.0, sun_mass_kg * _GRAVITY_M_S2], dtype=np.float64)
    return np.concatenate((f_w, t_w), axis=-1)


# ---------------------------------------------------------------------------
# Batched PyTorch XYZW quaternion & D6 wrench math (GPU fast path)
# ---------------------------------------------------------------------------


def as_torch(tensor_or_wrapper: Any) -> torch.Tensor:
    """Extract a PyTorch tensor from either an Isaac Lab 3.0 Warp/Torch wrapper or raw ``torch.Tensor``."""
    return tensor_or_wrapper.torch if hasattr(tensor_or_wrapper, "torch") else tensor_or_wrapper


def quat_mul_xyzw(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Batched Hamilton product ``q1 * q2`` in XYZW convention."""
    import torch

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
    """Batched quaternion conjugate in XYZW convention."""
    import torch

    return torch.cat((-q[..., :3], q[..., 3:4]), dim=-1)


def quat_apply_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate batched 3D vectors ``v`` by unit XYZW quaternions ``q``."""
    import torch

    qv = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * t + torch.linalg.cross(qv, t, dim=-1)


def quat_apply_inv_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate batched 3D vectors ``v`` by ``q^{-1}`` in XYZW convention."""
    return quat_apply_xyzw(quat_conj_xyzw(q), v)


def axis_angle_from_quat_xyzw(q: torch.Tensor) -> torch.Tensor:
    """Convert unit XYZW quaternions to shortest-arc 3D rotation vectors [rad]."""
    import torch

    q = torch.where(q[..., 3:4] < 0.0, -q, q)
    v = q[..., :3]
    w = q[..., 3:4].clamp(-1.0, 1.0)
    sin_half = torch.linalg.norm(v, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, w)
    scale = torch.where(sin_half > 1.0e-6, angle / sin_half.clamp(min=1.0e-6), torch.full_like(sin_half, 2.0))
    return v * scale


def yaw_from_quat_xyzw(q: torch.Tensor) -> torch.Tensor:
    """Extract base-frame Z yaw [rad] from XYZW unit quaternion."""
    import torch

    x, y, z, w = q.unbind(-1)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def quat_from_yaw_xyzw(yaw: torch.Tensor) -> torch.Tensor:
    """Build XYZW unit quaternions for pure base-Z yaw rotation."""
    import torch

    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack((zeros, zeros, torch.sin(half), torch.cos(half)), dim=-1)


def compute_d6_spring_wrench_torch(
    *,
    eef_pos_w: torch.Tensor,
    eef_quat_xyzw: torch.Tensor,
    eef_lin_vel_w: torch.Tensor,
    eef_ang_vel_w: torch.Tensor,
    sun_pos_w: torch.Tensor,
    sun_quat_xyzw: torch.Tensor,
    sun_lin_vel_w: torch.Tensor,
    sun_ang_vel_w: torch.Tensor,
    local_pos0: torch.Tensor,
    local_quat0_xyzw: torch.Tensor,
    gear_half_height_m: torch.Tensor,
    k_lin: torch.Tensor,
    d_lin: torch.Tensor,
    k_rot: torch.Tensor,
    d_rot: torch.Tensor,
    sun_mass_kg: torch.Tensor,
) -> torch.Tensor:
    """Batched GPU analytical tared 6D wrench exerted by the sun gear on the wrist in world frame."""
    import torch

    p0_w = eef_pos_w + quat_apply_xyzw(eef_quat_xyzw, local_pos0)
    q0_w = quat_mul_xyzw(eef_quat_xyzw, local_quat0_xyzw)
    q0_w = q0_w / torch.linalg.norm(q0_w, dim=-1, keepdim=True).clamp(min=1.0e-8)
    v0_w = eef_lin_vel_w + torch.linalg.cross(eef_ang_vel_w, p0_w - eef_pos_w, dim=-1)
    w0_w = eef_ang_vel_w

    zeros = torch.zeros_like(gear_half_height_m)
    local_pos1 = torch.stack((zeros, zeros, gear_half_height_m), dim=-1)
    r1_w = quat_apply_xyzw(sun_quat_xyzw, local_pos1)
    p1_w = sun_pos_w + r1_w
    v1_w = sun_lin_vel_w + torch.linalg.cross(sun_ang_vel_w, r1_w, dim=-1)
    w1_w = sun_ang_vel_w

    dp_0 = quat_apply_inv_xyzw(q0_w, p1_w - p0_w)
    dv_0 = quat_apply_inv_xyzw(q0_w, v1_w - v0_w)
    q_rel = quat_mul_xyzw(quat_conj_xyzw(q0_w), sun_quat_xyzw)
    dtheta_0 = axis_angle_from_quat_xyzw(q_rel)
    dw_0 = quat_apply_inv_xyzw(q0_w, w1_w - w0_w)

    f_0 = k_lin * dp_0 + d_lin * dv_0
    t_0 = k_rot * dtheta_0 + d_rot * dw_0

    f_w = quat_apply_xyzw(q0_w, f_0)
    t_w = quat_apply_xyzw(q0_w, t_0)
    # Tare out sun gear gravity preload so free-air equilibrium reads 0.0 N
    f_w = f_w.clone()
    f_w[:, 2] = f_w[:, 2] + sun_mass_kg * _GRAVITY_M_S2
    return torch.cat((f_w, t_w), dim=-1)


# ---------------------------------------------------------------------------
# Shared GPU Runtime State for all Sun-Gear MDP Terms
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class KitCollectionBinding:
    """Index mapping between one per-size ``RigidObjectCollection`` and global env IDs."""

    size: GearSize
    size_idx: int
    collection: Any
    carrier_idx: int
    planet_idxs: list[int]
    sun_idx: int
    global_env_ids: Any  # torch.Tensor (M,) long
    local_kit_ids: Any  # torch.Tensor (M,) long
    env_id_to_local: dict[int, int]


class SunGearRuntimeState:
    """Centralized GPU tensor cache shared across actions, observations, rewards, terminations, and metrics.

    Avoids repeated rigid-body collection gathers across multiple MDP terms within the same step and
    records substep peak contact forces so transient tooth spikes are never missed between 20 Hz ticks.
    """

    def __init__(
        self,
        env: ManagerBasedEnv,
        robot: Articulation,
        eef_body_idx: int,
        kit_bindings: list[KitCollectionBinding],
        active_size_indices: torch.Tensor,
        active_sizes: list[GearSize],
    ) -> None:
        import torch

        self.num_envs = int(env.num_envs)
        self.device = env.device
        self.robot = robot
        self.eef_body_idx = int(eef_body_idx)
        self.kit_bindings = kit_bindings
        self.active_size_indices = active_size_indices
        self.active_sizes = active_sizes

        # Per-env geometric specs (static)
        self.plate_thickness = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.planet_seat_z = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.planet_top_z = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.gear_height = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.gear_half_height = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.peg_orbit_radius = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.sun_teeth = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.tooth_pitch_rad = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.sun_mass_kg = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.peg_local_xy = torch.zeros((self.num_envs, 4, 2), device=self.device, dtype=torch.float32)

        for eid, sz in enumerate(active_sizes):
            spec = GEAR_KITS[sz]
            self.plate_thickness[eid] = spec.carrier_plate_thickness_m
            self.planet_seat_z[eid] = spec.planet_seat_z_m
            self.planet_top_z[eid] = spec.planet_top_z_m
            self.gear_height[eid] = spec.gear_height_m
            self.gear_half_height[eid] = spec.gear_half_height_m
            self.peg_orbit_radius[eid] = spec.peg_orbit_radius_m
            self.sun_teeth[eid] = float(spec.sun_teeth)
            self.tooth_pitch_rad[eid] = spec.tooth_pitch_rad
            self.sun_mass_kg[eid] = spec.mass_sun_kg
            for k, (px, py) in enumerate(spec.peg_local_xy):
                self.peg_local_xy[eid, k, 0] = px
                self.peg_local_xy[eid, k, 1] = py

        # Per-env D6 mount parameters (populated by SunGearPhysicsStartup or default nominal)
        nom_pos0, nom_quat0 = compute_d6_mount_local_frame_xyzw()
        self.mount_local_pos0 = torch.tensor(nom_pos0, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(
            self.num_envs, 1
        )
        self.mount_local_quat0_xyzw = (
            torch.tensor(nom_quat0, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
        )
        self.k_lin = torch.tensor(D6_MOUNT_LIN_STIFFNESS_N_M, device=self.device, dtype=torch.float32).unsqueeze(
            0
        ).repeat(self.num_envs, 1)
        self.d_lin = torch.tensor(D6_MOUNT_LIN_DAMPING_NS_M, device=self.device, dtype=torch.float32).unsqueeze(
            0
        ).repeat(self.num_envs, 1)
        self.k_rot = torch.tensor(D6_MOUNT_ROT_STIFFNESS_NM_RAD, device=self.device, dtype=torch.float32).unsqueeze(
            0
        ).repeat(self.num_envs, 1)
        self.d_rot = torch.tensor(D6_MOUNT_ROT_DAMPING_NMS_RAD, device=self.device, dtype=torch.float32).unsqueeze(
            0
        ).repeat(self.num_envs, 1)
        self.tooth_mu = torch.full((self.num_envs,), 0.25, device=self.device, dtype=torch.float32)
        self.table_mu = torch.full((self.num_envs,), 0.45, device=self.device, dtype=torch.float32)

        # If startup event already authored per-env D6 params, adopt them immediately
        startup_params: dict[str, Any] | None = getattr(env, "_d6_mount_startup_params", None)
        if startup_params is not None:
            self.load_startup_d6_params(startup_params)

        # Per-episode reset anchors
        self.p_goal_est_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.p_carrier_init_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.yaw_carrier_init = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.wrist_yaw_init = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.table_z_w = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # Virtual wrench DR & EMA state
        self.wrench_ema_alpha: float = 0.30
        self.wrench_scale = torch.ones((self.num_envs, 6), device=self.device, dtype=torch.float32)
        self.wrench_bias = torch.zeros((self.num_envs, 6), device=self.device, dtype=torch.float32)
        self.wrench_noise_std_f: float = 0.40
        self.wrench_noise_std_t: float = 0.02

        # Live kinematic tensors (refreshed per step/substep)
        self.wrist_to_tcp_local = torch.tensor([0.0, 0.0, WRIST_TO_TCP_Z_M], device=self.device, dtype=torch.float32)
        self.eef_pos_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.eef_quat_w = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        self.eef_quat_w[:, 3] = 1.0
        self.eef_lin_vel_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.eef_ang_vel_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)

        self.tcp_pos_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.tcp_lin_vel_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.tcp_ang_vel_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.wrist_yaw_now = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        self.carrier_pos_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.carrier_quat_w = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        self.carrier_quat_w[:, 3] = 1.0
        self.carrier_yaw_now = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        self.planets_pos_w = torch.zeros((self.num_envs, 4, 3), device=self.device, dtype=torch.float32)
        self.planets_quat_w = torch.zeros((self.num_envs, 4, 4), device=self.device, dtype=torch.float32)
        self.planets_quat_w[:, :, 3] = 1.0

        self.sun_pos_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.sun_quat_w = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        self.sun_quat_w[:, 3] = 1.0
        self.sun_lin_vel_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.sun_ang_vel_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)

        self.wrench_true_w = torch.zeros((self.num_envs, 6), device=self.device, dtype=torch.float32)
        self.wrench_ema_w = torch.zeros((self.num_envs, 6), device=self.device, dtype=torch.float32)

        # Action / latency / safety telemetry
        self.action_delay_steps = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.force_clamped_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.substep_peak_force_n = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.substep_peak_lat_force_n = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.substep_peak_axial_force_n = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # Episode accumulators for observability & curriculum
        self.seated_hold_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.episode_succeeded = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.episode_planet_dislodged = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.episode_carrier_pushed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.episode_force_aborted = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.episode_peak_force_n = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.episode_peak_lat_force_n = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.episode_peak_axial_force_n = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.episode_max_depth_frac = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.episode_max_carrier_slide_m = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.episode_force_clamp_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.episode_steps_taken = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # Adaptive curriculum state (2.0 mm -> 8.0 mm)
        self.curriculum_xy_radius_m: float = 0.002
        self.rolling_success_ema: float = 0.0
        self.rolling_success_by_size: dict[GearSize, float] = {s: 0.0 for s in GEAR_SIZES}
        self.completed_episodes_count: int = 0
        self.completed_by_size: dict[GearSize, int] = {s: 0 for s in GEAR_SIZES}

        self._last_refresh_step: int = -1
        self._last_substep_step: int = -1
        self._reset_generation: int = 0

    def harvest_completed_episodes(self, env: ManagerBasedEnv, env_ids: torch.Tensor) -> int:
        """Aggregate metrics for envs finishing an episode into rolling trackers and ``env.extras['log']``.

        Idempotent: zeros ``episode_steps_taken`` on harvested envs so calling from both
        ``CurriculumManager`` and ``SunGearSceneSetter`` never double-counts an episode.
        """
        import torch

        if len(env_ids) == 0:
            return 0
        steps = self.episode_steps_taken[env_ids]
        completed_mask = steps > 0.0
        n_done = int(completed_mask.sum().item())
        if n_done == 0:
            return 0

        done_ids = env_ids[completed_mask]
        succ = self.episode_succeeded[done_ids].float()
        mean_succ = float(succ.mean().item())

        # Smooth rolling EMA across completed batches for curriculum & dashboards
        beta = min(0.25, max(0.02, float(n_done) / max(64.0, float(self.num_envs))))
        if self.completed_episodes_count == 0:
            self.rolling_success_ema = mean_succ
        else:
            self.rolling_success_ema = (1.0 - beta) * self.rolling_success_ema + beta * mean_succ
        self.completed_episodes_count += n_done

        # Per-kit success breakdown (spots if tighter 160mm angular window lags 130mm)
        done_sizes = self.active_size_indices[done_ids]
        for s_idx, size_key in enumerate(GEAR_SIZES):
            smask = done_sizes == s_idx
            sn = int(smask.sum().item())
            if sn > 0:
                s_val = float(succ[smask].mean().item())
                if self.completed_by_size[size_key] == 0:
                    self.rolling_success_by_size[size_key] = s_val
                else:
                    s_beta = min(0.25, max(0.05, float(sn) / 32.0))
                    self.rolling_success_by_size[size_key] = (
                        (1.0 - s_beta) * self.rolling_success_by_size[size_key] + s_beta * s_val
                    )
                self.completed_by_size[size_key] += sn

        # Compute rich batch diagnostics for TensorBoard / WandB
        step_dt = float(getattr(env, "step_dt", 0.05))
        done_steps = self.episode_steps_taken[done_ids].clamp(min=1.0)
        xy_err_mm = float((self.sun_xy_error_m()[done_ids] * 1000.0).mean().item())
        max_depth = float(self.episode_max_depth_frac[done_ids].mean().item())
        slide_mm = float((self.episode_max_carrier_slide_m[done_ids] * 1000.0).mean().item())
        peak_f = float(self.episode_peak_force_n[done_ids].mean().item())
        peak_fxy = float(self.episode_peak_lat_force_n[done_ids].mean().item())
        peak_fz = float(self.episode_peak_axial_force_n[done_ids].mean().item())
        clamp_rate = float((self.episode_force_clamp_steps[done_ids] / done_steps).mean().item())
        dislodge_rate = float(self.episode_planet_dislodged[done_ids].float().mean().item())
        pushed_rate = float(self.episode_carrier_pushed[done_ids].float().mean().item())
        abort_rate = float(self.episode_force_aborted[done_ids].float().mean().item())

        log = env.extras.setdefault("log", {})
        log["Metrics/success_rate"] = self.rolling_success_ema
        log["Metrics/batch_success_rate"] = mean_succ
        for size_key in GEAR_SIZES:
            if self.completed_by_size[size_key] > 0:
                log[f"Metrics/success_rate_{size_key}"] = self.rolling_success_by_size[size_key]
        log["Metrics/max_engagement_depth_frac"] = max_depth
        log["Metrics/final_xy_err_mm"] = xy_err_mm
        log["Metrics/carrier_slide_mm"] = slide_mm
        log["Metrics/peak_force_N"] = peak_f
        log["Metrics/peak_lateral_force_N"] = peak_fxy
        log["Metrics/peak_axial_force_N"] = peak_fz
        log["Metrics/force_ceiling_rate"] = clamp_rate
        log["Metrics/planet_dislodged_rate"] = dislodge_rate
        log["Metrics/carrier_pushed_fail_rate"] = pushed_rate
        log["Metrics/force_abort_rate"] = abort_rate
        log["Curriculum/xy_error_radius_mm"] = self.curriculum_xy_radius_m * 1000.0

        succ_mask = self.episode_succeeded[done_ids]
        if bool(succ_mask.any().item()):
            log["Metrics/mean_time_to_seat_s"] = float((done_steps[succ_mask] * step_dt).mean().item())

        # Mark harvested so a second call before reset_buffers cannot double-count
        self.episode_steps_taken[done_ids] = 0.0
        return n_done

    def load_startup_d6_params(self, startup_params: dict[str, Any]) -> None:
        """Load per-env D6 mount geometry, stiffness, damping, and friction sampled at startup."""
        import torch

        self.mount_local_pos0.copy_(
            torch.as_tensor(startup_params["local_pos0"], device=self.device, dtype=torch.float32)
        )
        self.mount_local_quat0_xyzw.copy_(
            torch.as_tensor(startup_params["local_quat0_xyzw"], device=self.device, dtype=torch.float32)
        )
        self.k_lin.copy_(torch.as_tensor(startup_params["k_lin"], device=self.device, dtype=torch.float32))
        self.d_lin.copy_(torch.as_tensor(startup_params["d_lin"], device=self.device, dtype=torch.float32))
        self.k_rot.copy_(torch.as_tensor(startup_params["k_rot"], device=self.device, dtype=torch.float32))
        self.d_rot.copy_(torch.as_tensor(startup_params["d_rot"], device=self.device, dtype=torch.float32))
        self.tooth_mu.copy_(torch.as_tensor(startup_params["tooth_mu"], device=self.device, dtype=torch.float32))
        self.table_mu.copy_(torch.as_tensor(startup_params["table_mu"], device=self.device, dtype=torch.float32))

    def reset_buffers(self, env_ids: torch.Tensor) -> None:
        """Zero out per-episode accumulators and randomize virtual wrench bias/scale for reset envs."""
        import torch

        n = len(env_ids)
        if n == 0:
            return
        self.wrench_scale[env_ids] = 0.70 + 0.60 * torch.rand((n, 6), device=self.device)
        bias = torch.empty((n, 6), device=self.device)
        bias[:, :3] = (2.0 * torch.rand((n, 3), device=self.device) - 1.0) * 1.5
        bias[:, 3:] = (2.0 * torch.rand((n, 3), device=self.device) - 1.0) * 0.08
        self.wrench_bias[env_ids] = bias
        self.wrench_true_w[env_ids] = 0.0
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
        self._reset_generation += 1
        self._last_refresh_step = -1

    def _gather_sim_bodies(self) -> None:
        """Read wrist and all active kit rigid-body poses & velocities into flat ``(N, ...)`` tensors."""
        import torch

        rdata = self.robot.data
        self.eef_pos_w = as_torch(rdata.body_pos_w)[:, self.eef_body_idx]
        self.eef_quat_w = as_torch(rdata.body_quat_w)[:, self.eef_body_idx]
        if hasattr(rdata, "body_lin_vel_w"):
            self.eef_lin_vel_w = as_torch(rdata.body_lin_vel_w)[:, self.eef_body_idx]
            self.eef_ang_vel_w = as_torch(rdata.body_ang_vel_w)[:, self.eef_body_idx]
        else:
            vel6 = as_torch(rdata.body_vel_w)[:, self.eef_body_idx]
            self.eef_lin_vel_w = vel6[:, :3]
            self.eef_ang_vel_w = vel6[:, 3:6]

        tcp_offset_w = quat_apply_xyzw(
            self.eef_quat_w, self.wrist_to_tcp_local.unsqueeze(0).expand(self.num_envs, -1)
        )
        self.tcp_pos_w = self.eef_pos_w + tcp_offset_w
        self.tcp_lin_vel_w = self.eef_lin_vel_w + torch.linalg.cross(self.eef_ang_vel_w, tcp_offset_w, dim=-1)
        self.tcp_ang_vel_w = self.eef_ang_vel_w

        # Wrist yaw in base frame: compose with nominal top-down conjugate so yaw=0 at nominal orientation
        q_upright = quat_mul_xyzw(self.eef_quat_w, self.mount_local_quat0_xyzw)
        self.wrist_yaw_now = yaw_from_quat_xyzw(q_upright)

        for binding in self.kit_bindings:
            cdata = binding.collection.data
            pos_all = as_torch(
                getattr(cdata, "body_pos_w", getattr(cdata, "object_pos_w", getattr(cdata, "body_link_pos_w", None)))
            )
            quat_all = as_torch(
                getattr(cdata, "body_quat_w", getattr(cdata, "object_quat_w", getattr(cdata, "body_link_quat_w", None)))
            )
            if hasattr(cdata, "body_lin_vel_w"):
                lin_all = as_torch(cdata.body_lin_vel_w)
                ang_all = as_torch(cdata.body_ang_vel_w)
            elif hasattr(cdata, "object_lin_vel_w"):
                lin_all = as_torch(cdata.object_lin_vel_w)
                ang_all = as_torch(cdata.object_ang_vel_w)
            else:
                vel_all = as_torch(getattr(cdata, "body_vel_w", getattr(cdata, "object_vel_w")))
                lin_all = vel_all[:, :, :3]
                ang_all = vel_all[:, :, 3:6]

            g_ids = binding.global_env_ids
            l_ids = binding.local_kit_ids

            self.carrier_pos_w[g_ids] = pos_all[l_ids, binding.carrier_idx]
            self.carrier_quat_w[g_ids] = quat_all[l_ids, binding.carrier_idx]
            for k, p_idx in enumerate(binding.planet_idxs):
                self.planets_pos_w[g_ids, k] = pos_all[l_ids, p_idx]
                self.planets_quat_w[g_ids, k] = quat_all[l_ids, p_idx]

            self.sun_pos_w[g_ids] = pos_all[l_ids, binding.sun_idx]
            self.sun_quat_w[g_ids] = quat_all[l_ids, binding.sun_idx]
            self.sun_lin_vel_w[g_ids] = lin_all[l_ids, binding.sun_idx]
            self.sun_ang_vel_w[g_ids] = ang_all[l_ids, binding.sun_idx]

        self.carrier_yaw_now = yaw_from_quat_xyzw(self.carrier_quat_w)

    def _compute_wrench_and_ema(self, update_ema: bool = True) -> None:
        """Compute analytical 6D D6 spring-damper wrench and optionally step the EMA filter."""
        import torch

        self.wrench_true_w = compute_d6_spring_wrench_torch(
            eef_pos_w=self.eef_pos_w,
            eef_quat_xyzw=self.eef_quat_w,
            eef_lin_vel_w=self.eef_lin_vel_w,
            eef_ang_vel_w=self.eef_ang_vel_w,
            sun_pos_w=self.sun_pos_w,
            sun_quat_xyzw=self.sun_quat_w,
            sun_lin_vel_w=self.sun_lin_vel_w,
            sun_ang_vel_w=self.sun_ang_vel_w,
            local_pos0=self.mount_local_pos0,
            local_quat0_xyzw=self.mount_local_quat0_xyzw,
            gear_half_height_m=self.gear_half_height,
            k_lin=self.k_lin,
            d_lin=self.d_lin,
            k_rot=self.k_rot,
            d_rot=self.d_rot,
            sun_mass_kg=self.sun_mass_kg,
        )
        if update_ema:
            noise = torch.empty_like(self.wrench_true_w)
            noise[:, :3].normal_(0.0, self.wrench_noise_std_f)
            noise[:, 3:].normal_(0.0, self.wrench_noise_std_t)
            measured = self.wrench_true_w * self.wrench_scale + self.wrench_bias + noise
            alpha = self.wrench_ema_alpha
            self.wrench_ema_w = (1.0 - alpha) * self.wrench_ema_w + alpha * measured

    def record_substep(self, common_step_counter: int) -> None:
        """Called inside ``ActionTerm.apply_actions()`` on every physics substep to catch transient force peaks."""
        import torch

        if common_step_counter != self._last_substep_step:
            self.substep_peak_force_n.zero_()
            self.substep_peak_lat_force_n.zero_()
            self.substep_peak_axial_force_n.zero_()
            self._last_substep_step = common_step_counter

        self._gather_sim_bodies()
        self._compute_wrench_and_ema(update_ema=False)

        f_true = self.wrench_true_w[:, :3]
        f_mag = torch.linalg.norm(f_true, dim=-1)
        f_lat = torch.linalg.norm(f_true[:, :2], dim=-1)
        f_ax = torch.abs(f_true[:, 2])

        self.substep_peak_force_n = torch.maximum(self.substep_peak_force_n, f_mag)
        self.substep_peak_lat_force_n = torch.maximum(self.substep_peak_lat_force_n, f_lat)
        self.substep_peak_axial_force_n = torch.maximum(self.substep_peak_axial_force_n, f_ax)

    def refresh(self, env: ManagerBasedEnv, force: bool = False) -> None:
        """Refresh live poses, EMA wrench, and episode trackers at most once per control step."""
        import torch

        step_now = int(getattr(env, "common_step_counter", 0))
        if not force and step_now == self._last_refresh_step:
            return

        self._gather_sim_bodies()
        self._compute_wrench_and_ema(update_ema=True)

        # Update peak force & progress trackers
        f_true = self.wrench_true_w[:, :3]
        f_mag = torch.maximum(torch.linalg.norm(f_true, dim=-1), self.substep_peak_force_n)
        f_lat = torch.maximum(torch.linalg.norm(f_true[:, :2], dim=-1), self.substep_peak_lat_force_n)
        f_ax = torch.maximum(torch.abs(f_true[:, 2]), self.substep_peak_axial_force_n)

        self.episode_peak_force_n = torch.maximum(self.episode_peak_force_n, f_mag)
        self.episode_peak_lat_force_n = torch.maximum(self.episode_peak_lat_force_n, f_lat)
        self.episode_peak_axial_force_n = torch.maximum(self.episode_peak_axial_force_n, f_ax)

        # Axial engagement depth fraction (0 at planet top face -> 1 seated on carrier plate)
        z_planet_top_w = self.carrier_pos_w[:, 2] + self.planet_top_z
        depth_frac = ((z_planet_top_w - self.sun_pos_w[:, 2]) / self.gear_height.clamp(min=1.0e-4)).clamp(0.0, 1.0)
        self.episode_max_depth_frac = torch.maximum(self.episode_max_depth_frac, depth_frac)

        # Loose-carrier horizontal slide distance from reset pose
        slide_m = torch.linalg.norm(self.carrier_pos_w[:, :2] - self.p_carrier_init_w[:, :2], dim=-1)
        self.episode_max_carrier_slide_m = torch.maximum(self.episode_max_carrier_slide_m, slide_m)

        # Track consecutive seated steps
        xy_err = torch.linalg.norm(self.sun_pos_w[:, :2] - self.carrier_pos_w[:, :2], dim=-1)
        z_seat_w = self.carrier_pos_w[:, 2] + self.plate_thickness
        z_err = torch.abs(self.sun_pos_w[:, 2] - z_seat_w)
        sun_speed = torch.linalg.norm(self.sun_lin_vel_w, dim=-1)
        is_seated_now = (
            (z_err < 0.0008)
            & (xy_err < 0.0015)
            & (f_mag < 12.0)
            & (slide_m < 0.006)
            & (sun_speed < 0.025)
        )
        self.seated_hold_steps = torch.where(
            is_seated_now, self.seated_hold_steps + 1, torch.zeros_like(self.seated_hold_steps)
        )
        self.episode_succeeded = self.episode_succeeded | (self.seated_hold_steps >= 5)
        self.episode_force_clamp_steps = self.episode_force_clamp_steps + self.force_clamped_step.float()
        self.episode_steps_taken = self.episode_steps_taken + 1.0

        self._last_refresh_step = step_now

    # ---- Derived geometry helpers used by observations, rewards, terminations ----

    def sun_xy_error_m(self) -> torch.Tensor:
        """Horizontal radial error ``||p_sun_xy(t) - p_carrier_xy(t)||`` [m] relative to LIVE carrier."""
        import torch

        return torch.linalg.norm(self.sun_pos_w[:, :2] - self.carrier_pos_w[:, :2], dim=-1)

    def axial_depth_frac(self) -> torch.Tensor:
        """Normalized insertion depth in ``[0, 1]`` from planet top face (0) down to carrier plate (1)."""
        z_planet_top_w = self.carrier_pos_w[:, 2] + self.planet_top_z
        return ((z_planet_top_w - self.sun_pos_w[:, 2]) / self.gear_height.clamp(min=1.0e-4)).clamp(0.0, 1.0)

    def sun_tilt_sin_sq(self) -> torch.Tensor:
        """Squared sine of sun tilt from world +Z vertical (``1 - z_axis_z^2``)."""
        import torch

        local_z = torch.zeros_like(self.sun_pos_w)
        local_z[:, 2] = 1.0
        sun_z_w = quat_apply_xyzw(self.sun_quat_w, local_z)
        return (1.0 - sun_z_w[:, 2].clamp(-1.0, 1.0).square()).clamp(min=0.0)

    def sun_tilt_xy(self) -> torch.Tensor:
        """Horizontal projection ``(z_x, z_y)`` of the sun gear's local +Z axis (2D tilt vector)."""
        import torch

        local_z = torch.zeros_like(self.sun_pos_w)
        local_z[:, 2] = 1.0
        sun_z_w = quat_apply_xyzw(self.sun_quat_w, local_z)
        return sun_z_w[:, :2]

    def carrier_slide_m(self) -> torch.Tensor:
        """Horizontal drift ``||p_carrier_xy(t) - p_carrier_xy(0)||`` [m] of the loose carrier."""
        import torch

        return torch.linalg.norm(self.carrier_pos_w[:, :2] - self.p_carrier_init_w[:, :2], dim=-1)

    def carrier_yaw_drift_rad(self) -> torch.Tensor:
        """Shortest signed yaw rotation ``wrap(yaw_carrier(t) - yaw_carrier(0))`` [rad]."""
        import torch

        diff = self.carrier_yaw_now - self.yaw_carrier_init
        return torch.atan2(torch.sin(diff), torch.cos(diff))

    def planet_peg_errors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(lift_m (N, 4), radial_err_m (N, 4))`` of the 4 planets relative to their live carrier pegs."""
        import torch

        cos_c = torch.cos(self.carrier_yaw_now).unsqueeze(-1)  # (N, 1)
        sin_c = torch.sin(self.carrier_yaw_now).unsqueeze(-1)
        px = self.peg_local_xy[:, :, 0]
        py = self.peg_local_xy[:, :, 1]

        expected_x = self.carrier_pos_w[:, 0:1] + cos_c * px - sin_c * py
        expected_y = self.carrier_pos_w[:, 1:2] + sin_c * px + cos_c * py
        expected_z = self.carrier_pos_w[:, 2:3] + self.planet_seat_z.unsqueeze(-1)

        dx = self.planets_pos_w[:, :, 0] - expected_x
        dy = self.planets_pos_w[:, :, 1] - expected_y
        radial_err = torch.sqrt(dx * dx + dy * dy + 1.0e-12)
        lift_m = (self.planets_pos_w[:, :, 2] - expected_z).clamp(min=0.0)
        return lift_m, radial_err

    def planet_tooth_phase_errors_rad(self) -> torch.Tensor:
        """Privileged signed angular distance [rad] from sun to nearest meshing valley on each of the 4 planets.

        For equal-size involute gears (sun teeth == planet teeth ``z_S``) with center-to-center angle
        ``alpha_k = carrier_yaw + k * pi/2``, meshing occurs when ``(yaw_sun - alpha_k) + (yaw_planet_k - alpha_k)``
        equals half a tooth pitch modulo ``tooth_pitch_rad``. Wrapped into ``[-pitch/2, +pitch/2]``.
        """
        import torch

        sun_yaw = yaw_from_quat_xyzw(self.sun_quat_w).unsqueeze(-1)  # (N, 1)
        planet_yaws = yaw_from_quat_xyzw(self.planets_quat_w)  # (N, 4)
        peg_angles = self.carrier_yaw_now.unsqueeze(-1) + torch.tensor(
            [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        pitch = self.tooth_pitch_rad.unsqueeze(-1)  # (N, 1)
        # Sum of local tooth phases at the contact point, shifted by half a pitch so valley aligns with tip
        raw_phase = (sun_yaw - peg_angles) + (planet_yaws - peg_angles) + 0.5 * pitch
        # Wrap into [-pitch/2, +pitch/2]
        return torch.remainder(raw_phase + 0.5 * pitch, pitch) - 0.5 * pitch


def get_sun_gear_state(env: ManagerBasedEnv) -> SunGearRuntimeState:
    """Fetch the shared ``SunGearRuntimeState`` attached to ``env``."""
    state: SunGearRuntimeState | None = getattr(env, "_sun_gear_state", None)
    if state is None:
        raise RuntimeError(
            "SunGearRuntimeState not initialized on env. Ensure `SunGearSceneSetter` is configured in EventCfg."
        )
    return state


# ---------------------------------------------------------------------------
# Startup USD Event: Author D6 Compliant Mounts, Collision Filters & Friction DR
# ---------------------------------------------------------------------------


def _xyzw_to_gf_quatf(q_xyzw: tuple[float, float, float, float]):
    from pxr import Gf

    return Gf.Quatf(float(q_xyzw[3]), Gf.Vec3f(float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])))


def _define_shared_friction_buckets(
    stage,
    prefix: str,
    mu_range: tuple[float, float],
    num_buckets: int = 8,
) -> tuple[list[Any], np.ndarray]:
    """Create ``num_buckets`` shared USD physics materials spanning ``mu_range`` (avoids 24k+ per-body materials)."""
    from pxr import UsdPhysics, UsdShade

    mus = np.linspace(float(mu_range[0]), float(mu_range[1]), num_buckets, dtype=np.float32)
    mats: list[Any] = []
    for i, mu_d in enumerate(mus):
        mat_path = f"{prefix}_{i}"
        pmat = UsdShade.Material.Define(stage, mat_path)
        pm_api = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
        pm_api.CreateStaticFrictionAttr().Set(float(mu_d + 0.05))
        pm_api.CreateDynamicFrictionAttr().Set(float(mu_d))
        pm_api.CreateRestitutionAttr().Set(0.0)
        mats.append(pmat)
    return mats, mus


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
    num_friction_buckets: int = 8,
    seed: int = 42,
) -> None:
    """Startup event (``mode="startup"``) authoring per-env D6 mounts, bore collision filters, and friction DR.

    Runs ONCE after ``InteractiveScene`` clones all envs and BEFORE ``sim.reset()`` initializes PhysX.
    Uses O(1) relative path templates (resolved once on env 0), shared friction bucket materials,
    and ``Sdf.ChangeBlock`` so 4096-env startup completes in seconds.
    """
    import isaaclab.sim as sim_utils
    from pxr import Gf, PhysxSchema, Sdf, UsdPhysics, UsdShade

    stage = sim_utils.get_current_stage()
    num_envs = int(env.num_envs)
    rng = np.random.default_rng(seed)

    # Discover which kit size lives in each environment (one pass per active kit size)
    env_size: list[GearSize] = [GEAR_SIZES[0]] * num_envs
    env_sun_paths: dict[int, str] = {}
    env_carrier_paths: dict[int, str] = {}
    env_planet_paths: dict[int, list[str]] = {i: [] for i in range(num_envs)}

    for size in GEAR_SIZES:
        coll = env.scene.rigid_object_collections.get(f"kit_{size}")
        if coll is None:
            continue
        sun_key = f"gear_{size}_sun"
        carrier_key = f"gear_{size}_carrier"
        for p in sim_utils.find_matching_prim_paths(coll.cfg.rigid_objects[sun_key].prim_path):
            m = _ENV_INDEX_RE.search(p)
            if m is not None:
                eid = int(m.group(1))
                env_size[eid] = size
                env_sun_paths[eid] = p
        for p in sim_utils.find_matching_prim_paths(coll.cfg.rigid_objects[carrier_key].prim_path):
            m = _ENV_INDEX_RE.search(p)
            if m is not None:
                env_carrier_paths[int(m.group(1))] = p
        for k in range(4):
            pkey = f"gear_{size}_planet_{k}"
            for p in sim_utils.find_matching_prim_paths(coll.cfg.rigid_objects[pkey].prim_path):
                m = _ENV_INDEX_RE.search(p)
                if m is not None:
                    env_planet_paths[int(m.group(1))].append(p)

    # Locate robot roots once and resolve wrist_3_link + finger link relative suffixes ONCE on env 0
    robot_root_paths = sim_utils.find_matching_prim_paths(env.scene["robot"].cfg.prim_path)
    env_robot_roots: dict[int, str] = {}
    for rp in robot_root_paths:
        m = _ENV_INDEX_RE.search(rp)
        if m is not None:
            env_robot_roots[int(m.group(1))] = rp

    sample_root = env_robot_roots.get(0) or (next(iter(env_robot_roots.values())) if env_robot_roots else None)
    wrist_rel_suffix = "wrist_3_link"
    finger_rel_suffixes: list[str] = []
    if sample_root is not None:
        if not stage.GetPrimAtPath(f"{sample_root}/wrist_3_link").IsValid():
            candidates = sim_utils.find_matching_prim_paths(f"{sample_root}/.*/wrist_3_link")
            if candidates:
                wrist_rel_suffix = candidates[0][len(sample_root) + 1 :]
        for fname in ROBOTIQ_FINGER_LINK_NAMES:
            for rel in (f"ee_link/{fname}", fname):
                if stage.GetPrimAtPath(f"{sample_root}/{rel}").IsValid():
                    finger_rel_suffixes.append(rel)
                    break

    # Pre-create 8 shared tooth friction materials + 8 shared carrier/table friction materials (16 total vs 24k+)
    tooth_mats, tooth_mus = _define_shared_friction_buckets(
        stage, "/World/ForgisPhysMats/ToothMu", tooth_mu_range, num_buckets=num_friction_buckets
    )
    table_mats, table_mus = _define_shared_friction_buckets(
        stage, "/World/ForgisPhysMats/TableMu", table_mu_range, num_buckets=num_friction_buckets
    )

    local_pos0_arr = np.zeros((num_envs, 3), dtype=np.float32)
    local_quat0_arr = np.zeros((num_envs, 4), dtype=np.float32)
    local_quat0_arr[:, 3] = 1.0
    k_lin_arr = np.zeros((num_envs, 3), dtype=np.float32)
    d_lin_arr = np.zeros((num_envs, 3), dtype=np.float32)
    k_rot_arr = np.zeros((num_envs, 3), dtype=np.float32)
    d_rot_arr = np.zeros((num_envs, 3), dtype=np.float32)
    tooth_mu_arr = np.full(num_envs, 0.25, dtype=np.float32)
    table_mu_arr = np.full(num_envs, 0.45, dtype=np.float32)

    lin_axes = ("transX", "transY", "transZ")
    rot_axes = ("rotX", "rotY", "rotZ")

    # Pre-fetch existing prim handles before entering Sdf.ChangeBlock
    env_work: list[tuple[int, GearSize, str, str, Any, Any, list[Any]]] = []
    for eid in range(num_envs):
        robot_root = env_robot_roots.get(eid)
        sun_path = env_sun_paths.get(eid)
        if robot_root is None or sun_path is None:
            continue
        sun_prim = stage.GetPrimAtPath(sun_path)
        c_path = env_carrier_paths.get(eid)
        c_prim = stage.GetPrimAtPath(c_path) if c_path is not None else None
        p_prims = [stage.GetPrimAtPath(p) for p in env_planet_paths.get(eid, [])]
        env_work.append((eid, env_size[eid], robot_root, sun_path, sun_prim, c_prim, p_prims))

    # Pre-sample all per-env random parameters in vectorized NumPy
    ecc_xy_all = rng.uniform(-ecc_xy_m, ecc_xy_m, size=(num_envs, 2))
    ecc_z_all = rng.uniform(-ecc_z_m, ecc_z_m, size=(num_envs,))
    tilt_all = rng.uniform(-ecc_tilt_rad, ecc_tilt_rad, size=(num_envs, 2))
    c_scale_all = rng.uniform(compliance_scale_range[0], compliance_scale_range[1], size=(num_envs,))
    tooth_bucket_all = rng.integers(0, len(tooth_mats), size=(num_envs,))
    table_bucket_all = rng.integers(0, len(table_mats), size=(num_envs,))

    base_k_lin = np.asarray(D6_MOUNT_LIN_STIFFNESS_N_M, dtype=np.float64)
    base_d_lin = np.asarray(D6_MOUNT_LIN_DAMPING_NS_M, dtype=np.float64)
    base_k_rot = np.asarray(D6_MOUNT_ROT_STIFFNESS_NM_RAD, dtype=np.float64)
    base_d_rot = np.asarray(D6_MOUNT_ROT_DAMPING_NMS_RAD, dtype=np.float64)
    rot_lim_deg = [float(v * _RAD_TO_DEG) for v in D6_MOUNT_ROT_LIMIT_RAD]
    ident_q = Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0))

    with Sdf.ChangeBlock():
        for eid, sz, robot_root, sun_path, sun_prim, c_prim, p_prims in env_work:
            spec = GEAR_KITS[sz]
            wrist_path = f"{robot_root}/{wrist_rel_suffix}"
            c_scale = float(c_scale_all[eid])
            sqrt_c = math.sqrt(c_scale)

            l_pos0, l_quat0 = compute_d6_mount_local_frame_xyzw(
                ecc_xy_m=(float(ecc_xy_all[eid, 0]), float(ecc_xy_all[eid, 1])),
                ecc_z_m=float(ecc_z_all[eid]),
                tilt_xy_rad=(float(tilt_all[eid, 0]), float(tilt_all[eid, 1])),
                wrist_to_tcp_z_m=WRIST_TO_TCP_Z_M,
            )
            k_lin = base_k_lin * c_scale
            d_lin = base_d_lin * sqrt_c
            k_rot = base_k_rot * c_scale
            d_rot = base_d_rot * sqrt_c

            local_pos0_arr[eid] = l_pos0
            local_quat0_arr[eid] = l_quat0
            k_lin_arr[eid] = k_lin
            d_lin_arr[eid] = d_lin
            k_rot_arr[eid] = k_rot
            d_rot_arr[eid] = d_rot

            # 1. Author 6-DoF compliant D6 UsdPhysics.Joint (wrist_3_link -> Gear_<size>_Sun)
            env_prefix = robot_root.rsplit("/Robot", 1)[0]
            joint_path = f"{env_prefix}/SunGearCompliantMount"
            joint = UsdPhysics.Joint.Define(stage, joint_path)
            jprim = joint.GetPrim()
            joint.CreateBody0Rel().SetTargets([Sdf.Path(wrist_path)])
            joint.CreateBody1Rel().SetTargets([Sdf.Path(sun_path)])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*l_pos0))
            joint.CreateLocalRot0Attr().Set(_xyzw_to_gf_quatf(l_quat0))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, float(spec.gear_half_height_m)))
            joint.CreateLocalRot1Attr().Set(ident_q)
            joint.CreateCollisionEnabledAttr().Set(False)
            joint.CreateBreakForceAttr().Set(1.0e6)
            joint.CreateBreakTorqueAttr().Set(1.0e6)
            PhysxSchema.PhysxJointAPI.Apply(jprim)

            for idx, axis_name in enumerate(lin_axes):
                lim = UsdPhysics.LimitAPI.Apply(jprim, axis_name)
                lim.CreateLowAttr().Set(-float(D6_MOUNT_LIN_LIMIT_M[idx]))
                lim.CreateHighAttr().Set(float(D6_MOUNT_LIN_LIMIT_M[idx]))
                drv = UsdPhysics.DriveAPI.Apply(jprim, axis_name)
                drv.CreateTypeAttr().Set("force")
                drv.CreateStiffnessAttr().Set(float(k_lin[idx]))
                drv.CreateDampingAttr().Set(float(d_lin[idx]))
                drv.CreateTargetPositionAttr().Set(0.0)
                drv.CreateTargetVelocityAttr().Set(0.0)

            for idx, axis_name in enumerate(rot_axes):
                # USD LimitAPI & DriveAPI rotational units are DEGREES (Nm/deg, Nm*s/deg)!
                lim = UsdPhysics.LimitAPI.Apply(jprim, axis_name)
                lim.CreateLowAttr().Set(-rot_lim_deg[idx])
                lim.CreateHighAttr().Set(rot_lim_deg[idx])
                drv = UsdPhysics.DriveAPI.Apply(jprim, axis_name)
                drv.CreateTypeAttr().Set("force")
                drv.CreateStiffnessAttr().Set(float(k_rot[idx] * _DEG_TO_RAD))
                drv.CreateDampingAttr().Set(float(d_rot[idx] * _DEG_TO_RAD))
                drv.CreateTargetPositionAttr().Set(0.0)
                drv.CreateTargetVelocityAttr().Set(0.0)

            # 2. Filter collisions between gripper finger links and held sun gear
            if sun_prim and sun_prim.IsValid() and finger_rel_suffixes:
                filtered_targets = [Sdf.Path(f"{robot_root}/{rel}") for rel in finger_rel_suffixes]
                fp_api = UsdPhysics.FilteredPairsAPI.Apply(sun_prim)
                fp_api.CreateFilteredPairsRel().SetTargets(filtered_targets)

            # 3. Bind shared tooth & loose-carrier table friction bucket materials
            tb_idx = int(tooth_bucket_all[eid])
            cb_idx = int(table_bucket_all[eid])
            tooth_mu_arr[eid] = tooth_mus[tb_idx]
            table_mu_arr[eid] = table_mus[cb_idx]
            t_mat = tooth_mats[tb_idx]
            c_mat = table_mats[cb_idx]

            if sun_prim and sun_prim.IsValid():
                UsdShade.MaterialBindingAPI.Apply(sun_prim).Bind(
                    t_mat, UsdShade.Tokens.strongerThanDescendants, "physics"
                )
            for p_prim in p_prims:
                if p_prim and p_prim.IsValid():
                    UsdShade.MaterialBindingAPI.Apply(p_prim).Bind(
                        t_mat, UsdShade.Tokens.strongerThanDescendants, "physics"
                    )
            if c_prim and c_prim.IsValid():
                UsdShade.MaterialBindingAPI.Apply(c_prim).Bind(
                    c_mat, UsdShade.Tokens.strongerThanDescendants, "physics"
                )

    startup_params = {
        "local_pos0": local_pos0_arr,
        "local_quat0_xyzw": local_quat0_arr,
        "k_lin": k_lin_arr,
        "d_lin": d_lin_arr,
        "k_rot": k_rot_arr,
        "d_rot": d_rot_arr,
        "tooth_mu": tooth_mu_arr,
        "table_mu": table_mu_arr,
    }
    env._d6_mount_startup_params = startup_params

    # If SunGearRuntimeState already exists (order safety), push startup params immediately
    existing_state: SunGearRuntimeState | None = getattr(env, "_sun_gear_state", None)
    if existing_state is not None:
        existing_state.load_startup_d6_params(startup_params)
