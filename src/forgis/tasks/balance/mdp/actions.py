# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared 4-DoF Cartesian delta + force-ceiling + DLS IK action term matching UR12e ``cell.servo()``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import numpy as np

from forgis.assets.ur12e_cell import TOP_DOWN_WRIST_QUAT_XYZW, UR12E_ARM_JOINT_NAMES, WRIST_TO_TCP_Z_M

if TYPE_CHECKING:
    import torch

    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


# ---------------------------------------------------------------------------
# Pure-NumPy reference helpers (offline unit-testable & reusable on real cell)
# ---------------------------------------------------------------------------


def scale_cartesian_action_np(
    action: np.ndarray,
    *,
    xy_scale_m: float = 0.0015,
    z_down_scale_m: float = 0.0020,
    z_up_scale_m: float = 0.0015,
    yaw_scale_rad: float = math.radians(4.5),
) -> tuple[np.ndarray, float]:
    """Map normalized 4-DoF policy action ``a in [-1, 1]^4`` to ``(delta_xyz [m], delta_yaw [rad])``."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    dx = float(a[0]) * xy_scale_m
    dy = float(a[1]) * xy_scale_m
    dz = float(a[2]) * (z_up_scale_m if a[2] >= 0.0 else z_down_scale_m)
    dyaw = float(a[3]) * yaw_scale_rad
    return np.array([dx, dy, dz], dtype=np.float64), dyaw


def apply_force_ceiling_np(
    delta_xyz: np.ndarray,
    wrench_tared_6d: np.ndarray,
    *,
    fz_max_n: float = 18.0,
    fxy_max_n: float = 8.0,
    backoff_gain_m_per_n: float = 0.00025,
    max_backoff_m: float = 0.0015,
) -> tuple[np.ndarray, bool]:
    """Enforce loose-carrier-safe axial & lateral force ceilings on Cartesian deltas.

    Sign convention (matches ``cell.state()["wrench"]``):
    - Pressing downward (``dz < 0``) creates positive upward reaction ``Fz > 0``.
    - Pushing laterally into a contact creates opposing reaction ``Fxy`` with ``dot(dxy, Fxy) < 0``.
    """
    out = np.array(delta_xyz, dtype=np.float64, copy=True)
    f = np.asarray(wrench_tared_6d[:3], dtype=np.float64)
    clamped = False

    # Axial upward contact ceiling: block further downward motion and back off gently
    fz_up = float(f[2])
    if fz_up > fz_max_n:
        clamped = True
        if out[2] < 0.0:
            out[2] = 0.0
        backoff_z = min(backoff_gain_m_per_n * (fz_up - fz_max_n), max_backoff_m)
        out[2] += backoff_z

    # Lateral contact ceiling: strip component pushing further into the obstacle + gentle compliance backoff
    fxy = f[:2]
    fxy_norm = float(np.linalg.norm(fxy))
    if fxy_norm > fxy_max_n:
        clamped = True
        f_hat = fxy / fxy_norm
        proj = float(np.dot(out[:2], f_hat))
        if proj < 0.0:
            out[:2] -= proj * f_hat
        backoff_xy = min(0.5 * backoff_gain_m_per_n * (fxy_norm - fxy_max_n), max_backoff_m)
        out[:2] += backoff_xy * f_hat

    return out, clamped


def dls_ik_step_np(
    jacobian_6x6: np.ndarray,
    delta_pose_6: np.ndarray,
    *,
    damping: float = 0.05,
    max_dq_rad: float = 0.0175,
) -> np.ndarray:
    """Single damped-least-squares differential IK step with per-joint speed cap."""
    j = np.asarray(jacobian_6x6, dtype=np.float64)
    e = np.asarray(delta_pose_6, dtype=np.float64)
    lhs = j @ j.T + (damping * damping) * np.eye(6, dtype=np.float64)
    dq = j.T @ np.linalg.solve(lhs, e)
    return np.clip(dq, -max_dq_rad, max_dq_rad)


# ---------------------------------------------------------------------------
# Isaac Lab 3.0 ActionTerm & Config (lazy-safe before SimulationApp launches)
# ---------------------------------------------------------------------------

try:
    from isaaclab.managers import ActionTerm, ActionTermCfg
    from isaaclab.utils import configclass
except ImportError:  # pragma: no cover - offline pure-NumPy test environments without Isaac Lab
    ActionTerm = object  # type: ignore[assignment,misc]
    ActionTermCfg = object  # type: ignore[assignment,misc]

    def configclass(cls):  # type: ignore[misc]
        return cls


class CartesianServoAction(ActionTerm):
    """4-DoF task-frame Cartesian delta controller mirroring ``cell.servo()`` latency, force ceiling, and DLS IK.

    Action ``a = [dx, dy, dz, dyaw] in [-1, 1]^4``:
    - Buffered through a per-episode randomized 1-2 step latency queue (50-100 ms at 20 Hz).
    - Anchored to the **current** TCP pose on each policy tick (anti-windup during contact).
    - Protected by a workspace safety box around ``p_goal_est`` and loose-carrier-safe force ceilings
      (``Fz <= 18 N``, ``||Fxy|| <= 8 N``).
    - Mapped to joint targets via 1-step DLS Differential IK capped strictly below ``cell.servo()``'s
      ``0.5 rad/s`` velocity limit (default ``0.35 rad/s``).
    """

    cfg: CartesianServoActionCfg
    _asset: Articulation

    def __init__(self, cfg: CartesianServoActionCfg, env: ManagerBasedEnv) -> None:
        import torch

        super().__init__(cfg, env)

        arm_ids, _ = self._asset.find_joints(list(cfg.arm_joint_names), preserve_order=True)
        if len(arm_ids) != 6:
            raise RuntimeError(f"CartesianServoAction expected 6 UR12e arm joints, found {len(arm_ids)}: {arm_ids}")
        self._arm_joint_ids: list[int] = list(arm_ids)
        self._arm_joint_ids_t = torch.tensor(self._arm_joint_ids, device=self.device, dtype=torch.long)
        self._arm_dof_cols = self._arm_joint_ids_t + int(self._asset.num_base_dofs)

        eef_ids, _ = self._asset.find_bodies([cfg.eef_body_name])
        if not eef_ids:
            raise RuntimeError(f"CartesianServoAction could not find body '{cfg.eef_body_name}'.")
        self._eef_body_idx: int = int(eef_ids[0])
        self._jacobi_body_idx: int = self._eef_body_idx - 1 if self._asset.is_fixed_base else self._eef_body_idx

        self._raw_actions = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        self._processed_actions = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)

        self._max_delay = max(0, int(cfg.max_delay_steps))
        self._min_delay = max(0, min(int(cfg.min_delay_steps), self._max_delay))
        self._action_queue = torch.zeros(
            (self.num_envs, self._max_delay + 1, 4), device=self.device, dtype=torch.float32
        )
        self._delay_steps = torch.full((self.num_envs,), self._min_delay, device=self.device, dtype=torch.long)
        self._env_arange = torch.arange(self.num_envs, device=self.device, dtype=torch.long)

        self._target_arm_q = torch.zeros((self.num_envs, 6), device=self.device, dtype=torch.float32)
        self._target_arm_qd = torch.zeros((self.num_envs, 6), device=self.device, dtype=torch.float32)
        self._target_initialized = False

        self._top_down_quat = torch.tensor(TOP_DOWN_WRIST_QUAT_XYZW, device=self.device, dtype=torch.float32)
        self._wrist_to_tcp_local = torch.tensor([0.0, 0.0, WRIST_TO_TCP_Z_M], device=self.device, dtype=torch.float32)
        self._control_dt = float(env.step_dt) if hasattr(env, "step_dt") else float(cfg.control_dt_fallback_s)

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        import torch

        from .d6_mount import as_torch

        if env_ids is None:
            ids = self._env_arange
        elif isinstance(env_ids, slice):
            ids = self._env_arange[env_ids]
        elif isinstance(env_ids, torch.Tensor):
            ids = env_ids.to(device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(list(env_ids), device=self.device, dtype=torch.long)

        if len(ids) == 0:
            return

        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._action_queue[ids] = 0.0

        if self._max_delay > self._min_delay:
            self._delay_steps[ids] = torch.randint(
                self._min_delay, self._max_delay + 1, (len(ids),), device=self.device, dtype=torch.long
            )
        else:
            self._delay_steps[ids] = self._min_delay

        # Sync delay tensor onto shared runtime state (for privileged critic)
        state = getattr(self._env, "_sun_gear_state", None)
        if state is not None:
            state.action_delay_steps[ids] = self._delay_steps[ids]
            state.force_clamped_step[ids] = False

        # Anchor hold target to current reset joint positions
        q_all = as_torch(self._asset.data.joint_pos)
        self._target_arm_q[ids] = q_all[ids][:, self._arm_joint_ids_t]
        self._target_initialized = True

    def process_actions(self, actions: torch.Tensor) -> None:
        import torch

        from .d6_mount import (
            as_torch,
            axis_angle_from_quat_xyzw,
            quat_apply_xyzw,
            quat_conj_xyzw,
            quat_from_yaw_xyzw,
            quat_mul_xyzw,
            yaw_from_quat_xyzw,
        )
        from .events import _dls_ik_step, _skew_symmetric

        clipped = torch.clamp(actions, -1.0, 1.0)
        self._raw_actions[:] = clipped

        # Shift latency queue (index 0 = newest, index k = k steps old)
        if self._max_delay > 0:
            self._action_queue[:, 1:, :] = self._action_queue[:, :-1, :].clone()
        self._action_queue[:, 0, :] = clipped
        a_exec = self._action_queue[self._env_arange, self._delay_steps]
        self._processed_actions[:] = a_exec

        # Read current wrist & TCP state plus latest tared EMA wrench
        state = getattr(self._env, "_sun_gear_state", None)
        if state is not None:
            state.refresh(self._env)
            eef_pos_w = state.eef_pos_w
            eef_quat_w = state.eef_quat_w
            cur_tcp_w = state.tcp_pos_w
            cur_yaw = state.wrist_yaw_now
            wrench_ema = state.wrench_ema_w
            goal_est_w = state.p_goal_est_w
            table_z_w = state.table_z_w
        else:
            eef_pos_w = as_torch(self._asset.data.body_pos_w)[:, self._eef_body_idx]
            eef_quat_w = as_torch(self._asset.data.body_quat_w)[:, self._eef_body_idx]
            cur_tcp_w = eef_pos_w + quat_apply_xyzw(
                eef_quat_w, self._wrist_to_tcp_local.unsqueeze(0).expand(self.num_envs, -1)
            )
            q_up = quat_mul_xyzw(eef_quat_w, quat_conj_xyzw(self._top_down_quat.unsqueeze(0).expand(self.num_envs, -1)))
            cur_yaw = yaw_from_quat_xyzw(q_up)
            wrench_ema = torch.zeros((self.num_envs, 6), device=self.device, dtype=torch.float32)
            goal_est_w = cur_tcp_w
            table_z_w = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # 1. Scale 4-DoF action into task-frame deltas
        dx = a_exec[:, 0] * self.cfg.xy_scale_m
        dy = a_exec[:, 1] * self.cfg.xy_scale_m
        dz = torch.where(
            a_exec[:, 2] >= 0.0, a_exec[:, 2] * self.cfg.z_up_scale_m, a_exec[:, 2] * self.cfg.z_down_scale_m
        )
        dyaw = a_exec[:, 3] * self.cfg.yaw_scale_rad
        delta_xyz = torch.stack((dx, dy, dz), dim=-1)

        # 2. Loose-carrier-safe force ceiling & backoff
        fz_up = wrench_ema[:, 2]
        fz_excess = (fz_up - self.cfg.fz_max_n).clamp(min=0.0)
        fz_clamped = fz_excess > 0.0
        dz_safe = torch.where(fz_clamped, delta_xyz[:, 2].clamp(min=0.0), delta_xyz[:, 2])
        dz_safe = dz_safe + (self.cfg.backoff_gain_m_per_n * fz_excess).clamp(max=self.cfg.max_backoff_m)

        fxy = wrench_ema[:, :2]
        fxy_norm = torch.linalg.norm(fxy, dim=-1)
        fxy_excess = (fxy_norm - self.cfg.fxy_max_n).clamp(min=0.0)
        fxy_clamped = fxy_excess > 0.0
        f_hat = fxy / fxy_norm.clamp(min=1.0e-6).unsqueeze(-1)
        dxy = delta_xyz[:, :2]
        proj = (dxy * f_hat).sum(dim=-1, keepdim=True)
        dxy_stripped = torch.where(proj < 0.0, dxy - proj * f_hat, dxy)
        backoff_xy = (0.5 * self.cfg.backoff_gain_m_per_n * fxy_excess).clamp(max=self.cfg.max_backoff_m).unsqueeze(-1)
        dxy_safe = torch.where(fxy_clamped.unsqueeze(-1), dxy_stripped + backoff_xy * f_hat, dxy)

        delta_xyz_safe = torch.cat((dxy_safe, dz_safe.unsqueeze(-1)), dim=-1)
        if state is not None:
            state.force_clamped_step = fz_clamped | fxy_clamped

        # 3. Current-pose-relative Cartesian target (anti-windup) + workspace safety box
        p_des_w = cur_tcp_w + delta_xyz_safe
        xy_box = self.cfg.workspace_xy_limit_m
        p_des_xy = torch.clamp(p_des_w[:, :2], goal_est_w[:, :2] - xy_box, goal_est_w[:, :2] + xy_box)
        z_min = table_z_w + self.cfg.workspace_z_min_over_table_m
        z_max = table_z_w + self.cfg.workspace_z_max_over_table_m
        p_des_z = torch.clamp(p_des_w[:, 2], z_min, z_max)
        p_des_w = torch.cat((p_des_xy, p_des_z.unsqueeze(-1)), dim=-1)

        # Lock roll/pitch straight down; increment base-frame yaw
        yaw_des = cur_yaw + dyaw
        q_yaw = quat_from_yaw_xyzw(yaw_des)
        q_des_w = quat_mul_xyzw(q_yaw, self._top_down_quat.unsqueeze(0).expand(self.num_envs, -1))

        # 4. 1-Step DLS Differential IK transferred to TCP
        pos_err = p_des_w - cur_tcp_w
        q_err = quat_mul_xyzw(q_des_w, quat_conj_xyzw(eef_quat_w))
        rot_err = axis_angle_from_quat_xyzw(q_err)

        jacobians = as_torch(self._asset.data.body_link_jacobian_w)
        j_wrist = jacobians[:, self._jacobi_body_idx][:, :, self._arm_dof_cols]
        lever_r = cur_tcp_w - eef_pos_w
        j_v = j_wrist[:, 0:3, :] - torch.bmm(_skew_symmetric(lever_r), j_wrist[:, 3:6, :])
        j_tcp = torch.cat((j_v, j_wrist[:, 3:6, :]), dim=1)

        delta_pose = torch.cat((pos_err, rot_err), dim=-1)
        dq = _dls_ik_step(j_tcp, delta_pose, damping=self.cfg.ik_damping)

        # Strict joint speed cap matching cell.servo() (<= 0.35 rad/s, <= 0.1 rad lead)
        max_dq = min(self.cfg.max_joint_vel_rad_s * self._control_dt, self.cfg.max_joint_lead_rad)
        dq = torch.clamp(dq, -max_dq, max_dq)

        q_curr = as_torch(self._asset.data.joint_pos)[:, self._arm_joint_ids_t]
        limits = as_torch(self._asset.data.joint_pos_limits)[:, self._arm_joint_ids_t, :]
        q_min = limits[:, :, 0] + self.cfg.joint_limit_margin_rad
        q_max = limits[:, :, 1] - self.cfg.joint_limit_margin_rad

        self._target_arm_q = torch.clamp(q_curr + dq, q_min, q_max)
        self._target_initialized = True

    def apply_actions(self) -> None:
        from .events import _set_robot_targets

        if self._target_initialized:
            _set_robot_targets(
                self._asset,
                self._target_arm_q,
                self._target_arm_qd,
                self._arm_joint_ids,
                self._env_arange,
            )

        state = getattr(self._env, "_sun_gear_state", None)
        if state is not None:
            state.record_substep(int(getattr(self._env, "common_step_counter", 0)))


@configclass
class CartesianServoActionCfg(ActionTermCfg):
    """Configuration for :class:`CartesianServoAction`."""

    class_type: type[ActionTerm] = CartesianServoAction
    asset_name: str = "robot"
    arm_joint_names: tuple[str, ...] = UR12E_ARM_JOINT_NAMES
    eef_body_name: str = "wrist_3_link"

    # Per-step Cartesian delta bounds at 20 Hz (dt = 0.05 s)
    xy_scale_m: float = 0.0015  # ±1.5 mm (30 mm/s max — gentle on 165-290 g loose carrier)
    z_down_scale_m: float = 0.0020  # -2.0 mm/step downward
    z_up_scale_m: float = 0.0015  # +1.5 mm/step upward backoff
    yaw_scale_rad: float = math.radians(4.5)  # ±4.5 deg/step tooth-phase search

    # Loose-carrier-safe force ceilings
    fz_max_n: float = 18.0
    fxy_max_n: float = 8.0
    backoff_gain_m_per_n: float = 0.00025
    max_backoff_m: float = 0.0015

    # Workspace safety box relative to p_goal_est and table top
    workspace_xy_limit_m: float = 0.018
    workspace_z_min_over_table_m: float = 0.011
    workspace_z_max_over_table_m: float = 0.052

    # Differential IK & cell.servo() limits
    ik_damping: float = 0.05
    max_joint_vel_rad_s: float = 0.35
    max_joint_lead_rad: float = 0.08
    joint_limit_margin_rad: float = 0.05
    control_dt_fallback_s: float = 0.05

    # Randomized servo latency queue (1-2 steps = 50-100 ms at 20 Hz)
    min_delay_steps: int = 1
    max_delay_steps: int = 2
