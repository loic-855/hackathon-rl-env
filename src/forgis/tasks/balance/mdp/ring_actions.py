# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""4-DoF concentric ring-center Cartesian delta + force-ceiling + DLS IK action term."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from forgis.assets.ur12e_cell import TOP_DOWN_WRIST_QUAT_XYZW, UR12E_ARM_JOINT_NAMES

from .d6_mount import (
    axis_angle_from_quat_xyzw,
    dls_ik_step,
    quat_apply_xyzw,
    quat_conj_xyzw,
    quat_from_yaw_xyzw,
    quat_mul_xyzw,
    resolve_env_ids,
    set_robot_targets,
    skew_symmetric,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


class RingCartesianServoAction(ActionTerm):
    """Applies ``[dx, dy, dz, dyaw]`` concentrically around the ring center and maps to rim TCP DLS IK."""

    cfg: RingCartesianServoActionCfg
    _asset: Articulation

    def __init__(self, cfg: RingCartesianServoActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        dev = self.device

        arm_ids, _ = self._asset.find_joints(list(cfg.arm_joint_names), preserve_order=True)
        if len(arm_ids) != 6:
            raise RuntimeError(f"Expected 6 UR12e arm joints, found {len(arm_ids)}: {arm_ids}")
        self._arm_joint_ids: list[int] = list(arm_ids)
        self._arm_joint_ids_t = torch.tensor(self._arm_joint_ids, device=dev, dtype=torch.long)
        self._arm_dof_cols = self._arm_joint_ids_t + int(self._asset.num_base_dofs)

        eef_ids, _ = self._asset.find_bodies([cfg.eef_body_name])
        if len(eef_ids) != 1:
            raise RuntimeError(f"Expected 1 body '{cfg.eef_body_name}', found {eef_ids}")
        self._jacobi_body_idx = int(eef_ids[0]) - 1 if self._asset.is_fixed_base else int(eef_ids[0])

        self._raw_actions = torch.zeros((self.num_envs, 4), device=dev)
        self._processed_actions = torch.zeros((self.num_envs, 4), device=dev)
        self._min_delay = int(cfg.min_delay_steps)
        self._max_delay = int(cfg.max_delay_steps)
        self._action_queue = torch.zeros((self.num_envs, self._max_delay + 1, 4), device=dev)
        self._delay_steps = torch.full((self.num_envs,), self._min_delay, device=dev, dtype=torch.long)
        self._env_arange = torch.arange(self.num_envs, device=dev, dtype=torch.long)

        self._target_arm_q = self._asset.data.default_joint_pos.torch[:, self._arm_joint_ids_t].clone()
        self._target_arm_qd = torch.zeros((self.num_envs, 6), device=dev)

        limits = self._asset.data.joint_pos_limits.torch[:, self._arm_joint_ids_t, :]
        self._q_min = limits[:, :, 0] + cfg.joint_limit_margin_rad
        self._q_max = limits[:, :, 1] - cfg.joint_limit_margin_rad
        self._top_down_quat = torch.tensor(TOP_DOWN_WRIST_QUAT_XYZW, device=dev).expand(self.num_envs, 4)
        self._lam2_eye6 = (cfg.ik_damping**2) * torch.eye(6, device=dev).unsqueeze(0)
        self._max_dq = min(cfg.max_joint_vel_rad_s * float(env.step_dt), cfg.max_joint_lead_rad)

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = resolve_env_ids(env_ids, self._env_arange)
        if len(ids) == 0:
            return

        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._action_queue[ids] = 0.0
        self._delay_steps[ids] = torch.randint(self._min_delay, self._max_delay + 1, (len(ids),), device=self.device)

        state = self._env.ring_gear_state
        state.action_delay_steps[ids] = self._delay_steps[ids]
        state.force_clamped_step[ids] = False
        self._target_arm_q[ids] = self._asset.data.joint_pos.torch[ids][:, self._arm_joint_ids_t]

    def process_actions(self, actions: torch.Tensor) -> None:
        clipped = actions.clamp(-1.0, 1.0)
        self._raw_actions.copy_(clipped)

        for k in range(self._max_delay, 0, -1):
            self._action_queue[:, k].copy_(self._action_queue[:, k - 1])
        self._action_queue[:, 0].copy_(clipped)
        a_exec = self._action_queue[self._env_arange, self._delay_steps]
        self._processed_actions.copy_(a_exec)

        state = self._env.ring_gear_state
        eef_pos_w = state.eef_pos_w
        eef_quat_w = state.eef_quat_w
        cur_tcp_w = state.tcp_pos_w
        cur_ring_c_w = state.ring_center_from_tcp_w
        wrench_ema = state.wrench_ema_w

        # 1. Scale 4-DoF ring-center action
        dx = a_exec[:, 0] * self.cfg.xy_scale_m
        dy = a_exec[:, 1] * self.cfg.xy_scale_m
        dz = torch.where(
            a_exec[:, 2] >= 0.0, a_exec[:, 2] * self.cfg.z_up_scale_m, a_exec[:, 2] * self.cfg.z_down_scale_m
        )
        dyaw = a_exec[:, 3] * self.cfg.yaw_scale_rad

        # 2. Loose-carrier-safe axial & lateral force ceilings
        fz_excess = (wrench_ema[:, 2] - self.cfg.fz_max_n).clamp(min=0.0)
        fz_clamped = fz_excess > 0.0
        dz_safe = torch.where(fz_clamped, dz.clamp(min=0.0), dz) + (
            self.cfg.backoff_gain_m_per_n * fz_excess
        ).clamp(max=self.cfg.max_backoff_m)

        fxy = wrench_ema[:, :2]
        fxy_norm = torch.linalg.norm(fxy, dim=-1)
        fxy_excess = (fxy_norm - self.cfg.fxy_max_n).clamp(min=0.0)
        fxy_clamped = fxy_excess > 0.0
        f_hat = fxy / fxy_norm.clamp(min=1.0e-6).unsqueeze(-1)
        dxy = torch.stack((dx, dy), dim=-1)
        proj = (dxy * f_hat).sum(dim=-1, keepdim=True)
        dxy_stripped = torch.where(proj < 0.0, dxy - proj * f_hat, dxy)
        backoff_xy = (0.5 * self.cfg.backoff_gain_m_per_n * fxy_excess).clamp(max=self.cfg.max_backoff_m).unsqueeze(-1)
        dxy_safe = torch.where(fxy_clamped.unsqueeze(-1), dxy_stripped + backoff_xy * f_hat, dxy)

        state.force_clamped_step = fz_clamped | fxy_clamped

        # 3. Concentric ring-center target clamped to workspace box, then mapped back to rim TCP
        p_ring_des = cur_ring_c_w + torch.cat((dxy_safe, dz_safe.unsqueeze(-1)), dim=-1)
        xy_box = self.cfg.workspace_xy_limit_m
        p_ring_xy = torch.clamp(
            p_ring_des[:, :2], state.p_goal_est_w[:, :2] - xy_box, state.p_goal_est_w[:, :2] + xy_box
        )
        p_ring_z = torch.clamp(
            p_ring_des[:, 2],
            state.table_z_w + self.cfg.workspace_z_min_over_table_m,
            state.table_z_w + self.cfg.workspace_z_max_over_table_m,
        )
        p_ring_des = torch.cat((p_ring_xy, p_ring_z.unsqueeze(-1)), dim=-1)

        # Rotate the rim lever arm (cur_tcp_w - cur_ring_c_w) by dyaw so ring spins purely concentrically
        r_pinch_w = cur_tcp_w - cur_ring_c_w
        p_tcp_des_w = p_ring_des + quat_apply_xyzw(quat_from_yaw_xyzw(dyaw), r_pinch_w)
        q_des_w = quat_mul_xyzw(quat_from_yaw_xyzw(state.wrist_yaw_now + dyaw), self._top_down_quat)

        # 4. 1-step DLS differential IK at TCP with cell.servo() speed & limit clamps
        pos_err = p_tcp_des_w - cur_tcp_w
        rot_err = axis_angle_from_quat_xyzw(quat_mul_xyzw(q_des_w, quat_conj_xyzw(eef_quat_w)))

        j_wrist = self._asset.data.body_link_jacobian_w.torch[:, self._jacobi_body_idx][:, :, self._arm_dof_cols]
        j_v = j_wrist[:, 0:3, :] - torch.bmm(skew_symmetric(cur_tcp_w - eef_pos_w), j_wrist[:, 3:6, :])
        j_tcp = torch.cat((j_v, j_wrist[:, 3:6, :]), dim=1)

        dq = dls_ik_step(j_tcp, torch.cat((pos_err, rot_err), dim=-1), self._lam2_eye6)
        dq = dq.clamp(-self._max_dq, self._max_dq)
        q_curr = self._asset.data.joint_pos.torch[:, self._arm_joint_ids_t]
        self._target_arm_q = torch.clamp(q_curr + dq, self._q_min, self._q_max)

    def apply_actions(self) -> None:
        set_robot_targets(self._asset, self._target_arm_q, self._target_arm_qd, self._arm_joint_ids, self._env_arange)
        self._env.ring_gear_state.record_substep(self._env.common_step_counter)


@configclass
class RingCartesianServoActionCfg(ActionTermCfg):
    """Configuration for :class:`RingCartesianServoAction`."""

    class_type: type[ActionTerm] = RingCartesianServoAction
    asset_name: str = "robot"
    arm_joint_names: tuple[str, ...] = UR12E_ARM_JOINT_NAMES
    eef_body_name: str = "wrist_3_link"

    # Tighter per-step scales for 0.50 mm radial clearance & ±0.24-0.30 deg ring angular window
    xy_scale_m: float = 0.0010
    z_down_scale_m: float = 0.0015
    z_up_scale_m: float = 0.0012
    yaw_scale_rad: float = math.radians(1.5)

    # Loose-carrier-safe force ceilings
    fz_max_n: float = 18.0
    fxy_max_n: float = 8.0
    backoff_gain_m_per_n: float = 0.00025
    max_backoff_m: float = 0.0012

    # Workspace box on ring bottom center relative to p_goal_est and table top
    workspace_xy_limit_m: float = 0.020
    workspace_z_min_over_table_m: float = 0.004
    workspace_z_max_over_table_m: float = 0.045

    # Differential IK & cell.servo() limits
    ik_damping: float = 0.05
    max_joint_vel_rad_s: float = 0.35
    max_joint_lead_rad: float = 0.08
    joint_limit_margin_rad: float = 0.05

    # Randomized servo latency queue (1-2 steps = 50-100 ms at 20 Hz)
    min_delay_steps: int = 1
    max_delay_steps: int = 2
