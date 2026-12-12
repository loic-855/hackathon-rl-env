# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset events and scene setter for the Forgis UR12e + Robotiq 2F-140 planetary gear cell."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import torch

from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
import isaaclab.utils.math as math_utils

from forgis.assets.gears import GEAR_KITS, GEAR_SIZES, GearSize, compute_sun_gear_scene_layout
from forgis.assets.ur12e_cell import (
    CARRIER_XY_RADIUS_M,
    PLATEAU_TOP_Z,
    TABLE_CENTER_XY,
    TCP_HEIGHT_OVER_TABLE_M,
    TOP_DOWN_WRIST_QUAT_XYZW,
    UR12E_ARM_JOINT_NAMES,
    WRIST_TO_TCP_Z_M,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObjectCollection
    from isaaclab.envs import ManagerBasedEnv


def _skew_symmetric(v: torch.Tensor) -> torch.Tensor:
    """Return batch of 3x3 skew-symmetric matrices ``[v]_x`` for ``v`` of shape ``(B, 3)``."""
    zero = torch.zeros_like(v[:, 0])
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    row0 = torch.stack((zero, -vz, vy), dim=-1)
    row1 = torch.stack((vz, zero, -vx), dim=-1)
    row2 = torch.stack((-vy, vx, zero), dim=-1)
    return torch.stack((row0, row1, row2), dim=1)


def _quat_from_yaw_xyzw(yaw: torch.Tensor) -> torch.Tensor:
    """Convert 1D yaw angles [rad] to XYZW unit quaternions of shape ``(B, 4)``."""
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack((zeros, zeros, torch.sin(half), torch.cos(half)), dim=-1)


def _dls_ik_step(jacobian: torch.Tensor, delta_pose: torch.Tensor, damping: float = 0.05) -> torch.Tensor:
    """Solve one damped-least-squares inverse-kinematics step ``dq = J^T (J J^T + lam^2 I)^-1 dx``."""
    j_t = jacobian.transpose(-2, -1)
    eye = torch.eye(6, device=jacobian.device, dtype=jacobian.dtype).unsqueeze(0)
    lhs = torch.bmm(jacobian, j_t) + (damping * damping) * eye
    sol = torch.linalg.solve(lhs, delta_pose.unsqueeze(-1))
    return torch.bmm(j_t, sol).squeeze(-1)


def set_finger_joint_pos_robotiq_2f140(
    joint_pos: torch.Tensor,
    row_indices: torch.Tensor | Sequence[int],
    finger_joint_groups: dict[str, list[int]],
    finger_angle_rad: float | torch.Tensor,
) -> None:
    """Set Robotiq 2F-140 mimic/knuckle/pad joints consistently for a target ``finger_joint`` angle."""
    q_val = finger_angle_rad.squeeze(-1) if isinstance(finger_angle_rad, torch.Tensor) else finger_angle_rad
    for j in finger_joint_groups["pos"]:
        joint_pos[row_indices, j] = q_val
    for j in finger_joint_groups["neg"]:
        joint_pos[row_indices, j] = -q_val
    for j in finger_joint_groups["zero"]:
        joint_pos[row_indices, j] = 0.0


class SunGearSceneSetter(ManagerTermBase):
    """Reset event that places the UR12e + Robotiq 2F-140 and a compatible planetary gear kit.

    On each reset of ``env_ids``:
    1. Selects a compatible gear size per environment from ``sizes`` (all 4 sizes by default:
       ``130mm`` red, ``140mm`` green, ``150mm`` black, ``160mm`` yellow).
    2. Solves vectorized damped-least-squares IK so the Robotiq 2F-140 TCP sits exactly
       ``tcp_height_over_table_m`` (45 mm) above the table at ``table_center_xy``, pointing down.
    3. Places the active carrier on the table with its center uniformly sampled inside a disk of
       radius ``carrier_xy_radius_m`` (10 mm) under the TCP.
    4. Places the 4 compatible planets seated on the carrier pegs, each with an independently
       randomized Z-rotation in ``[0, 2*pi)``.
    5. Places the compatible sun gear held in its middle at the achieved TCP, with an independently
       randomized Z-rotation in ``[0, 2*pi)``, and commands the gripper fingers closed onto it.
    6. Parks all inactive gear sizes cleanly on their staging positions behind the robot.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        params = cfg.params
        self.robot_cfg: SceneEntityCfg = params.get("robot_asset_cfg", SceneEntityCfg("robot"))
        self.gears_cfg: SceneEntityCfg = params.get("gears_asset_cfg", SceneEntityCfg("gears"))
        self.robot: Articulation = env.scene[self.robot_cfg.name]
        self.gears: RigidObjectCollection = env.scene[self.gears_cfg.name]

        self.sizes: tuple[GearSize, ...] = tuple(params.get("sizes", GEAR_SIZES))
        if not self.sizes:
            raise ValueError("SunGearSceneSetter requires at least one gear size in `sizes`.")
        for s in self.sizes:
            if s not in GEAR_KITS:
                raise ValueError(f"Unknown gear size '{s}'. Expected one of {GEAR_SIZES}.")

        self.table_center_xy: tuple[float, float] = tuple(params.get("table_center_xy", TABLE_CENTER_XY))
        self.table_top_z: float = float(params.get("table_top_z", PLATEAU_TOP_Z))
        self.tcp_height_over_table_m: float = float(params.get("tcp_height_over_table_m", TCP_HEIGHT_OVER_TABLE_M))
        self.carrier_xy_radius_m: float = float(params.get("carrier_xy_radius_m", CARRIER_XY_RADIUS_M))
        self.carrier_yaw_range: tuple[float, float] = tuple(params.get("carrier_yaw_range", (0.0, 0.0)))
        self.planet_settle_clearance_m: float = float(params.get("planet_settle_clearance_m", 0.0002))
        self.max_ik_iterations: int = int(params.get("max_ik_iterations", 40))
        self.ik_damping: float = float(params.get("ik_damping", 0.05))
        self.ik_max_step_rad: float = float(params.get("ik_max_step_rad", 0.25))

        # Resolve robot arm joints and wrist_3_link / finger pad bodies
        arm_ids, _ = self.robot.find_joints(list(UR12E_ARM_JOINT_NAMES), preserve_order=True)
        if len(arm_ids) != 6:
            raise RuntimeError(f"Expected 6 UR12e arm joints, found {len(arm_ids)}: {arm_ids}")
        self.arm_joint_ids: list[int] = list(arm_ids)
        self.arm_joint_ids_tensor = torch.tensor(self.arm_joint_ids, device=env.device, dtype=torch.long)

        eef_ids, _ = self.robot.find_bodies(["wrist_3_link"])
        if not eef_ids:
            raise RuntimeError("Could not find 'wrist_3_link' body on robot articulation.")
        self.eef_body_idx: int = int(eef_ids[0])
        # For fixed-base articulations, body_link_jacobian_w omits the root link
        self.jacobi_body_idx: int = self.eef_body_idx - 1 if self.robot.is_fixed_base else self.eef_body_idx

        self.pad_body_indices: list[int] = [
            idx
            for idx, name in enumerate(self.robot.body_names)
            if name in ("left_inner_finger", "right_inner_finger")
        ]

        # Classify Robotiq 2F-140 finger joints by name so joint ordering in USD never matters
        all_joint_ids, all_joint_names = self.robot.find_joints([".*"])
        self.all_joint_ids: list[int] = list(all_joint_ids)
        self.finger_joint_groups: dict[str, list[int]] = {"pos": [], "neg": [], "zero": []}
        for jid, jname in zip(all_joint_ids, all_joint_names):
            if jid in self.arm_joint_ids:
                continue
            if "inner_finger_pad_joint" in jname or "inner_knuckle_joint" in jname:
                self.finger_joint_groups["pos"].append(int(jid))
            elif "inner_finger_joint" in jname:
                self.finger_joint_groups["neg"].append(int(jid))
            elif "outer_finger_joint" in jname:
                self.finger_joint_groups["zero"].append(int(jid))
            elif "finger_joint" in jname or "outer_knuckle_joint" in jname:
                self.finger_joint_groups["pos"].append(int(jid))

        # Map each gear size -> body indices inside RigidObjectCollection
        body_name_to_idx = {name: idx for idx, name in enumerate(self.gears.body_names)}
        self.kit_body_indices: dict[GearSize, dict[str, object]] = {}
        for size in self.sizes:
            carrier_key = f"gear_{size}_carrier"
            sun_key = f"gear_{size}_sun"
            planet_keys = [f"gear_{size}_planet_{k}" for k in range(4)]
            missing = [k for k in [carrier_key, sun_key, *planet_keys] if k not in body_name_to_idx]
            if missing:
                raise RuntimeError(
                    f"Missing gear bodies in scene['{self.gears_cfg.name}'] for kit '{size}': {missing}. "
                    f"Available: {list(body_name_to_idx.keys())}"
                )
            self.kit_body_indices[size] = {
                "carrier": body_name_to_idx[carrier_key],
                "planets": [body_name_to_idx[k] for k in planet_keys],
                "sun": body_name_to_idx[sun_key],
            }

        # Pre-cached constant tensors
        self.target_tcp_local = torch.tensor(
            [self.table_center_xy[0], self.table_center_xy[1], self.table_top_z + self.tcp_height_over_table_m],
            device=env.device,
            dtype=torch.float32,
        )
        self.target_wrist_quat = torch.tensor(TOP_DOWN_WRIST_QUAT_XYZW, device=env.device, dtype=torch.float32)
        self.wrist_to_tcp_local = torch.tensor(
            [0.0, 0.0, WRIST_TO_TCP_Z_M], device=env.device, dtype=torch.float32
        )

        # Expose active kit tracking on env for observations, rewards, and debugging
        self.active_size_indices = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.active_sizes: list[GearSize] = [self.sizes[0]] * env.num_envs
        env._active_gear_size_indices = self.active_size_indices
        env._active_gear_sizes = self.active_sizes

    def _compute_tcp_pos_w(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return achieved TCP world position ``(B, 3)`` at the Robotiq 2F-140 rubber pad center.

        In ``Robotiq_2F_140_physics_edit.usd``, ``left_inner_finger`` / ``right_inner_finger`` body
        origins sit at the proximal knuckle (~25 mm below ``wrist_3_link``), while the actual rubber
        grasping pads sit at ``+0.215 m`` along ``wrist_3_link``'s local ``+Z`` axis.
        """
        eef_pos_w = self.robot.data.body_pos_w.torch[env_ids, self.eef_body_idx]
        eef_quat_w = self.robot.data.body_quat_w.torch[env_ids, self.eef_body_idx]
        offset = self.wrist_to_tcp_local.unsqueeze(0).expand(len(env_ids), -1)
        return eef_pos_w + math_utils.quat_apply(eef_quat_w, offset)

    def _solve_tcp_ik(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        target_tcp_w: torch.Tensor,
        grasp_angles: torch.Tensor,
    ) -> torch.Tensor:
        """Move UR12e arm so the Robotiq 2F-140 TCP reaches ``target_tcp_w`` pointing straight down."""
        num_reset = len(env_ids)
        row_arange = torch.arange(num_reset, device=env.device)

        # Start from elbow-up default seed pose + active kit grasp finger opening
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        set_finger_joint_pos_robotiq_2f140(joint_pos, row_arange, self.finger_joint_groups, grasp_angles)
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        target_quat = self.target_wrist_quat.unsqueeze(0).expand(num_reset, -1)
        limits = self.robot.data.joint_pos_limits.torch[env_ids][:, self.arm_joint_ids_tensor, :]
        joint_min = limits[:, :, 0]
        joint_max = limits[:, :, 1]
        base_dof_offset = int(self.robot.num_base_dofs)
        arm_dof_cols = self.arm_joint_ids_tensor + base_dof_offset

        for _ in range(self.max_ik_iterations):
            eef_pos_w = self.robot.data.body_pos_w.torch[env_ids, self.eef_body_idx]
            eef_quat_w = self.robot.data.body_quat_w.torch[env_ids, self.eef_body_idx]
            cur_tcp_w = self._compute_tcp_pos_w(env_ids)

            pos_err = target_tcp_w - cur_tcp_w
            q_err = math_utils.quat_mul(target_quat, math_utils.quat_conjugate(eef_quat_w))
            q_err = torch.where(q_err[:, 3:4] < 0.0, -q_err, q_err)
            rot_err = math_utils.axis_angle_from_quat(q_err)

            if (
                torch.max(torch.linalg.norm(pos_err, dim=-1)).item() < 1.0e-4
                and torch.max(torch.linalg.norm(rot_err, dim=-1)).item() < 1.0e-3
            ):
                break

            # Transfer wrist Jacobian to TCP via v_tcp = v_wrist - [r]_x * omega_wrist
            jacobians = self.robot.data.body_link_jacobian_w.torch
            j_wrist = jacobians[env_ids, self.jacobi_body_idx][:, :, arm_dof_cols]
            lever_r = cur_tcp_w - eef_pos_w
            j_v = j_wrist[:, 0:3, :] - torch.bmm(_skew_symmetric(lever_r), j_wrist[:, 3:6, :])
            j_tcp = torch.cat((j_v, j_wrist[:, 3:6, :]), dim=1)

            delta_pose = torch.cat((pos_err, rot_err), dim=-1)
            dq = _dls_ik_step(j_tcp, delta_pose, damping=self.ik_damping)
            dq = torch.clamp(dq, -self.ik_max_step_rad, self.ik_max_step_rad)

            arm_q = joint_pos[:, self.arm_joint_ids_tensor] + dq
            arm_q = torch.clamp(arm_q, joint_min, joint_max)
            joint_pos[:, self.arm_joint_ids_tensor] = arm_q

            self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
            self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        return joint_pos

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        robot_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        gears_asset_cfg: SceneEntityCfg = SceneEntityCfg("gears"),
        sizes: Sequence[GearSize] = GEAR_SIZES,
        table_center_xy: tuple[float, float] = TABLE_CENTER_XY,
        table_top_z: float = PLATEAU_TOP_Z,
        tcp_height_over_table_m: float = TCP_HEIGHT_OVER_TABLE_M,
        carrier_xy_radius_m: float = CARRIER_XY_RADIUS_M,
        carrier_yaw_range: tuple[float, float] = (0.0, 0.0),
        planet_settle_clearance_m: float = 0.0002,
        max_ik_iterations: int = 40,
        ik_damping: float = 0.05,
        ik_max_step_rad: float = 0.25,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
        else:
            env_ids = env_ids.to(device=env.device, dtype=torch.long)

        num_reset = len(env_ids)
        if num_reset == 0:
            return

        # 1. Sample active compatible gear size per environment
        sampled_idx = torch.randint(0, len(self.sizes), (num_reset,), device=env.device, dtype=torch.long)
        self.active_size_indices[env_ids] = sampled_idx
        for row_i, eid in enumerate(env_ids.tolist()):
            self.active_sizes[eid] = self.sizes[int(sampled_idx[row_i].item())]

        grasp_table = torch.tensor(
            [GEAR_KITS[s].hand_grasp_joint_rad for s in self.sizes], device=env.device, dtype=torch.float32
        )
        close_table = torch.tensor(
            [GEAR_KITS[s].hand_close_joint_rad for s in self.sizes], device=env.device, dtype=torch.float32
        )
        grasp_angles = grasp_table[sampled_idx]
        close_angles = close_table[sampled_idx]

        # 2. Solve IK so robot TCP is exactly 45 mm over the table at the table center
        env_origins = env.scene.env_origins[env_ids]
        target_tcp_w = env_origins + self.target_tcp_local.unsqueeze(0)
        joint_pos = self._solve_tcp_ik(env, env_ids, target_tcp_w, grasp_angles)
        achieved_tcp_w = self._compute_tcp_pos_w(env_ids)

        # 3. Start all gears from their default staging poses behind the robot (zero velocity)
        body_poses = self.gears.data.default_body_pose.torch[env_ids].clone()
        body_poses[:, :, 0:3] = body_poses[:, :, 0:3] + env_origins.unsqueeze(1)
        body_vels = torch.zeros(
            (num_reset, len(self.gears.body_names), 6), device=env.device, dtype=torch.float32
        )

        # 4. Sample carrier center uniformly inside a 10 mm radius disk under the TCP
        r_disk = self.carrier_xy_radius_m * torch.sqrt(torch.rand(num_reset, device=env.device))
        theta_disk = (2.0 * math.pi) * torch.rand(num_reset, device=env.device)
        carrier_x = env_origins[:, 0] + self.table_center_xy[0] + r_disk * torch.cos(theta_disk)
        carrier_y = env_origins[:, 1] + self.table_center_xy[1] + r_disk * torch.sin(theta_disk)
        carrier_z = env_origins[:, 2] + self.table_top_z

        c_lo, c_hi = self.carrier_yaw_range
        carrier_yaw = c_lo + (c_hi - c_lo) * torch.rand(num_reset, device=env.device)
        carrier_quat = _quat_from_yaw_xyzw(carrier_yaw)
        cos_cy = torch.cos(carrier_yaw)
        sin_cy = torch.sin(carrier_yaw)

        # Independent uniform [0, 2*pi) Z-rotations for the 4 planets and the held sun gear
        planet_yaws = (2.0 * math.pi) * torch.rand((num_reset, 4), device=env.device)
        sun_yaw = (2.0 * math.pi) * torch.rand(num_reset, device=env.device)
        sun_quat = _quat_from_yaw_xyzw(sun_yaw)

        # 5. Populate active kit carrier, 4 planets on pegs, and held sun gear in gripper middle
        for size_i, size in enumerate(self.sizes):
            mask = sampled_idx == size_i
            if not torch.any(mask):
                continue
            spec = GEAR_KITS[size]
            idxs = self.kit_body_indices[size]
            c_idx = int(idxs["carrier"])  # type: ignore[arg-type]
            s_idx = int(idxs["sun"])  # type: ignore[arg-type]
            p_idxs: list[int] = idxs["planets"]  # type: ignore[assignment]

            # Carrier on table inside 10 mm disk under TCP
            body_poses[mask, c_idx, 0] = carrier_x[mask]
            body_poses[mask, c_idx, 1] = carrier_y[mask]
            body_poses[mask, c_idx, 2] = carrier_z[mask]
            body_poses[mask, c_idx, 3:7] = carrier_quat[mask]

            # 4 compatible planets seated on the carrier pegs with randomized Z-rotation
            for k, p_idx in enumerate(p_idxs):
                px, py = spec.peg_local_xy[k]
                wx = carrier_x[mask] + cos_cy[mask] * px - sin_cy[mask] * py
                wy = carrier_y[mask] + sin_cy[mask] * px + cos_cy[mask] * py
                wz = carrier_z[mask] + spec.planet_seat_z_m + self.planet_settle_clearance_m
                body_poses[mask, p_idx, 0] = wx
                body_poses[mask, p_idx, 1] = wy
                body_poses[mask, p_idx, 2] = wz
                body_poses[mask, p_idx, 3:7] = _quat_from_yaw_xyzw(planet_yaws[mask, k])

            # Compatible sun gear held in its middle at the gripper TCP with randomized Z-rotation
            body_poses[mask, s_idx, 0] = achieved_tcp_w[mask, 0]
            body_poses[mask, s_idx, 1] = achieved_tcp_w[mask, 1]
            body_poses[mask, s_idx, 2] = achieved_tcp_w[mask, 2] - spec.gear_half_height_m
            body_poses[mask, s_idx, 3:7] = sun_quat[mask]

        self.gears.write_body_pose_to_sim_index(body_poses=body_poses, env_ids=env_ids)
        self.gears.write_body_velocity_to_sim_index(body_velocities=body_vels, env_ids=env_ids)

        # 6. Command arm to hold IK pose and close Robotiq 2F-140 fingers onto the sun gear
        row_arange = torch.arange(num_reset, device=env.device)
        target_joint_pos = joint_pos.clone()
        set_finger_joint_pos_robotiq_2f140(target_joint_pos, row_arange, self.finger_joint_groups, close_angles)
        zero_vel = torch.zeros_like(target_joint_pos)
        self.robot.set_joint_position_target_index(
            target=target_joint_pos, joint_ids=self.all_joint_ids, env_ids=env_ids
        )
        self.robot.set_joint_velocity_target_index(
            target=zero_vel, joint_ids=self.all_joint_ids, env_ids=env_ids
        )
