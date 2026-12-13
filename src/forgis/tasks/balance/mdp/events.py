# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset events and scene setter for the Forgis UR12e + Robotiq 2F-140 planetary gear cell."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Sequence

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from forgis.assets.gears import GEAR_KITS, GEAR_SIZES, GearSize, compute_sun_gear_scene_layout
from forgis.assets.ur12e_cell import (
    CARRIER_XY_RADIUS_M,
    INSIDE_GRASP_EXPAND_JOINT_RAD,
    INSIDE_GRASP_INIT_JOINT_RAD,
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

_ENV_INDEX_RE = re.compile(r"/env_(\d+)/")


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


def _set_robot_targets(
    robot: Articulation,
    target_pos: torch.Tensor,
    target_vel: torch.Tensor,
    joint_ids: Sequence[int],
    env_ids: torch.Tensor,
) -> None:
    """Write joint position and velocity targets using Isaac Lab 3.0's non-deprecated API."""
    if hasattr(robot, "actuators") and hasattr(robot.actuators, "target_command"):
        cmd = robot.actuators.target_command
        cmd.set_position_index(value=target_pos, joint_ids=joint_ids, env_ids=env_ids)
        cmd.set_velocity_index(value=target_vel, joint_ids=joint_ids, env_ids=env_ids)
    else:
        robot.set_joint_position_target_index(target=target_pos, joint_ids=joint_ids, env_ids=env_ids)
        robot.set_joint_velocity_target_index(target=target_vel, joint_ids=joint_ids, env_ids=env_ids)


class SunGearSceneSetter(ManagerTermBase):
    """Reset event that sets up the UR12e + inside-out Robotiq 2F-140 and active compatible gear kit.

    Only the active compatible kit for each environment is spawned (zero unused gears on the side).
    On each reset of ``env_ids``:
    1. Solves vectorized damped-least-squares IK so the slim pink inside-out Robotiq 2F-140 TCP sits
       exactly ``tcp_height_over_table_m`` (45 mm) above the table at ``table_center_xy``, pointing
       straight down, with fingers initially closed inside the uniform ``Ø 22 mm`` central bore.
    2. Places the active carrier on the table with its center uniformly sampled inside a disk of
       radius ``carrier_xy_radius_m`` (10 mm) under the TCP.
    3. Places the 4 compatible planets seated on the carrier pegs, each with an independently
       randomized Z-rotation in ``[0, 2*pi)``.
    4. Places the compatible sun gear centered around the slim pink fingertips right in its middle
       at the achieved TCP, with an independently randomized Z-rotation in ``[0, 2*pi)``.
    5. Commands the fingers to **expand outward** (``inside_grasp_expand_joint_rad < init``) so the
       fingers push outward against the inside wall of the ``Ø 22 mm`` bore and hold the sun gear.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        params = cfg.params
        self.robot_cfg: SceneEntityCfg = params.get("robot_asset_cfg", SceneEntityCfg("robot"))
        self.robot: Articulation = env.scene[self.robot_cfg.name]

        self.table_center_xy: tuple[float, float] = tuple(params.get("table_center_xy", TABLE_CENTER_XY))
        self.table_top_z: float = float(params.get("table_top_z", PLATEAU_TOP_Z))
        self.tcp_height_over_table_m: float = float(params.get("tcp_height_over_table_m", TCP_HEIGHT_OVER_TABLE_M))
        self.carrier_xy_radius_m: float = float(params.get("carrier_xy_radius_m", CARRIER_XY_RADIUS_M))
        self.carrier_yaw_range: tuple[float, float] = tuple(params.get("carrier_yaw_range", (0.0, 0.0)))
        self.planet_settle_clearance_m: float = float(params.get("planet_settle_clearance_m", 0.0002))
        self.inside_grasp_init_joint_rad: float = float(
            params.get("inside_grasp_init_joint_rad", INSIDE_GRASP_INIT_JOINT_RAD)
        )
        self.inside_grasp_expand_joint_rad: float = float(
            params.get("inside_grasp_expand_joint_rad", INSIDE_GRASP_EXPAND_JOINT_RAD)
        )
        self.max_ik_iterations: int = int(params.get("max_ik_iterations", 40))
        self.ik_damping: float = float(params.get("ik_damping", 0.05))
        self.ik_max_step_rad: float = float(params.get("ik_max_step_rad", 0.25))

        # Resolve robot arm joints and wrist_3_link body
        arm_ids, _ = self.robot.find_joints(list(UR12E_ARM_JOINT_NAMES), preserve_order=True)
        if len(arm_ids) != 6:
            raise RuntimeError(f"Expected 6 UR12e arm joints, found {len(arm_ids)}: {arm_ids}")
        self.arm_joint_ids: list[int] = list(arm_ids)
        self.arm_joint_ids_tensor = torch.tensor(self.arm_joint_ids, device=env.device, dtype=torch.long)

        eef_ids, _ = self.robot.find_bodies(["wrist_3_link"])
        if not eef_ids:
            raise RuntimeError("Could not find 'wrist_3_link' body on robot articulation.")
        self.eef_body_idx: int = int(eef_ids[0])
        self.jacobi_body_idx: int = self.eef_body_idx - 1 if self.robot.is_fixed_base else self.eef_body_idx

        # Classify Robotiq 2F-140 finger joints by name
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

        # Discover active per-size RigidObjectCollections (kit_130mm, kit_140mm, kit_150mm, kit_160mm)
        # and map each kit's local instance index -> global env_id (zero unused gears spawned anywhere!).
        self.kit_entries: list[dict[str, object]] = []
        self.active_sizes: list[GearSize] = [GEAR_SIZES[0]] * env.num_envs
        size_to_global_idx = {s: i for i, s in enumerate(GEAR_SIZES)}
        self.active_size_indices = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

        for size in GEAR_SIZES:
            coll_name = f"kit_{size}"
            collection: RigidObjectCollection | None = env.scene.rigid_object_collections.get(coll_name)
            if collection is None:
                continue
            body_name_to_idx = {name: idx for idx, name in enumerate(collection.body_names)}
            carrier_key = f"gear_{size}_carrier"
            sun_key = f"gear_{size}_sun"
            planet_keys = [f"gear_{size}_planet_{k}" for k in range(4)]

            matched_carriers = sim_utils.find_matching_prim_paths(collection.cfg.rigid_objects[carrier_key].prim_path)
            kit_env_ids: list[int] = []
            for p in matched_carriers:
                m = _ENV_INDEX_RE.search(p)
                if m is None:
                    raise RuntimeError(f"Could not parse env index from carrier prim path '{p}'.")
                kit_env_ids.append(int(m.group(1)))

            env_id_to_local = {eid: loc for loc, eid in enumerate(kit_env_ids)}
            for eid in kit_env_ids:
                self.active_sizes[eid] = size
                self.active_size_indices[eid] = size_to_global_idx[size]

            self.kit_entries.append(
                {
                    "size": size,
                    "collection": collection,
                    "carrier_idx": body_name_to_idx[carrier_key],
                    "planet_idxs": [body_name_to_idx[k] for k in planet_keys],
                    "sun_idx": body_name_to_idx[sun_key],
                    "env_id_to_local": env_id_to_local,
                }
            )

        if not self.kit_entries:
            raise RuntimeError(
                "SunGearSceneSetter found no `kit_<size>` RigidObjectCollections in `env.scene`. "
                f"Available collections: {list(env.scene.rigid_object_collections.keys())}"
            )

        # Pre-cached constant tensors
        self.target_tcp_local = torch.tensor(
            [self.table_center_xy[0], self.table_center_xy[1], self.table_top_z + self.tcp_height_over_table_m],
            device=env.device,
            dtype=torch.float32,
        )
        self.target_wrist_quat = torch.tensor(TOP_DOWN_WRIST_QUAT_XYZW, device=env.device, dtype=torch.float32)
        self.wrist_to_tcp_local = torch.tensor([0.0, 0.0, WRIST_TO_TCP_Z_M], device=env.device, dtype=torch.float32)

        # Expose active kit metadata on env for observations, rewards, and debugging
        env._active_gear_size_indices = self.active_size_indices
        env._active_gear_sizes = self.active_sizes

    def _compute_tcp_pos_w(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return achieved TCP world position ``(B, 3)`` at the slim pink inside-out fingertip center."""
        eef_pos_w = self.robot.data.body_pos_w.torch[env_ids, self.eef_body_idx]
        eef_quat_w = self.robot.data.body_quat_w.torch[env_ids, self.eef_body_idx]
        offset = self.wrist_to_tcp_local.unsqueeze(0).expand(len(env_ids), -1)
        return eef_pos_w + math_utils.quat_apply(eef_quat_w, offset)

    def _solve_tcp_ik(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        target_tcp_w: torch.Tensor,
        finger_init_rad: float,
    ) -> torch.Tensor:
        """Move UR12e arm so the slim inside-out TCP reaches ``target_tcp_w`` pointing straight down."""
        num_reset = len(env_ids)
        row_arange = torch.arange(num_reset, device=env.device)

        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        set_finger_joint_pos_robotiq_2f140(joint_pos, row_arange, self.finger_joint_groups, finger_init_rad)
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
        table_center_xy: tuple[float, float] = TABLE_CENTER_XY,
        table_top_z: float = PLATEAU_TOP_Z,
        tcp_height_over_table_m: float = TCP_HEIGHT_OVER_TABLE_M,
        carrier_xy_radius_m: float = CARRIER_XY_RADIUS_M,
        carrier_yaw_range: tuple[float, float] = (0.0, 0.0),
        planet_settle_clearance_m: float = 0.0002,
        inside_grasp_init_joint_rad: float = INSIDE_GRASP_INIT_JOINT_RAD,
        inside_grasp_expand_joint_rad: float = INSIDE_GRASP_EXPAND_JOINT_RAD,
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

        # 1. Solve IK so robot TCP is 45 mm over the table at the table center,
        #    with slim pink fingertips closed inside the Ø 22 mm central bore
        env_origins = env.scene.env_origins[env_ids]
        target_tcp_w = env_origins + self.target_tcp_local.unsqueeze(0)
        joint_pos = self._solve_tcp_ik(env, env_ids, target_tcp_w, self.inside_grasp_init_joint_rad)
        achieved_tcp_w = self._compute_tcp_pos_w(env_ids)

        # 2. Sample carrier center uniformly inside a 10 mm radius disk under the TCP,
        #    plus independent [0, 2*pi) Z-rotations for the 4 planets and the held sun gear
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

        planet_yaws = (2.0 * math.pi) * torch.rand((num_reset, 4), device=env.device)
        sun_yaw = (2.0 * math.pi) * torch.rand(num_reset, device=env.device)
        sun_quat = _quat_from_yaw_xyzw(sun_yaw)

        # 3. Write poses only for the active kit present in each reset environment (zero side gears)
        reset_env_list = env_ids.tolist()
        for entry in self.kit_entries:
            size: GearSize = entry["size"]  # type: ignore[assignment]
            collection: RigidObjectCollection = entry["collection"]  # type: ignore[assignment]
            env_id_to_local: dict[int, int] = entry["env_id_to_local"]  # type: ignore[assignment]
            c_idx: int = entry["carrier_idx"]  # type: ignore[assignment]
            p_idxs: list[int] = entry["planet_idxs"]  # type: ignore[assignment]
            s_idx: int = entry["sun_idx"]  # type: ignore[assignment]

            row_indices: list[int] = []
            local_kit_ids: list[int] = []
            for row_i, eid in enumerate(reset_env_list):
                loc = env_id_to_local.get(eid)
                if loc is not None:
                    row_indices.append(row_i)
                    local_kit_ids.append(loc)

            if not row_indices:
                continue

            spec = GEAR_KITS[size]
            rows_t = torch.tensor(row_indices, device=env.device, dtype=torch.long)
            kit_ids_t = torch.tensor(local_kit_ids, device=env.device, dtype=torch.long)

            num_bodies = len(collection.body_names)
            poses = torch.zeros((len(row_indices), num_bodies, 7), device=env.device, dtype=torch.float32)
            poses[:, :, 6] = 1.0  # identity quaternion XYZW
            vels = torch.zeros((len(row_indices), num_bodies, 6), device=env.device, dtype=torch.float32)

            # Carrier on table within 10 mm disk under TCP
            poses[:, c_idx, 0] = carrier_x[rows_t]
            poses[:, c_idx, 1] = carrier_y[rows_t]
            poses[:, c_idx, 2] = carrier_z[rows_t]
            poses[:, c_idx, 3:7] = carrier_quat[rows_t]

            # 4 compatible planets seated on the carrier pegs with randomized Z-rotation
            for k, p_idx in enumerate(p_idxs):
                px, py = spec.peg_local_xy[k]
                poses[:, p_idx, 0] = carrier_x[rows_t] + cos_cy[rows_t] * px - sin_cy[rows_t] * py
                poses[:, p_idx, 1] = carrier_y[rows_t] + sin_cy[rows_t] * px + cos_cy[rows_t] * py
                poses[:, p_idx, 2] = carrier_z[rows_t] + spec.planet_seat_z_m + self.planet_settle_clearance_m
                poses[:, p_idx, 3:7] = _quat_from_yaw_xyzw(planet_yaws[rows_t, k])

            # Compatible sun gear held from the inside center (middle at TCP) with randomized Z-rotation
            poses[:, s_idx, 0] = achieved_tcp_w[rows_t, 0]
            poses[:, s_idx, 1] = achieved_tcp_w[rows_t, 1]
            poses[:, s_idx, 2] = achieved_tcp_w[rows_t, 2] - spec.gear_half_height_m
            poses[:, s_idx, 3:7] = sun_quat[rows_t]

            collection.write_body_pose_to_sim_index(body_poses=poses, env_ids=kit_ids_t)
            collection.write_body_velocity_to_sim_index(body_velocities=vels, env_ids=kit_ids_t)

        # 4. Command arm to hold IK pose and expand slim pink fingertips OUTWARD inside the Ø 22 mm bore
        row_arange = torch.arange(num_reset, device=env.device)
        target_joint_pos = joint_pos.clone()
        set_finger_joint_pos_robotiq_2f140(
            target_joint_pos, row_arange, self.finger_joint_groups, self.inside_grasp_expand_joint_rad
        )
        zero_vel = torch.zeros_like(target_joint_pos)
        _set_robot_targets(self.robot, target_joint_pos, zero_vel, self.all_joint_ids, env_ids)
