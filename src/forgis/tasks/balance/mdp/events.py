# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset events and fast warm-start scene setter for the Forgis UR12e + Robotiq 2F-140 gear cell."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from forgis.assets.gears import GEAR_KITS, GEAR_SIZES, GearSize, compute_sun_gear_scene_layout
from forgis.assets.ur12e_cell import (
    CARRIER_XY_RADIUS_M,
    INSIDE_GRASP_EXPAND_JOINT_RAD,
    INSIDE_GRASP_INIT_JOINT_RAD,
    NOMINAL_SUN_SEAT_TCP_Z_OVER_TABLE_M,
    PLATEAU_TOP_Z,
    TABLE_CENTER_XY,
    TCP_HEIGHT_OVER_TABLE_M,
    TOP_DOWN_WRIST_QUAT_XYZW,
    UR12E_ARM_JOINT_NAMES,
    WRIST_TO_TCP_Z_M,
)

from .d6_mount import (
    KitCollectionBinding,
    SunGearRuntimeState,
    as_torch,
    axis_angle_from_quat_xyzw,
    quat_apply_xyzw,
    quat_conj_xyzw,
    quat_from_yaw_xyzw,
    quat_mul_xyzw,
    yaw_from_quat_xyzw,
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
    return quat_from_yaw_xyzw(yaw)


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
    """Fast GPU-vectorized reset event for the size-blind loose-carrier sun-gear insertion task.

    On each reset of ``env_ids``:
    1. Solves O(1) warm-start DLS IK (caching nominal ``q_home`` once on the first reset, then running
       just ``warm_ik_iterations`` vectorized steps) to place the TCP with sun bottom ``U(3, 8) mm``
       above the active kit's planet tops and randomized ``wrist_3_joint`` yaw in ``[-pi/2, +pi/2]``.
    2. Places the loose dynamic carrier on the table with its center uniformly sampled inside the
       live curriculum disk (``2.0 -> 8.0 mm``) around the fixed pre-contact vision estimate
       ``p_goal_est_xy`` and carrier yaw in ``[0, pi/2)``.
    3. Places the 4 compatible dynamic planets seated on the carrier pegs with independent ``[0, 2*pi)``
       Z-rotations.
    4. Places the compatible sun gear at the **exact zero-preload D6 mount pose** derived from
       ``(eef_pos_w, eef_quat_w, mount_local_pos0, mount_local_quat0)`` so step 0 has zero spring tension
       even with per-env grasp eccentricity/tilt and arbitrary wrist yaw.
    5. Keeps the visual slim pink inside-out fingertips posed at ``inside_grasp_expand_joint_rad``
       inside the Ø 22 mm bore and resets the shared ``SunGearRuntimeState`` wrench/metric buffers.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        params = cfg.params
        self.robot_cfg: SceneEntityCfg = params.get("robot_asset_cfg", SceneEntityCfg("robot"))
        self.robot: Articulation = env.scene[self.robot_cfg.name]

        self.table_center_xy: tuple[float, float] = tuple(params.get("table_center_xy", TABLE_CENTER_XY))
        self.table_top_z: float = float(params.get("table_top_z", PLATEAU_TOP_Z))
        self.tcp_height_over_table_m: float = float(params.get("tcp_height_over_table_m", TCP_HEIGHT_OVER_TABLE_M))
        self.sun_hover_clearance_range_m: tuple[float, float] = tuple(
            params.get("sun_hover_clearance_range_m", (0.003, 0.008))
        )
        self.carrier_xy_radius_m: float = float(params.get("carrier_xy_radius_m", CARRIER_XY_RADIUS_M))
        self.use_curriculum_xy_radius: bool = bool(params.get("use_curriculum_xy_radius", True))
        self.init_curriculum_xy_radius_m: float = float(params.get("init_curriculum_xy_radius_m", 0.002))
        self.carrier_yaw_range: tuple[float, float] = tuple(params.get("carrier_yaw_range", (0.0, 0.5 * math.pi)))
        self.wrist_yaw_init_range: tuple[float, float] = tuple(
            params.get("wrist_yaw_init_range", (-0.5 * math.pi, 0.5 * math.pi))
        )
        self.table_z_noise_m: float = float(params.get("table_z_noise_m", 0.0015))
        self.planet_settle_clearance_m: float = float(params.get("planet_settle_clearance_m", 0.0002))
        self.inside_grasp_init_joint_rad: float = float(
            params.get("inside_grasp_init_joint_rad", INSIDE_GRASP_INIT_JOINT_RAD)
        )
        self.inside_grasp_expand_joint_rad: float = float(
            params.get("inside_grasp_expand_joint_rad", INSIDE_GRASP_EXPAND_JOINT_RAD)
        )
        self.max_ik_iterations: int = int(params.get("max_ik_iterations", 40))
        self.warm_ik_iterations: int = int(params.get("warm_ik_iterations", 4))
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

        # Discover active per-size RigidObjectCollections (kit_130mm..kit_160mm)
        self.kit_entries: list[dict[str, object]] = []
        kit_bindings: list[KitCollectionBinding] = []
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
            env_to_local_t = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
            for eid, loc in env_id_to_local.items():
                self.active_sizes[eid] = size
                self.active_size_indices[eid] = size_to_global_idx[size]
                env_to_local_t[eid] = loc

            global_ids_t = torch.tensor(kit_env_ids, device=env.device, dtype=torch.long)
            local_ids_t = torch.arange(len(kit_env_ids), device=env.device, dtype=torch.long)

            binding = KitCollectionBinding(
                size=size,
                size_idx=size_to_global_idx[size],
                collection=collection,
                carrier_idx=body_name_to_idx[carrier_key],
                planet_idxs=[body_name_to_idx[k] for k in planet_keys],
                sun_idx=body_name_to_idx[sun_key],
                global_env_ids=global_ids_t,
                local_kit_ids=local_ids_t,
                env_id_to_local=env_id_to_local,
            )
            kit_bindings.append(binding)
            self.kit_entries.append(
                {
                    "size": size,
                    "collection": collection,
                    "carrier_idx": binding.carrier_idx,
                    "planet_idxs": binding.planet_idxs,
                    "sun_idx": binding.sun_idx,
                    "env_id_to_local": env_id_to_local,
                    "env_to_local_tensor": env_to_local_t,
                }
            )

        if not self.kit_entries:
            raise RuntimeError(
                "SunGearSceneSetter found no `kit_<size>` RigidObjectCollections in `env.scene`. "
                f"Available collections: {list(env.scene.rigid_object_collections.keys())}"
            )

        # Pre-cached constant tensors
        self.target_wrist_quat = torch.tensor(TOP_DOWN_WRIST_QUAT_XYZW, device=env.device, dtype=torch.float32)
        self.wrist_to_tcp_local = torch.tensor([0.0, 0.0, WRIST_TO_TCP_Z_M], device=env.device, dtype=torch.float32)
        self._cached_home_arm_q: torch.Tensor | None = None

        # Create and attach the shared GPU runtime state for all MDP terms
        self.state = SunGearRuntimeState(
            env=env,
            robot=self.robot,
            eef_body_idx=self.eef_body_idx,
            kit_bindings=kit_bindings,
            active_size_indices=self.active_size_indices,
            active_sizes=self.active_sizes,
        )
        self.state.curriculum_xy_radius_m = (
            self.init_curriculum_xy_radius_m if self.use_curriculum_xy_radius else self.carrier_xy_radius_m
        )
        env._sun_gear_state = self.state
        env._active_gear_size_indices = self.active_size_indices
        env._active_gear_sizes = self.active_sizes

    def _compute_tcp_pos_w(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return achieved TCP world position ``(B, 3)`` at the slim pink inside-out fingertip center."""
        eef_pos_w = as_torch(self.robot.data.body_pos_w)[env_ids, self.eef_body_idx]
        eef_quat_w = as_torch(self.robot.data.body_quat_w)[env_ids, self.eef_body_idx]
        offset = self.wrist_to_tcp_local.unsqueeze(0).expand(len(env_ids), -1)
        return eef_pos_w + quat_apply_xyzw(eef_quat_w, offset)

    def _solve_tcp_ik(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        target_tcp_w: torch.Tensor,
        target_wrist_quat_w: torch.Tensor,
        finger_angle_rad: float,
        seed_arm_q: torch.Tensor | None = None,
        num_iterations: int | None = None,
    ) -> torch.Tensor:
        """Vectorized DLS IK moving UR12e TCP to ``(target_tcp_w, target_wrist_quat_w)``."""
        num_reset = len(env_ids)
        row_arange = torch.arange(num_reset, device=env.device)

        joint_pos = as_torch(self.robot.data.default_joint_pos)[env_ids].clone()
        if seed_arm_q is not None:
            joint_pos[:, self.arm_joint_ids_tensor] = seed_arm_q
        set_finger_joint_pos_robotiq_2f140(joint_pos, row_arange, self.finger_joint_groups, finger_angle_rad)
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        limits = as_torch(self.robot.data.joint_pos_limits)[env_ids][:, self.arm_joint_ids_tensor, :]
        joint_min = limits[:, :, 0]
        joint_max = limits[:, :, 1]
        base_dof_offset = int(self.robot.num_base_dofs)
        arm_dof_cols = self.arm_joint_ids_tensor + base_dof_offset
        n_iters = self.max_ik_iterations if num_iterations is None else int(num_iterations)

        for _ in range(n_iters):
            eef_pos_w = as_torch(self.robot.data.body_pos_w)[env_ids, self.eef_body_idx]
            eef_quat_w = as_torch(self.robot.data.body_quat_w)[env_ids, self.eef_body_idx]
            cur_tcp_w = self._compute_tcp_pos_w(env_ids)

            pos_err = target_tcp_w - cur_tcp_w
            q_err = quat_mul_xyzw(target_wrist_quat_w, quat_conj_xyzw(eef_quat_w))
            rot_err = axis_angle_from_quat_xyzw(q_err)

            if (
                torch.max(torch.linalg.norm(pos_err, dim=-1)).item() < 1.0e-4
                and torch.max(torch.linalg.norm(rot_err, dim=-1)).item() < 1.0e-3
            ):
                break

            jacobians = as_torch(self.robot.data.body_link_jacobian_w)
            j_wrist = jacobians[env_ids, self.jacobi_body_idx][:, :, arm_dof_cols]
            lever_r = cur_tcp_w - eef_pos_w
            j_v = j_wrist[:, 0:3, :] - torch.bmm(_skew_symmetric(lever_r), j_wrist[:, 3:6, :])
            j_tcp = torch.cat((j_v, j_wrist[:, 3:6, :]), dim=1)

            delta_pose = torch.cat((pos_err, rot_err), dim=-1)
            dq = _dls_ik_step(j_tcp, delta_pose, damping=self.ik_damping)
            dq = torch.clamp(dq, -self.ik_max_step_rad, self.ik_max_step_rad)

            arm_q = torch.clamp(joint_pos[:, self.arm_joint_ids_tensor] + dq, joint_min, joint_max)
            joint_pos[:, self.arm_joint_ids_tensor] = arm_q

            self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
            self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        return joint_pos

    def _ensure_home_arm_q(self, env: ManagerBasedEnv, sample_env_id: torch.Tensor) -> torch.Tensor:
        """Lazily solve and cache nominal home arm joint vector once after ``sim.reset()``."""
        if self._cached_home_arm_q is None:
            env0 = sample_env_id[:1]
            origin0 = env.scene.env_origins[env0]
            # Nominal midpoint hover TCP (~36 mm over table)
            nominal_tcp = origin0 + torch.tensor(
                [[self.table_center_xy[0], self.table_center_xy[1], self.table_top_z + 0.036]],
                device=env.device,
                dtype=torch.float32,
            )
            nominal_quat = self.target_wrist_quat.unsqueeze(0)
            q_full = self._solve_tcp_ik(
                env,
                env0,
                nominal_tcp,
                nominal_quat,
                self.inside_grasp_expand_joint_rad,
                seed_arm_q=None,
                num_iterations=self.max_ik_iterations,
            )
            self._cached_home_arm_q = q_full[0, self.arm_joint_ids_tensor].detach().clone()
        return self._cached_home_arm_q

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        robot_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        table_center_xy: tuple[float, float] = TABLE_CENTER_XY,
        table_top_z: float = PLATEAU_TOP_Z,
        tcp_height_over_table_m: float = TCP_HEIGHT_OVER_TABLE_M,
        sun_hover_clearance_range_m: tuple[float, float] = (0.003, 0.008),
        carrier_xy_radius_m: float = CARRIER_XY_RADIUS_M,
        use_curriculum_xy_radius: bool = True,
        init_curriculum_xy_radius_m: float = 0.002,
        carrier_yaw_range: tuple[float, float] = (0.0, 0.5 * math.pi),
        wrist_yaw_init_range: tuple[float, float] = (-0.5 * math.pi, 0.5 * math.pi),
        table_z_noise_m: float = 0.0015,
        planet_settle_clearance_m: float = 0.0002,
        inside_grasp_init_joint_rad: float = INSIDE_GRASP_INIT_JOINT_RAD,
        inside_grasp_expand_joint_rad: float = INSIDE_GRASP_EXPAND_JOINT_RAD,
        max_ik_iterations: int = 40,
        warm_ik_iterations: int = 4,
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

        # 0. Harvest completed episode telemetry BEFORE resetting buffers (idempotent)
        self.state.harvest_completed_episodes(env, env_ids)

        # 1. Warm-start O(1) DLS IK to hover sun bottom U(3, 8) mm above active kit's planet tops
        #    with randomized wrist_3_joint yaw (gives full arbitrary tooth phase with zero USD edits)
        home_arm_q = self._ensure_home_arm_q(env, env_ids)
        env_origins = env.scene.env_origins[env_ids]

        h_lo, h_hi = self.sun_hover_clearance_range_m
        hover_clearance = h_lo + (h_hi - h_lo) * torch.rand(num_reset, device=env.device)
        target_tcp_z = (
            env_origins[:, 2]
            + self.table_top_z
            + self.state.planet_top_z[env_ids]
            + self.state.gear_half_height[env_ids]
            + hover_clearance
        )
        target_tcp_w = torch.stack(
            (
                env_origins[:, 0] + self.table_center_xy[0],
                env_origins[:, 1] + self.table_center_xy[1],
                target_tcp_z,
            ),
            dim=-1,
        )

        wy_lo, wy_hi = self.wrist_yaw_init_range
        wrist_yaw_init = wy_lo + (wy_hi - wy_lo) * torch.rand(num_reset, device=env.device)
        target_wrist_quat_w = quat_mul_xyzw(
            quat_from_yaw_xyzw(wrist_yaw_init),
            self.target_wrist_quat.unsqueeze(0).expand(num_reset, -1),
        )

        # Warm seed: nominal home arm joints with wrist_3_joint rotated by -wrist_yaw_init
        # (wrist_3 +Z points down, so delta q6 = -delta_base_yaw)
        seed_arm_q = home_arm_q.unsqueeze(0).repeat(num_reset, 1)
        seed_arm_q[:, 5] = seed_arm_q[:, 5] - wrist_yaw_init
        limits = as_torch(self.robot.data.joint_pos_limits)[env_ids][:, self.arm_joint_ids_tensor, :]
        seed_arm_q = torch.clamp(seed_arm_q, limits[:, :, 0] + 0.05, limits[:, :, 1] - 0.05)

        joint_pos = self._solve_tcp_ik(
            env,
            env_ids,
            target_tcp_w,
            target_wrist_quat_w,
            self.inside_grasp_expand_joint_rad,
            seed_arm_q=seed_arm_q,
            num_iterations=self.warm_ik_iterations,
        )

        # Read achieved wrist pose and compute exact zero-preload D6 sun pose
        eef_pos_w = as_torch(self.robot.data.body_pos_w)[env_ids, self.eef_body_idx]
        eef_quat_w = as_torch(self.robot.data.body_quat_w)[env_ids, self.eef_body_idx]
        mount_pos0 = self.state.mount_local_pos0[env_ids]
        mount_quat0 = self.state.mount_local_quat0_xyzw[env_ids]

        p_mount_w = eef_pos_w + quat_apply_xyzw(eef_quat_w, mount_pos0)
        q_mount_w = quat_mul_xyzw(eef_quat_w, mount_quat0)
        q_mount_w = q_mount_w / torch.linalg.norm(q_mount_w, dim=-1, keepdim=True).clamp(min=1.0e-8)

        zeros = torch.zeros(num_reset, device=env.device, dtype=torch.float32)
        sun_center_local = torch.stack((zeros, zeros, self.state.gear_half_height[env_ids]), dim=-1)
        sun_pos_w = p_mount_w - quat_apply_xyzw(q_mount_w, sun_center_local)
        sun_quat_w = q_mount_w

        # 2. Sample true loose carrier inside the live curriculum disk under p_goal_est_xy
        xy_rad = self.state.curriculum_xy_radius_m if self.use_curriculum_xy_radius else self.carrier_xy_radius_m
        r_disk = xy_rad * torch.sqrt(torch.rand(num_reset, device=env.device))
        theta_disk = (2.0 * math.pi) * torch.rand(num_reset, device=env.device)
        est_x = env_origins[:, 0] + self.table_center_xy[0]
        est_y = env_origins[:, 1] + self.table_center_xy[1]
        table_z = env_origins[:, 2] + self.table_top_z

        carrier_x = est_x + r_disk * torch.cos(theta_disk)
        carrier_y = est_y + r_disk * torch.sin(theta_disk)
        carrier_z = table_z

        c_lo, c_hi = self.carrier_yaw_range
        carrier_yaw = c_lo + (c_hi - c_lo) * torch.rand(num_reset, device=env.device)
        carrier_quat = quat_from_yaw_xyzw(carrier_yaw)
        cos_cy = torch.cos(carrier_yaw)
        sin_cy = torch.sin(carrier_yaw)

        planet_yaws = (2.0 * math.pi) * torch.rand((num_reset, 4), device=env.device)

        # 3. Write poses purely on GPU for the active kit in each reset environment
        for entry in self.kit_entries:
            size: GearSize = entry["size"]  # type: ignore[assignment]
            collection: RigidObjectCollection = entry["collection"]  # type: ignore[assignment]
            env_to_local_t: torch.Tensor = entry["env_to_local_tensor"]  # type: ignore[assignment]
            c_idx: int = entry["carrier_idx"]  # type: ignore[assignment]
            p_idxs: list[int] = entry["planet_idxs"]  # type: ignore[assignment]
            s_idx: int = entry["sun_idx"]  # type: ignore[assignment]

            local_ids_all = env_to_local_t[env_ids]
            mask = local_ids_all >= 0
            if not bool(mask.any().item()):
                continue

            rows_t = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            kit_ids_t = local_ids_all[rows_t]
            spec = GEAR_KITS[size]

            num_bodies = len(collection.body_names)
            poses = torch.zeros((len(rows_t), num_bodies, 7), device=env.device, dtype=torch.float32)
            poses[:, :, 6] = 1.0  # identity quaternion XYZW
            vels = torch.zeros((len(rows_t), num_bodies, 6), device=env.device, dtype=torch.float32)

            # Loose carrier on table inside curriculum disk
            poses[:, c_idx, 0] = carrier_x[rows_t]
            poses[:, c_idx, 1] = carrier_y[rows_t]
            poses[:, c_idx, 2] = carrier_z[rows_t]
            poses[:, c_idx, 3:7] = carrier_quat[rows_t]

            # 4 compatible dynamic planets seated on carrier pegs with random yaw
            for k, p_idx in enumerate(p_idxs):
                px, py = spec.peg_local_xy[k]
                poses[:, p_idx, 0] = carrier_x[rows_t] + cos_cy[rows_t] * px - sin_cy[rows_t] * py
                poses[:, p_idx, 1] = carrier_y[rows_t] + sin_cy[rows_t] * px + cos_cy[rows_t] * py
                poses[:, p_idx, 2] = carrier_z[rows_t] + spec.planet_seat_z_m + self.planet_settle_clearance_m
                poses[:, p_idx, 3:7] = quat_from_yaw_xyzw(planet_yaws[rows_t, k])

            # Sun gear at exact zero-preload D6 mount pose
            poses[:, s_idx, 0:3] = sun_pos_w[rows_t]
            poses[:, s_idx, 3:7] = sun_quat_w[rows_t]

            collection.write_body_pose_to_sim_index(body_poses=poses, env_ids=kit_ids_t)
            collection.write_body_velocity_to_sim_index(body_velocities=vels, env_ids=kit_ids_t)

        # 4. Command arm to hold IK pose & fingers visually posed inside bore
        row_arange = torch.arange(num_reset, device=env.device)
        target_joint_pos = joint_pos.clone()
        set_finger_joint_pos_robotiq_2f140(
            target_joint_pos, row_arange, self.finger_joint_groups, self.inside_grasp_expand_joint_rad
        )
        zero_vel = torch.zeros_like(target_joint_pos)
        _set_robot_targets(self.robot, target_joint_pos, zero_vel, self.all_joint_ids, env_ids)

        # 5. Record fixed pre-contact size-blind goal estimate & loose-carrier reset anchors
        z_noise = (2.0 * torch.rand(num_reset, device=env.device) - 1.0) * self.table_z_noise_m
        self.state.p_goal_est_w[env_ids, 0] = est_x
        self.state.p_goal_est_w[env_ids, 1] = est_y
        self.state.p_goal_est_w[env_ids, 2] = table_z + NOMINAL_SUN_SEAT_TCP_Z_OVER_TABLE_M + z_noise
        self.state.p_carrier_init_w[env_ids, 0] = carrier_x
        self.state.p_carrier_init_w[env_ids, 1] = carrier_y
        self.state.p_carrier_init_w[env_ids, 2] = carrier_z
        self.state.yaw_carrier_init[env_ids] = carrier_yaw
        self.state.wrist_yaw_init[env_ids] = yaw_from_quat_xyzw(q_mount_w)
        self.state.table_z_w[env_ids] = table_z

        self.state.reset_buffers(env_ids)
        self.state._gather_sim_bodies()
        self.state._compute_wrench_and_ema(update_ema=False)
        self.state.wrench_ema_w[env_ids] = 0.0
