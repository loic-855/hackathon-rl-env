# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GPU-vectorized warm-start scene reset event for size-blind loose-carrier sun-gear insertion."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from forgis.assets.gears import GEAR_KITS, GEAR_SIZES, GearSize
from forgis.assets.ur12e_cell import (
    INSIDE_GRASP_EXPAND_JOINT_RAD,
    NOMINAL_SUN_SEAT_TCP_Z_OVER_TABLE_M,
    PLATEAU_TOP_Z,
    TABLE_CENTER_XY,
    TOP_DOWN_WRIST_QUAT_XYZW,
    UR12E_ARM_JOINT_NAMES,
    WRIST_TO_TCP_Z_M,
)

from .d6_mount import (
    KitCollectionBinding,
    SunGearRuntimeState,
    _env_idx_from_path,
    axis_angle_from_quat_xyzw,
    dls_ik_step,
    quat_apply_xyzw,
    quat_conj_xyzw,
    quat_from_yaw_xyzw,
    quat_mul_xyzw,
    resolve_env_ids,
    set_robot_targets,
    skew_symmetric,
    yaw_from_quat_xyzw,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


class SunGearSceneSetter(ManagerTermBase):
    """Fast GPU-vectorized reset event placing robot, loose carrier, 4 planets, and zero-preload sun gear."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        params = cfg.params
        robot_cfg: SceneEntityCfg = params["robot_asset_cfg"]
        self.robot: Articulation = env.scene[robot_cfg.name]
        dev = env.device

        arm_ids, _ = self.robot.find_joints(list(UR12E_ARM_JOINT_NAMES), preserve_order=True)
        if len(arm_ids) != 6:
            raise RuntimeError(f"Expected 6 UR12e arm joints, found {len(arm_ids)}: {arm_ids}")
        self.arm_joint_ids: list[int] = list(arm_ids)
        self.arm_joint_ids_t = torch.tensor(self.arm_joint_ids, device=dev, dtype=torch.long)
        self.arm_dof_cols = self.arm_joint_ids_t + int(self.robot.num_base_dofs)

        eef_ids, _ = self.robot.find_bodies(["wrist_3_link"])
        if len(eef_ids) != 1:
            raise RuntimeError(f"Expected 1 'wrist_3_link' body, found {eef_ids}")
        self.eef_body_idx = int(eef_ids[0])
        self.jacobi_body_idx = self.eef_body_idx - 1 if self.robot.is_fixed_base else self.eef_body_idx

        # Classify Robotiq 2F-140 finger joints by name
        all_joint_ids, all_joint_names = self.robot.find_joints([".*"])
        self.all_joint_ids: list[int] = list(all_joint_ids)
        arm_set = set(self.arm_joint_ids)
        pos_ids, neg_ids, zero_ids = [], [], []
        for jid, jname in zip(all_joint_ids, all_joint_names):
            if jid in arm_set:
                continue
            if "inner_finger_pad_joint" in jname or "inner_knuckle_joint" in jname:
                pos_ids.append(int(jid))
            elif "inner_finger_joint" in jname:
                neg_ids.append(int(jid))
            elif "outer_finger_joint" in jname:
                zero_ids.append(int(jid))
            elif "finger_joint" in jname or "outer_knuckle_joint" in jname:
                pos_ids.append(int(jid))
        self.finger_pos_ids = torch.tensor(pos_ids, device=dev, dtype=torch.long)
        self.finger_neg_ids = torch.tensor(neg_ids, device=dev, dtype=torch.long)
        self.finger_zero_ids = torch.tensor(zero_ids, device=dev, dtype=torch.long)

        # Bind active per-size RigidObjectCollections (kit_130mm..kit_160mm)
        kit_bindings: list[KitCollectionBinding] = []
        active_sizes: list[GearSize | None] = [None] * env.num_envs
        active_size_indices = torch.full((env.num_envs,), -1, device=dev, dtype=torch.long)

        for size_idx, size in enumerate(GEAR_SIZES):
            coll = env.scene.rigid_object_collections.get(f"kit_{size}")
            if coll is None:
                continue
            name_to_idx = {name: i for i, name in enumerate(coll.body_names)}
            carrier_key = f"gear_{size}_carrier"
            matched = sim_utils.find_matching_prim_paths(coll.cfg.rigid_objects[carrier_key].prim_path)
            kit_env_ids = [_env_idx_from_path(p) for p in matched]

            env_to_local = torch.full((env.num_envs,), -1, device=dev, dtype=torch.long)
            for loc, eid in enumerate(kit_env_ids):
                active_sizes[eid] = size
                active_size_indices[eid] = size_idx
                env_to_local[eid] = loc

            planet_idxs = tuple(name_to_idx[f"gear_{size}_planet_{k}"] for k in range(4))
            kit_bindings.append(
                KitCollectionBinding(
                    size=size,
                    collection=coll,
                    carrier_idx=name_to_idx[carrier_key],
                    planet_idxs=planet_idxs,
                    planet_idxs_t=torch.tensor(planet_idxs, device=dev, dtype=torch.long),
                    sun_idx=name_to_idx[f"gear_{size}_sun"],
                    global_env_ids=torch.tensor(kit_env_ids, device=dev, dtype=torch.long),
                    env_to_local=env_to_local,
                )
            )

        if not kit_bindings or any(s is None for s in active_sizes):
            raise RuntimeError("Incomplete kit_<size> coverage across environments")

        self.target_wrist_quat = torch.tensor(TOP_DOWN_WRIST_QUAT_XYZW, device=dev, dtype=torch.float32)
        self.wrist_to_tcp_local = torch.tensor((0.0, 0.0, WRIST_TO_TCP_Z_M), device=dev, dtype=torch.float32)
        limits = self.robot.data.joint_pos_limits.torch[:, self.arm_joint_ids_t, :]
        self._q_min = limits[:, :, 0].clone()
        self._q_max = limits[:, :, 1].clone()
        self._lam2_eye6 = (0.05**2) * torch.eye(6, device=dev, dtype=torch.float32).unsqueeze(0)
        self._home_arm_q: torch.Tensor | None = None

        self.state = SunGearRuntimeState(
            env=env,
            robot=self.robot,
            eef_body_idx=self.eef_body_idx,
            kit_bindings=kit_bindings,
            active_size_indices=active_size_indices,
            active_sizes=active_sizes,  # type: ignore[arg-type]
        )
        self.state.curriculum_xy_radius_m = float(params["init_curriculum_xy_radius_m"])
        env.sun_gear_state = self.state

    def _set_fingers(self, joint_pos: torch.Tensor, angle_rad: float) -> None:
        joint_pos[:, self.finger_pos_ids] = angle_rad
        joint_pos[:, self.finger_neg_ids] = -angle_rad
        joint_pos[:, self.finger_zero_ids] = 0.0

    def _solve_tcp_ik(
        self,
        env_ids: torch.Tensor,
        target_tcp_w: torch.Tensor,
        target_wrist_quat_w: torch.Tensor,
        finger_angle_rad: float,
        seed_arm_q: torch.Tensor | None,
        num_iterations: int,
    ) -> torch.Tensor:
        """Vectorized DLS IK moving UR12e TCP to ``(target_tcp_w, target_wrist_quat_w)``."""
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        if seed_arm_q is not None:
            joint_pos[:, self.arm_joint_ids_t] = seed_arm_q
        self._set_fingers(joint_pos, finger_angle_rad)
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        q_min = self._q_min[env_ids]
        q_max = self._q_max[env_ids]
        tcp_off = self.wrist_to_tcp_local.expand(len(env_ids), 3)

        for _ in range(num_iterations):
            eef_pos_w = self.robot.data.body_pos_w.torch[env_ids, self.eef_body_idx]
            eef_quat_w = self.robot.data.body_quat_w.torch[env_ids, self.eef_body_idx]
            lever_r = quat_apply_xyzw(eef_quat_w, tcp_off)
            cur_tcp_w = eef_pos_w + lever_r

            pos_err = target_tcp_w - cur_tcp_w
            rot_err = axis_angle_from_quat_xyzw(quat_mul_xyzw(target_wrist_quat_w, quat_conj_xyzw(eef_quat_w)))

            j_wrist = self.robot.data.body_link_jacobian_w.torch[env_ids, self.jacobi_body_idx][:, :, self.arm_dof_cols]
            j_v = j_wrist[:, 0:3, :] - torch.bmm(skew_symmetric(lever_r), j_wrist[:, 3:6, :])
            j_tcp = torch.cat((j_v, j_wrist[:, 3:6, :]), dim=1)

            dq = dls_ik_step(j_tcp, torch.cat((pos_err, rot_err), dim=-1), self._lam2_eye6).clamp(-0.25, 0.25)
            joint_pos[:, self.arm_joint_ids_t] = torch.clamp(joint_pos[:, self.arm_joint_ids_t] + dq, q_min, q_max)
            self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
            self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        return joint_pos

    def _get_home_arm_q(
        self,
        env: ManagerBasedEnv,
        sample_env_id: torch.Tensor,
        table_center_xy: tuple[float, float],
        table_top_z: float,
        finger_angle_rad: float,
    ) -> torch.Tensor:
        if self._home_arm_q is None:
            env0 = sample_env_id[:1]
            nominal_tcp = env.scene.env_origins[env0] + torch.tensor(
                [[table_center_xy[0], table_center_xy[1], table_top_z + 0.036]], device=env.device
            )
            q_full = self._solve_tcp_ik(
                env0,
                nominal_tcp,
                self.target_wrist_quat.unsqueeze(0),
                finger_angle_rad,
                seed_arm_q=None,
                num_iterations=30,
            )
            self._home_arm_q = q_full[0, self.arm_joint_ids_t].detach().clone()
        return self._home_arm_q

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        robot_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        table_center_xy: tuple[float, float] = TABLE_CENTER_XY,
        table_top_z: float = PLATEAU_TOP_Z,
        sun_hover_clearance_range_m: tuple[float, float] = (0.003, 0.008),
        init_curriculum_xy_radius_m: float = 0.002,
        carrier_yaw_range: tuple[float, float] = (0.0, 0.5 * math.pi),
        wrist_yaw_init_range: tuple[float, float] = (-0.5 * math.pi, 0.5 * math.pi),
        table_z_noise_m: float = 0.0015,
        planet_settle_clearance_m: float = 0.0002,
        inside_grasp_expand_joint_rad: float = INSIDE_GRASP_EXPAND_JOINT_RAD,
        warm_ik_iterations: int = 6,
    ) -> None:
        ids = resolve_env_ids(env_ids, self.state.all_env_ids)
        num_reset = len(ids)
        if num_reset == 0:
            return
        dev = env.device

        # 0. Harvest completed episodes before resetting buffers
        self.state.harvest_completed_episodes(env, ids)

        # 1. Warm-start DLS IK to hover sun bottom U(3, 8) mm above planets with random wrist yaw
        home_arm_q = self._get_home_arm_q(env, ids, table_center_xy, table_top_z, inside_grasp_expand_joint_rad)
        origins = env.scene.env_origins[ids]

        h_lo, h_hi = sun_hover_clearance_range_m
        hover = h_lo + (h_hi - h_lo) * torch.rand(num_reset, device=dev)
        target_tcp_z = (
            origins[:, 2] + table_top_z + self.state.planet_top_z[ids] + self.state.gear_half_height[ids] + hover
        )
        target_tcp_w = torch.stack(
            (origins[:, 0] + table_center_xy[0], origins[:, 1] + table_center_xy[1], target_tcp_z), dim=-1
        )

        wy_lo, wy_hi = wrist_yaw_init_range
        wrist_yaw_init = wy_lo + (wy_hi - wy_lo) * torch.rand(num_reset, device=dev)
        target_wrist_quat_w = quat_mul_xyzw(
            quat_from_yaw_xyzw(wrist_yaw_init), self.target_wrist_quat.expand(num_reset, 4)
        )

        # wrist_3 +Z points down, so delta q6 = -delta_base_yaw
        seed_arm_q = home_arm_q.unsqueeze(0).repeat(num_reset, 1)
        seed_arm_q[:, 5] -= wrist_yaw_init
        seed_arm_q = torch.clamp(seed_arm_q, self._q_min[ids] + 0.05, self._q_max[ids] - 0.05)

        joint_pos = self._solve_tcp_ik(
            ids, target_tcp_w, target_wrist_quat_w, inside_grasp_expand_joint_rad, seed_arm_q, warm_ik_iterations
        )

        # Exact zero-preload D6 sun gear pose from achieved wrist pose
        eef_pos_w = self.robot.data.body_pos_w.torch[ids, self.eef_body_idx]
        eef_quat_w = self.robot.data.body_quat_w.torch[ids, self.eef_body_idx]
        p_mount_w = eef_pos_w + quat_apply_xyzw(eef_quat_w, self.state.mount_local_pos0[ids])
        q_mount_w = quat_mul_xyzw(eef_quat_w, self.state.mount_local_quat0_xyzw[ids])
        q_mount_w = q_mount_w / torch.linalg.norm(q_mount_w, dim=-1, keepdim=True).clamp(min=1.0e-8)
        sun_pos_w = p_mount_w - quat_apply_xyzw(q_mount_w, self.state.sun_center_local[ids])

        # 2. Sample true loose carrier inside curriculum disk + random carrier & planet yaws
        r_disk = self.state.curriculum_xy_radius_m * torch.sqrt(torch.rand(num_reset, device=dev))
        theta_disk = (2.0 * math.pi) * torch.rand(num_reset, device=dev)
        est_x = origins[:, 0] + table_center_xy[0]
        est_y = origins[:, 1] + table_center_xy[1]
        table_z = origins[:, 2] + table_top_z

        carrier_x = est_x + r_disk * torch.cos(theta_disk)
        carrier_y = est_y + r_disk * torch.sin(theta_disk)
        c_lo, c_hi = carrier_yaw_range
        carrier_yaw = c_lo + (c_hi - c_lo) * torch.rand(num_reset, device=dev)
        carrier_quat = quat_from_yaw_xyzw(carrier_yaw)
        cos_cy, sin_cy = torch.cos(carrier_yaw), torch.sin(carrier_yaw)
        planet_yaws = (2.0 * math.pi) * torch.rand((num_reset, 4), device=dev)

        # 3. Write gear poses & zero velocities on GPU for each active kit collection
        for b in self.state.kit_bindings:
            local_ids_all = b.env_to_local[ids]
            rows = torch.nonzero(local_ids_all >= 0, as_tuple=False).squeeze(-1)
            if rows.numel() == 0:
                continue
            kit_ids = local_ids_all[rows]
            spec = GEAR_KITS[b.size]

            num_bodies = len(b.collection.body_names)
            poses = torch.zeros((len(rows), num_bodies, 7), device=dev)
            poses[:, :, 6] = 1.0
            vels = torch.zeros((len(rows), num_bodies, 6), device=dev)

            poses[:, b.carrier_idx, 0] = carrier_x[rows]
            poses[:, b.carrier_idx, 1] = carrier_y[rows]
            poses[:, b.carrier_idx, 2] = table_z[rows]
            poses[:, b.carrier_idx, 3:7] = carrier_quat[rows]

            for k, p_idx in enumerate(b.planet_idxs):
                px, py = spec.peg_local_xy[k]
                poses[:, p_idx, 0] = carrier_x[rows] + cos_cy[rows] * px - sin_cy[rows] * py
                poses[:, p_idx, 1] = carrier_y[rows] + sin_cy[rows] * px + cos_cy[rows] * py
                poses[:, p_idx, 2] = table_z[rows] + spec.planet_seat_z_m + planet_settle_clearance_m
                poses[:, p_idx, 3:7] = quat_from_yaw_xyzw(planet_yaws[rows, k])

            poses[:, b.sun_idx, 0:3] = sun_pos_w[rows]
            poses[:, b.sun_idx, 3:7] = q_mount_w[rows]

            b.collection.write_body_pose_to_sim_index(body_poses=poses, env_ids=kit_ids)
            b.collection.write_body_velocity_to_sim_index(body_velocities=vels, env_ids=kit_ids)

        # 4. Command arm hold & fingers expanded inside bore
        self._set_fingers(joint_pos, inside_grasp_expand_joint_rad)
        set_robot_targets(self.robot, joint_pos, torch.zeros_like(joint_pos), self.all_joint_ids, ids)

        # 5. Store reset anchors & sync state buffers
        z_noise = (2.0 * torch.rand(num_reset, device=dev) - 1.0) * table_z_noise_m
        self.state.p_goal_est_w[ids, 0] = est_x
        self.state.p_goal_est_w[ids, 1] = est_y
        self.state.p_goal_est_w[ids, 2] = table_z + NOMINAL_SUN_SEAT_TCP_Z_OVER_TABLE_M + z_noise
        self.state.p_carrier_init_w[ids, 0] = carrier_x
        self.state.p_carrier_init_w[ids, 1] = carrier_y
        self.state.p_carrier_init_w[ids, 2] = table_z
        self.state.yaw_carrier_init[ids] = carrier_yaw
        self.state.wrist_yaw_init[ids] = yaw_from_quat_xyzw(q_mount_w)
        self.state.table_z_w[ids] = table_z
        self.state.sync_after_reset(env, ids)
