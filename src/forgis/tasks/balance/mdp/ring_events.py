# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GPU-vectorized reset event for ring-gear insertion (pre-meshed planets+sun & 45-deg finger corridor)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from forgis.assets.gears import GEAR_KITS, GEAR_SIZES, GearSize
from forgis.assets.ur12e_cell import (
    PLATEAU_TOP_Z,
    RING_PINCH_JOINT_RAD,
    TABLE_CENTER_XY,
    TOP_DOWN_WRIST_QUAT_XYZW,
    UR12E_ARM_JOINT_NAMES,
    WRIST_TO_TCP_Z_M,
)

from .d6_mount import (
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
from .ring_state import RingGearRuntimeState, RingKitBinding

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv

# Midpoint between 6.0 mm (130/140mm) and 7.0 mm (150/160mm) seated ring-bottom Z above table
_NOMINAL_RING_SEAT_Z_OVER_TABLE_M: float = 0.0065


class RingGearSceneSetter(ManagerTermBase):
    """Places loose carrier + meshed sun & 4 planets, approaches in 45-deg corridor, and spawns ring at zero preload."""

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

        # Bind active per-size RigidObjectCollections (must include ring!)
        kit_bindings: list[RingKitBinding] = []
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
                RingKitBinding(
                    size=size,
                    collection=coll,
                    carrier_idx=name_to_idx[carrier_key],
                    planet_idxs=planet_idxs,
                    planet_idxs_t=torch.tensor(planet_idxs, device=dev, dtype=torch.long),
                    sun_idx=name_to_idx[f"gear_{size}_sun"],
                    ring_idx=name_to_idx[f"gear_{size}_ring"],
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

        self.state = RingGearRuntimeState(
            env=env,
            robot=self.robot,
            eef_body_idx=self.eef_body_idx,
            kit_bindings=kit_bindings,
            active_size_indices=active_size_indices,
            active_sizes=active_sizes,  # type: ignore[arg-type]
        )
        self.state.curriculum_xy_radius_m = float(params["init_curriculum_xy_radius_m"])
        env.ring_gear_state = self.state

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
            # Nominal near-rim hover point (shifted -60 mm in Y toward robot base)
            nominal_tcp = env.scene.env_origins[env0] + torch.tensor(
                [[table_center_xy[0], table_center_xy[1] - 0.060, table_top_z + 0.036]], device=env.device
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
        ring_hover_clearance_range_m: tuple[float, float] = (0.003, 0.008),
        init_curriculum_xy_radius_m: float = 0.0015,
        carrier_yaw_range: tuple[float, float] = (0.0, 0.5 * math.pi),
        corridor_jitter_rad: float = math.radians(5.0),
        table_z_noise_m: float = 0.0015,
        ring_pinch_joint_rad: float = RING_PINCH_JOINT_RAD,
        warm_ik_iterations: int = 8,
    ) -> None:
        ids = resolve_env_ids(env_ids, self.state.all_env_ids)
        num_reset = len(ids)
        if num_reset == 0:
            return
        dev = env.device

        # 0. Harvest completed episodes before resetting buffers
        self.state.harvest_completed_episodes(env, ids)

        origins = env.scene.env_origins[ids]
        est_x = origins[:, 0] + table_center_xy[0]
        est_y = origins[:, 1] + table_center_xy[1]
        table_z = origins[:, 2] + table_top_z

        # 1. Sample loose carrier inside curriculum disk + random carrier yaw in [0, pi/2)
        r_disk = self.state.curriculum_xy_radius_m * torch.sqrt(torch.rand(num_reset, device=dev))
        theta_disk = (2.0 * math.pi) * torch.rand(num_reset, device=dev)
        carrier_x = est_x + r_disk * torch.cos(theta_disk)
        carrier_y = est_y + r_disk * torch.sin(theta_disk)

        c_lo, c_hi = carrier_yaw_range
        carrier_yaw = c_lo + (c_hi - c_lo) * torch.rand(num_reset, device=dev)
        carrier_quat = quat_from_yaw_xyzw(carrier_yaw)
        cos_cy, sin_cy = torch.cos(carrier_yaw), torch.sin(carrier_yaw)

        # 2. Choose collision-free 45-deg inter-planet corridor on the robot-facing side (225 deg or 315 deg)
        #    so the inner pink fingertip descends cleanly between adjacent planets with >11 mm clearance/side
        quadrant = torch.randint(2, 4, (num_reset,), device=dev).float()  # {2, 3} -> 225 deg or 315 deg (-Y side)
        jitter = (2.0 * torch.rand(num_reset, device=dev) - 1.0) * corridor_jitter_rad
        corridor_angle = carrier_yaw + (quadrant + 0.5) * (0.5 * math.pi) + jitter
        # Wrap wrist_yaw_init into [-pi, pi] so wrist_3 stays far from joint limits
        wrist_yaw_init = torch.atan2(
            torch.sin(corridor_angle - self.state.jaw_angle_frame0),
            torch.cos(corridor_angle - self.state.jaw_angle_frame0),
        )

        # 3. Compute rim TCP target placing ring bottom U(3, 8) mm above planets centered on (est_x, est_y)
        h_lo, h_hi = ring_hover_clearance_range_m
        hover = h_lo + (h_hi - h_lo) * torch.rand(num_reset, device=dev)
        target_ring_bot_w = torch.stack((est_x, est_y, table_z + self.state.planet_top_z[ids] + hover), dim=-1)
        q_ring_target = quat_from_yaw_xyzw(wrist_yaw_init)
        target_tcp_w = target_ring_bot_w + quat_apply_xyzw(q_ring_target, self.state.ring_grasp_local1[ids])
        target_wrist_quat_w = quat_mul_xyzw(q_ring_target, self.target_wrist_quat.expand(num_reset, 4))

        home_arm_q = self._get_home_arm_q(env, ids, table_center_xy, table_top_z, ring_pinch_joint_rad)
        seed_arm_q = home_arm_q.unsqueeze(0).repeat(num_reset, 1)
        seed_arm_q[:, 5] -= wrist_yaw_init
        seed_arm_q = torch.clamp(seed_arm_q, self._q_min[ids] + 0.05, self._q_max[ids] - 0.05)

        joint_pos = self._solve_tcp_ik(
            ids, target_tcp_w, target_wrist_quat_w, ring_pinch_joint_rad, seed_arm_q, warm_ik_iterations
        )

        # Exact zero-preload D6 ring pose from achieved wrist pose
        eef_pos_w = self.robot.data.body_pos_w.torch[ids, self.eef_body_idx]
        eef_quat_w = self.robot.data.body_quat_w.torch[ids, self.eef_body_idx]
        p_mount_w = eef_pos_w + quat_apply_xyzw(eef_quat_w, self.state.mount_local_pos0[ids])
        q_mount_w = quat_mul_xyzw(eef_quat_w, self.state.mount_local_quat0_xyzw[ids])
        q_mount_w = q_mount_w / torch.linalg.norm(q_mount_w, dim=-1, keepdim=True).clamp(min=1.0e-8)
        ring_pos_w = p_mount_w - quat_apply_xyzw(q_mount_w, self.state.ring_grasp_local1[ids])

        # 4. Pre-meshed sun + 4 planets on carrier (STL-verified zero-overlap tooth phase formula)
        psi_s = (2.0 * math.pi) * torch.rand(num_reset, device=dev)  # randomizes full ring-vs-planet tooth phase
        sun_yaw_w = carrier_yaw + psi_s
        phi_s = self.state.sun_tip_phase_rad[ids]
        z_s = self.state.sun_teeth[ids]
        backlash_jitter = (2.0 * torch.rand((num_reset, 4), device=dev) - 1.0) * math.radians(0.4)

        # 5. Write poses & zero velocities on GPU for each active kit collection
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

            # Loose carrier
            poses[:, b.carrier_idx, 0] = carrier_x[rows]
            poses[:, b.carrier_idx, 1] = carrier_y[rows]
            poses[:, b.carrier_idx, 2] = table_z[rows]
            poses[:, b.carrier_idx, 3:7] = carrier_quat[rows]

            # Seated sun gear at center of carrier plate
            poses[:, b.sun_idx, 0] = carrier_x[rows]
            poses[:, b.sun_idx, 1] = carrier_y[rows]
            poses[:, b.sun_idx, 2] = table_z[rows] + spec.plate_thickness_m
            poses[:, b.sun_idx, 3:7] = quat_from_yaw_xyzw(sun_yaw_w[rows])

            # 4 seated planets pre-meshed cleanly with the sun gear
            for k, p_idx in enumerate(b.planet_idxs):
                px, py = spec.peg_local_xy[k]
                ak = k * 0.5 * math.pi
                psi_pk = 2.0 * ak - psi_s[rows] - 2.0 * phi_s[rows] + math.pi + math.pi / z_s[rows]
                p_yaw_w = carrier_yaw[rows] + psi_pk + backlash_jitter[rows, k]
                poses[:, p_idx, 0] = carrier_x[rows] + cos_cy[rows] * px - sin_cy[rows] * py
                poses[:, p_idx, 1] = carrier_y[rows] + sin_cy[rows] * px + cos_cy[rows] * py
                poses[:, p_idx, 2] = table_z[rows] + spec.planet_seat_z_m
                poses[:, p_idx, 3:7] = quat_from_yaw_xyzw(p_yaw_w)

            # Ring gear held at zero-preload rim-pinch pose
            poses[:, b.ring_idx, 0:3] = ring_pos_w[rows]
            poses[:, b.ring_idx, 3:7] = q_mount_w[rows]

            b.collection.write_body_pose_to_sim_index(body_poses=poses, env_ids=kit_ids)
            b.collection.write_body_velocity_to_sim_index(body_velocities=vels, env_ids=kit_ids)

        # 6. Command arm hold & fingers pinched inward onto the 10-12 mm ring wall
        self._set_fingers(joint_pos, ring_pinch_joint_rad)
        set_robot_targets(self.robot, joint_pos, torch.zeros_like(joint_pos), self.all_joint_ids, ids)

        # 7. Store reset anchors & sync state buffers
        z_noise = (2.0 * torch.rand(num_reset, device=dev) - 1.0) * table_z_noise_m
        self.state.p_goal_est_w[ids, 0] = est_x
        self.state.p_goal_est_w[ids, 1] = est_y
        self.state.p_goal_est_w[ids, 2] = table_z + _NOMINAL_RING_SEAT_Z_OVER_TABLE_M + z_noise
        self.state.p_carrier_init_w[ids, 0] = carrier_x
        self.state.p_carrier_init_w[ids, 1] = carrier_y
        self.state.p_carrier_init_w[ids, 2] = table_z
        self.state.yaw_carrier_init[ids] = carrier_yaw
        self.state.ring_yaw_init[ids] = yaw_from_quat_xyzw(q_mount_w)
        self.state.table_z_w[ids] = table_z
        self.state.sync_after_reset(env, ids)
