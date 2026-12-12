# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab 3.0 environment configuration for the Forgis UR12e + Robotiq 2F-140 gear assembly cell."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from forgis.assets.gears import GEAR_SIZES, make_gear_collection_cfg
from forgis.assets.ur12e_cell import (
    BASE_PLATE_POS,
    BASE_PLATE_SIZE,
    CARRIER_XY_RADIUS_M,
    GROUND_PLANE_Z,
    PLATEAU_POS,
    PLATEAU_SIZE,
    PLATEAU_TOP_Z,
    TABLE_CENTER_XY,
    TCP_HEIGHT_OVER_TABLE_M,
    UR12E_ARM_JOINT_NAMES,
    build_ur12e_robotiq_2f140_cfg,
)

from ... import mdp


@configclass
class BalanceSceneCfg(InteractiveSceneCfg):
    """UR12e + Robotiq 2F-140 cell with all 4 spawnable planetary gear sizes (red, green, black, yellow)."""

    # Ground plane flush underneath both the 20 mm base plate and 25 mm plateau (z = -0.020 m)
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, GROUND_PLANE_Z)),
    )

    # Lighting
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2500.0, color=(0.85, 0.85, 0.85)),
    )

    # Square base plate under the robot: 0.40 x 0.40 x 0.020 m, top surface at z = 0.000 m
    base_plate = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BasePlate",
        spawn=sim_utils.CuboidCfg(
            size=BASE_PLATE_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.22, 0.24, 0.27),
                metallic=0.7,
                roughness=0.35,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=BASE_PLATE_POS),
    )

    # Worktable plateau in +Y: 2.00 x 2.00 x 0.025 m, centered in X, top surface at z = +0.005 m
    plateau = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Plateau",
        spawn=sim_utils.CuboidCfg(
            size=PLATEAU_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.72, 0.74, 0.76),
                metallic=0.1,
                roughness=0.55,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=PLATEAU_POS),
    )

    # UR12e (= UR10e kinematics) + Robotiq 2F-140 gripper with base at (0, 0, 0)
    robot: ArticulationCfg = build_ur12e_robotiq_2f140_cfg()

    # Complete spawnable planetary gear collection across all 4 sizes:
    # 130mm (red), 140mm (green), 150mm (black), 160mm (yellow)
    gears: RigidObjectCollectionCfg = make_gear_collection_cfg(
        sizes=GEAR_SIZES,
        include_ring=True,
        staging_z=GROUND_PLANE_Z,
    )


@configclass
class ActionsCfg:
    """Relative joint position control for the 6-DOF UR12e arm.

    The Robotiq 2F-140 gripper stays closed at the active kit's grasp width set by
    ``SunGearSceneSetter`` so zero-action holds the sun gear steadily 45 mm over the table.
    """

    arm_action: ActionTerm = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(UR12E_ARM_JOINT_NAMES),
        scale=0.025,
        use_zero_offset=True,
    )


@configclass
class ObservationsCfg:
    """Policy observation group (joint positions and velocities)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(UR12E_ARM_JOINT_NAMES))},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(UR12E_ARM_JOINT_NAMES))},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Scene setter + finger friction setup for sun-gear insertion."""

    finger_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*finger.*"),
            "static_friction_range": (0.75, 0.75),
            "dynamic_friction_range": (0.75, 0.75),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16,
        },
    )

    setup_sun_gear_scene = EventTerm(
        func=mdp.SunGearSceneSetter,
        mode="reset",
        params={
            "robot_asset_cfg": SceneEntityCfg("robot"),
            "gears_asset_cfg": SceneEntityCfg("gears"),
            "sizes": GEAR_SIZES,
            "table_center_xy": TABLE_CENTER_XY,
            "table_top_z": PLATEAU_TOP_Z,
            "tcp_height_over_table_m": TCP_HEIGHT_OVER_TABLE_M,
            "carrier_xy_radius_m": CARRIER_XY_RADIUS_M,
        },
    )


@configclass
class RewardsCfg:
    """Minimal baseline reward terms (ready to extend with gear-insertion rewards)."""

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)


@configclass
class TerminationsCfg:
    """Episode timeout termination."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class BalanceEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based RL environment for the Forgis UR12e + Robotiq 2F-140 planetary gear cell."""

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=2)
    scene: BalanceSceneCfg = BalanceSceneCfg(num_envs=1, env_spacing=5.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        """Configure simulation timing, episode length, and default viewer camera."""
        self.decimation = 2
        self.episode_length_s = 12.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        # Frame camera cleanly on the table center (0.0, 1.20) where TCP + carrier + gears sit
        self.viewer.eye = (0.85, 0.55, 0.65)
        self.viewer.lookat = (0.0, 1.20, 0.06)
