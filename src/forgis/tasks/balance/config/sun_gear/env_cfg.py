# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab 3.0 environment configuration for the Forgis UR12e + inside-out Robotiq 2F-140 cell."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.cloner import CloneCfg, InclusionSet
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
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

from forgis.assets.gears import GEAR_SIZES, GearSize, make_single_kit_collection_cfg
from forgis.assets.ur12e_cell import (
    BASE_PLATE_POS,
    BASE_PLATE_SIZE,
    CARRIER_XY_RADIUS_M,
    GROUND_PLANE_Z,
    INSIDE_GRASP_EXPAND_JOINT_RAD,
    INSIDE_GRASP_INIT_JOINT_RAD,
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
    """UR12e + inside-out Robotiq 2F-140 cell with one active compatible gear kit per env (no side gears)."""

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

    # UR12e (= UR10e kinematics) + Robotiq 2F-140 with slim pink inside-out fingertips at (0, 0, 0)
    robot: ArticulationCfg = build_ur12e_robotiq_2f140_cfg()

    # Compatible gear kits (red 130mm, green 140mm, black 150mm, yellow 160mm).
    # Each env spawns ONLY its own active kit (6 parts: carrier + 4 planets + sun) via CloneCfg InclusionSets.
    kit_130mm: RigidObjectCollectionCfg | None = make_single_kit_collection_cfg(
        "130mm", include_ring=False, staging_origin_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z
    )
    kit_140mm: RigidObjectCollectionCfg | None = make_single_kit_collection_cfg(
        "140mm", include_ring=False, staging_origin_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z
    )
    kit_150mm: RigidObjectCollectionCfg | None = make_single_kit_collection_cfg(
        "150mm", include_ring=False, staging_origin_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z
    )
    kit_160mm: RigidObjectCollectionCfg | None = make_single_kit_collection_cfg(
        "160mm", include_ring=False, staging_origin_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z
    )


@configclass
class ActionsCfg:
    """Relative joint position control for the 6-DOF UR12e arm.

    The slim pink inside-out Robotiq 2F-140 fingertips remain expanded outward against the
    Ø 22 mm sun-gear bore as commanded by ``SunGearSceneSetter``.
    """

    arm_action: ActionTerm = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(UR12E_ARM_JOINT_NAMES),
        scale=0.025,
        use_zero_offset=True,
    )


@configclass
class ObservationsCfg:
    """Policy observation group (arm joint positions and velocities)."""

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
    """Scene setter for inside-out sun-gear insertion (zero side gears)."""

    setup_sun_gear_scene = EventTerm(
        func=mdp.SunGearSceneSetter,
        mode="reset",
        params={
            "robot_asset_cfg": SceneEntityCfg("robot"),
            "table_center_xy": TABLE_CENTER_XY,
            "table_top_z": PLATEAU_TOP_Z,
            "tcp_height_over_table_m": TCP_HEIGHT_OVER_TABLE_M,
            "carrier_xy_radius_m": CARRIER_XY_RADIUS_M,
            "inside_grasp_init_joint_rad": INSIDE_GRASP_INIT_JOINT_RAD,
            "inside_grasp_expand_joint_rad": INSIDE_GRASP_EXPAND_JOINT_RAD,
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
    """Manager-based RL environment for the Forgis UR12e + inside-out Robotiq 2F-140 gear cell."""

    # Optional single-size override (e.g. "130mm", "140mm", "150mm", "160mm").
    # When None: cycles evenly across all 4 sizes across parallel envs (1 kit per env, zero side gears).
    kit_size: GearSize | None = None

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
        self.viewer.eye = (0.75, 0.65, 0.55)
        self.viewer.lookat = (0.0, 1.20, 0.05)


class SunGearEnv(ManagerBasedRLEnv):
    """ManagerBasedRLEnv that ensures ONLY the active compatible gear kit spawns in each environment.

    - With ``num_envs == 1`` (or explicit ``cfg.kit_size``): keeps only that single ``kit_<size>``
      on ``cfg.scene`` (6 gear bodies total, zero unused gears anywhere).
    - With ``num_envs >= 2`` and ``cfg.kit_size is None``: configures Isaac Lab 3.0's native
      ``CloneCfg(replicate_physics=False, clone_combinations=...)`` so ``env_0`` gets red ``130mm``,
      ``env_1`` gets green ``140mm``, ``env_2`` gets black ``150mm``, ``env_3`` gets yellow ``160mm``,
      and so on — still strictly 6 gear bodies per env and zero gears on the side.
    """

    def __init__(self, cfg: BalanceEnvCfg, render_mode: str | None = None, **kwargs):
        num_envs = int(cfg.scene.num_envs)
        if cfg.kit_size is not None:
            if cfg.kit_size not in GEAR_SIZES:
                raise ValueError(f"Unknown kit_size '{cfg.kit_size}'. Expected one of {GEAR_SIZES}.")
            active_sizes: tuple[GearSize, ...] = (cfg.kit_size,)
        else:
            active_sizes = GEAR_SIZES[: min(num_envs, len(GEAR_SIZES))]

        # Prune unused kit_<size> collections so they are never spawned
        for size in GEAR_SIZES:
            if size not in active_sizes:
                setattr(cfg.scene, f"kit_{size}", None)

        if len(active_sizes) > 1:
            cfg.scene.clone_cfg = CloneCfg(
                replicate_physics=False,
                clone_combinations=[InclusionSet(assets=[f"kit_{size}"]) for size in active_sizes],
            )
        else:
            cfg.scene.clone_cfg = CloneCfg(replicate_physics=True)

        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
