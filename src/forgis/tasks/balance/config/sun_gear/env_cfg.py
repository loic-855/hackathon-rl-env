# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab 3.0 environment configuration for size-blind loose-carrier sun-gear insertion."""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg

from forgis.assets.gears import GearSize, make_kit_collection_cfg
from forgis.assets.ur12e_cell import (
    BASE_PLATE_POS,
    BASE_PLATE_SIZE,
    D6_GRASP_ECC_TILT_RAD,
    D6_GRASP_ECC_XY_M,
    GROUND_PLANE_Z,
    INSIDE_GRASP_EXPAND_JOINT_RAD,
    PLATEAU_POS,
    PLATEAU_SIZE,
    PLATEAU_TOP_Z,
    SUN_GEAR_VIEWER_EYE,
    SUN_GEAR_VIEWER_LOOKAT,
    TABLE_CENTER_XY,
    build_ur12e_robotiq_2f140_cfg,
)

from ... import mdp


@configclass
class BalanceSceneCfg(InteractiveSceneCfg):
    """UR12e + inside-out Robotiq 2F-140 cell with one active compatible gear kit per env."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, GROUND_PLANE_Z)),
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2500.0, color=(0.85, 0.85, 0.85)),
    )
    base_plate = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BasePlate",
        spawn=sim_utils.CuboidCfg(
            size=BASE_PLATE_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.22, 0.24, 0.27), metallic=0.7, roughness=0.35),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=BASE_PLATE_POS),
    )
    plateau = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Plateau",
        spawn=sim_utils.CuboidCfg(
            size=PLATEAU_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.50, dynamic_friction=0.45, restitution=0.0
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.74, 0.76), metallic=0.1, roughness=0.55),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=PLATEAU_POS),
    )

    robot: ArticulationCfg = build_ur12e_robotiq_2f140_cfg()

    kit_130mm: RigidObjectCollectionCfg | None = make_kit_collection_cfg(
        "130mm", staging_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z
    )
    kit_140mm: RigidObjectCollectionCfg | None = make_kit_collection_cfg(
        "140mm", staging_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z
    )
    kit_150mm: RigidObjectCollectionCfg | None = make_kit_collection_cfg(
        "150mm", staging_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z
    )
    kit_160mm: RigidObjectCollectionCfg | None = make_kit_collection_cfg(
        "160mm", staging_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z
    )


@configclass
class ActionsCfg:
    """4-DoF task-frame Cartesian delta servo action."""

    cartesian_servo: ActionTerm = mdp.CartesianServoActionCfg(
        asset_name="robot",
        xy_scale_m=0.0015,
        z_down_scale_m=0.0020,
        z_up_scale_m=0.0015,
        yaw_scale_rad=math.radians(4.5),
        fz_max_n=18.0,
        fxy_max_n=8.0,
        min_delay_steps=1,
        max_delay_steps=2,
    )


@configclass
class ObservationsCfg:
    """Asymmetric Actor-Critic observations (21 x 8 history actor + 34-dim privileged critic)."""

    @configclass
    class PolicyCfg(ObsGroup):
        tcp_pos_rel_est = ObsTerm(func=mdp.tcp_pos_rel_est)
        wrist_yaw_rel_sincos = ObsTerm(func=mdp.wrist_yaw_rel_sincos)
        tcp_lin_vel = ObsTerm(func=mdp.tcp_lin_vel)
        tcp_ang_vel = ObsTerm(func=mdp.tcp_ang_vel)
        wrench_tared_ema = ObsTerm(func=mdp.wrench_tared_ema)
        last_servo_action = ObsTerm(func=mdp.last_servo_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 8
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        sun_pos_rel_live_seat = ObsTerm(func=mdp.sun_pos_rel_live_seat)
        carrier_drift_state = ObsTerm(func=mdp.carrier_drift_state)
        sun_tilt_vector = ObsTerm(func=mdp.sun_tilt_vector)
        sun_velocity = ObsTerm(func=mdp.sun_velocity)
        wrench_true_scaled = ObsTerm(func=mdp.wrench_true_scaled)
        planet_tooth_phase_err = ObsTerm(func=mdp.planet_tooth_phase_err)
        planet_peg_disturbance = ObsTerm(func=mdp.planet_peg_disturbance)
        action_delay_obs = ObsTerm(func=mdp.action_delay_obs)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Pre-startup collision filters, startup D6 mount + friction DR, and GPU-vectorized episode reset."""

    prestartup_collision_filters = EventTerm(
        func=mdp.prestartup_sun_collision_filters,
        mode="prestartup",
    )

    setup_d6_mount_and_friction = EventTerm(
        func=mdp.setup_sun_gear_d6_mount_and_friction,
        mode="startup",
        params={
            "ecc_xy_m": D6_GRASP_ECC_XY_M,
            "ecc_tilt_rad": D6_GRASP_ECC_TILT_RAD,
            "compliance_scale_range": (0.70, 1.30),
            "tooth_mu_range": (0.15, 0.35),
            "table_mu_range": (0.35, 0.65),
            "planet_peg_damping_range": (0.015, 0.060),
        },
    )

    setup_sun_gear_scene = EventTerm(
        func=mdp.SunGearSceneSetter,
        mode="reset",
        params={
            "robot_asset_cfg": SceneEntityCfg("robot"),
            "table_center_xy": TABLE_CENTER_XY,
            "table_top_z": PLATEAU_TOP_Z,
            "sun_hover_clearance_range_m": (0.003, 0.008),
            "init_curriculum_xy_radius_m": 0.002,
            "carrier_yaw_range": (0.0, 0.5 * math.pi),
            "wrist_yaw_init_range": (-0.5 * math.pi, 0.5 * math.pi),
            "table_z_noise_m": 0.0015,
            "inside_grasp_expand_joint_rad": INSIDE_GRASP_EXPAND_JOINT_RAD,
            "warm_ik_iterations": 6,
        },
    )


@configclass
class RewardsCfg:
    """Symmetry-free, loose-carrier-safe sun-gear insertion rewards."""

    xy_pocket_align = RewTerm(func=mdp.xy_pocket_align, weight=0.6)
    pre_mesh_hover = RewTerm(func=mdp.pre_mesh_hover, weight=0.2)
    axial_engagement = RewTerm(func=mdp.axial_engagement, weight=2.5)
    seated_hold_bonus = RewTerm(func=mdp.seated_hold_bonus, weight=400.0, params={"hold_steps": 5})

    carrier_drift_penalty = RewTerm(func=mdp.carrier_drift_penalty, weight=-3.0, params={"deadband_m": 0.0015})
    lateral_force_l2 = RewTerm(func=mdp.lateral_force_l2, weight=-0.05, params={"soft_limit_n": 3.5})
    axial_force_l2 = RewTerm(func=mdp.axial_force_l2, weight=-0.02, params={"soft_limit_n": 10.0})
    sun_tilt_and_planet_lift = RewTerm(
        func=mdp.sun_tilt_and_planet_lift_penalty,
        weight=-2.0,
        params={"tilt_deadband_deg": 2.0, "lift_deadband_m": 0.001},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.015)
    action_l2 = RewTerm(func=mdp.action_l2, weight=-0.002)
    time_penalty = RewTerm(func=mdp.time_penalty, weight=-0.25)


@configclass
class TerminationsCfg:
    """Timeout, seated-hold success, and loose-carrier/force safety terminations."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    seated_success = DoneTerm(func=mdp.seated_success, params={"hold_steps": 5})
    carrier_pushed_away = DoneTerm(func=mdp.carrier_pushed_away, params={"max_slide_m": 0.012})
    planet_dislodged = DoneTerm(func=mdp.planet_dislodged, params={"max_lift_m": 0.004, "max_radial_m": 0.003})
    force_abort = DoneTerm(func=mdp.force_abort, params={"max_force_n": 35.0})


@configclass
class CurriculumCfg:
    """Success-gated curriculum expanding carrier XY error radius from 2 mm to 8 mm."""

    carrier_xy_radius = CurrTerm(
        func=mdp.adaptive_carrier_xy_curriculum,
        params={
            "min_radius_m": 0.002,
            "max_radius_m": 0.008,
            "step_up_m": 0.001,
            "step_down_m": 0.0005,
            "promote_threshold": 0.75,
            "demote_threshold": 0.40,
            "min_episodes_between_updates": 128,
        },
    )


@configclass
class BalanceEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based RL environment for size-blind loose-carrier sun-gear insertion (20 Hz)."""

    kit_size: GearSize | None = None

    decimation: int = 6
    episode_length_s: float = 8.0
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=6,
        physics=PhysxCfg(
            gpu_max_rigid_patch_count=1 << 20,  # 1,048,576 patches
            gpu_max_rigid_contact_count=1 << 23,  # 8,388,608 contacts
            gpu_collision_stack_size=1 << 29,  # 512 MB (fits 24 GB A10G)
            gpu_found_lost_pairs_capacity=1 << 23,
            gpu_found_lost_aggregate_pairs_capacity=1 << 25,
            gpu_total_aggregate_pairs_capacity=1 << 22,
            gpu_heap_capacity=1 << 28,  # 256 MB
            gpu_temp_buffer_capacity=1 << 26,  # 64 MB
        ),
    )
    scene: BalanceSceneCfg = BalanceSceneCfg(num_envs=1, env_spacing=5.0, replicate_physics=False)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        self.sim.render_interval = self.decimation
        self.viewer.eye = SUN_GEAR_VIEWER_EYE
        self.viewer.lookat = SUN_GEAR_VIEWER_LOOKAT
