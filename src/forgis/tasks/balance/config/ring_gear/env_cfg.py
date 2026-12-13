# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab 3.0 environment configuration for Stage 3 ring-gear insertion (pre-meshed planets + sun)."""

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
    PLATEAU_POS,
    PLATEAU_SIZE,
    PLATEAU_TOP_Z,
    RING_PINCH_JOINT_RAD,
    SUN_GEAR_VIEWER_EYE,
    SUN_GEAR_VIEWER_LOOKAT,
    TABLE_CENTER_XY,
    build_ur12e_robotiq_2f140_cfg,
)

from ... import mdp


@configclass
class RingSceneCfg(InteractiveSceneCfg):
    """UR12e + Robotiq 2F-140 cell with one active compatible gear kit per env (including ring gear)."""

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
        "130mm", staging_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z, include_ring=True
    )
    kit_140mm: RigidObjectCollectionCfg | None = make_kit_collection_cfg(
        "140mm", staging_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z, include_ring=True
    )
    kit_150mm: RigidObjectCollectionCfg | None = make_kit_collection_cfg(
        "150mm", staging_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z, include_ring=True
    )
    kit_160mm: RigidObjectCollectionCfg | None = make_kit_collection_cfg(
        "160mm", staging_xy=TABLE_CENTER_XY, staging_z=PLATEAU_TOP_Z, include_ring=True
    )


@configclass
class RingActionsCfg:
    """4-DoF concentric ring-center Cartesian delta servo action."""

    cartesian_servo: ActionTerm = mdp.RingCartesianServoActionCfg(
        asset_name="robot",
        xy_scale_m=0.0010,
        z_down_scale_m=0.0015,
        z_up_scale_m=0.0012,
        yaw_scale_rad=math.radians(1.5),
        fz_max_n=18.0,
        fxy_max_n=8.0,
        min_delay_steps=1,
        max_delay_steps=2,
    )


@configclass
class RingObservationsCfg:
    """Asymmetric Actor-Critic observations (21 x 8 history actor + 32-dim privileged critic)."""

    @configclass
    class PolicyCfg(ObsGroup):
        ring_pos_rel_est = ObsTerm(func=mdp.ring_pos_rel_est)
        ring_yaw_rel_sincos = ObsTerm(func=mdp.ring_yaw_rel_sincos)
        tcp_lin_vel = ObsTerm(func=mdp.ring_tcp_lin_vel)
        tcp_ang_vel = ObsTerm(func=mdp.ring_tcp_ang_vel)
        wrench_tared_ema = ObsTerm(func=mdp.ring_wrench_tared_ema)
        last_servo_action = ObsTerm(func=mdp.last_servo_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 8
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        ring_pos_rel_live_seat = ObsTerm(func=mdp.ring_pos_rel_live_seat)
        ring_ori_rel_carrier = ObsTerm(func=mdp.ring_ori_rel_carrier)
        carrier_drift_state = ObsTerm(func=mdp.ring_carrier_drift_state)
        ring_velocity = ObsTerm(func=mdp.ring_velocity)
        wrench_true_scaled = ObsTerm(func=mdp.ring_wrench_true_scaled)
        planet_tooth_phase_err = ObsTerm(func=mdp.ring_planet_tooth_phase_err)
        finger_planet_clearance = ObsTerm(func=mdp.ring_finger_planet_clearance)
        action_delay_obs = ObsTerm(func=mdp.ring_action_delay_obs)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RingEventCfg:
    """Pre-startup collision filters, startup rim-pinch D6 + 5 base RevoluteJoints, and 45-deg corridor reset."""

    prestartup_collision_filters = EventTerm(
        func=mdp.prestartup_ring_collision_filters,
        mode="prestartup",
    )

    setup_d6_mount_and_friction = EventTerm(
        func=mdp.setup_ring_gear_d6_mount_and_friction,
        mode="startup",
        params={
            "ecc_xy_m": D6_GRASP_ECC_XY_M,
            "ecc_tilt_rad": D6_GRASP_ECC_TILT_RAD,
            "compliance_scale_range": (0.80, 1.40),
            "tooth_mu_range": (0.15, 0.35),
            "table_mu_range": (0.30, 0.65),
            "planet_peg_damping_range": (0.015, 0.060),
        },
    )

    setup_ring_gear_scene = EventTerm(
        func=mdp.RingGearSceneSetter,
        mode="reset",
        params={
            "robot_asset_cfg": SceneEntityCfg("robot"),
            "table_center_xy": TABLE_CENTER_XY,
            "table_top_z": PLATEAU_TOP_Z,
            "ring_hover_clearance_range_m": (0.003, 0.008),
            "init_curriculum_xy_radius_m": 0.0015,
            "carrier_yaw_range": (0.0, 0.5 * math.pi),
            "corridor_jitter_rad": math.radians(5.0),
            "table_z_noise_m": 0.0015,
            "ring_pinch_joint_rad": RING_PINCH_JOINT_RAD,
            "warm_ik_iterations": 8,
        },
    )


@configclass
class RingRewardsCfg:
    """Symmetry-free ring-insertion rewards allowing +-10 deg loose-carrier slip."""

    xy_ring_align = RewTerm(func=mdp.ring_xy_align, weight=0.6)
    pre_mesh_hover = RewTerm(func=mdp.ring_pre_mesh_hover, weight=0.2)
    axial_engagement = RewTerm(func=mdp.ring_axial_engagement, weight=2.5)
    seated_hold_bonus = RewTerm(func=mdp.ring_seated_hold_bonus, weight=400.0, params={"hold_steps": 5})

    carrier_slip_penalty = RewTerm(
        func=mdp.ring_carrier_slip_penalty,
        weight=-2.0,
        params={"slide_deadband_m": 0.003, "yaw_deadband_deg": 10.0},
    )
    lateral_force_l2 = RewTerm(func=mdp.ring_lateral_force_l2, weight=-0.05, params={"soft_limit_n": 4.0})
    axial_force_l2 = RewTerm(func=mdp.ring_axial_force_l2, weight=-0.02, params={"soft_limit_n": 10.0})
    ring_tilt = RewTerm(func=mdp.ring_tilt_penalty, weight=-2.0, params={"tilt_deadband_deg": 1.5})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.015)
    action_l2 = RewTerm(func=mdp.action_l2, weight=-0.002)
    time_penalty = RewTerm(func=mdp.time_penalty, weight=-0.25)


@configclass
class RingTerminationsCfg:
    """Timeout, seated-hold success, excess carrier slip (>12 deg / >18 mm), and force abort."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    seated_success = DoneTerm(func=mdp.ring_seated_success, params={"hold_steps": 5})
    carrier_excess_slip = DoneTerm(
        func=mdp.ring_carrier_excess_slip, params={"max_yaw_deg": 12.0, "max_slide_m": 0.018}
    )
    force_abort = DoneTerm(func=mdp.ring_force_abort, params={"max_force_n": 45.0})


@configclass
class RingCurriculumCfg:
    """Success-gated curriculum expanding carrier XY error radius from 1.5 mm to 6.0 mm."""

    carrier_xy_radius = CurrTerm(
        func=mdp.ring_adaptive_xy_curriculum,
        params={
            "min_radius_m": 0.0015,
            "max_radius_m": 0.0060,
            "step_up_m": 0.0005,
            "step_down_m": 0.0005,
            "promote_threshold": 0.75,
            "demote_threshold": 0.40,
            "min_episodes_between_updates": 128,
        },
    )


@configclass
class RingEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based RL environment for side-pinch ring-gear insertion (20 Hz)."""

    kit_size: GearSize | None = None

    decimation: int = 6
    episode_length_s: float = 10.0
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=6,
        physics=PhysxCfg(
            gpu_max_rigid_patch_count=1 << 20,  # 1,048,576 patches (>4x 247k peak)
            gpu_max_rigid_contact_count=1 << 23,  # 8,388,608 contacts
            gpu_collision_stack_size=1 << 29,  # 512 MB (>3x 165 MB peak, fits 24 GB A10G)
            gpu_found_lost_pairs_capacity=1 << 23,
            gpu_found_lost_aggregate_pairs_capacity=1 << 25,
            gpu_total_aggregate_pairs_capacity=1 << 22,
            gpu_heap_capacity=1 << 28,  # 256 MB
            gpu_temp_buffer_capacity=1 << 26,  # 64 MB
        ),
    )
    scene: RingSceneCfg = RingSceneCfg(num_envs=1, env_spacing=5.0, replicate_physics=False)
    actions: RingActionsCfg = RingActionsCfg()
    observations: RingObservationsCfg = RingObservationsCfg()
    events: RingEventCfg = RingEventCfg()
    rewards: RingRewardsCfg = RingRewardsCfg()
    terminations: RingTerminationsCfg = RingTerminationsCfg()
    curriculum: RingCurriculumCfg = RingCurriculumCfg()

    def __post_init__(self) -> None:
        self.sim.render_interval = self.decimation
        self.viewer.eye = SUN_GEAR_VIEWER_EYE
        self.viewer.lookat = SUN_GEAR_VIEWER_LOOKAT
