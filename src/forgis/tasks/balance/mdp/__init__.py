# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the Forgis UR12e + Robotiq 2F-140 sun-gear insertion environment."""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from .actions import CartesianServoAction, CartesianServoActionCfg  # noqa: F401
from .curriculums import adaptive_carrier_xy_curriculum, compute_next_xy_radius_m  # noqa: F401
from .d6_mount import (  # noqa: F401
    SunGearRuntimeState,
    compute_d6_mount_local_frame_xyzw,
    get_sun_gear_state,
    setup_sun_gear_d6_mount_and_friction,
)
from .events import (  # noqa: F401
    SunGearSceneSetter,
    compute_sun_gear_scene_layout,
    set_finger_joint_pos_robotiq_2f140,
)
from .observations import (  # noqa: F401
    action_delay_obs,
    carrier_drift_state,
    last_servo_action,
    observation,
    planet_peg_disturbance,
    planet_tooth_phase_err,
    sun_pos_rel_live_seat,
    sun_tilt_vector,
    sun_velocity,
    tcp_ang_vel,
    tcp_lin_vel,
    tcp_pos_rel_est,
    wrench_tared_ema,
    wrench_true_scaled,
    wrist_yaw_rel_sincos,
)
from .rewards import (  # noqa: F401
    axial_engagement,
    axial_force_l2,
    carrier_drift_penalty,
    lateral_force_l2,
    pre_mesh_hover,
    reward,
    seated_hold_bonus,
    sun_tilt_and_planet_lift_penalty,
    xy_pocket_align,
)
from .terminations import (  # noqa: F401
    carrier_pushed_away,
    force_abort,
    planet_dislodged,
    seated_success,
    termination,
)
