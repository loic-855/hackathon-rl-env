# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the Forgis UR12e + Robotiq 2F-140 sun-gear insertion task."""

from isaaclab.envs.mdp import action_l2, action_rate_l2, time_out  # noqa: F401

from .actions import CartesianServoAction, CartesianServoActionCfg  # noqa: F401
from .curriculums import adaptive_carrier_xy_curriculum  # noqa: F401
from .d6_mount import (  # noqa: F401
    SunGearRuntimeState,
    prestartup_sun_collision_filters,
    setup_sun_gear_d6_mount_and_friction,
)
from .events import SunGearSceneSetter  # noqa: F401
from .observations import (  # noqa: F401
    action_delay_obs,
    carrier_drift_state,
    last_servo_action,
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
    seated_hold_bonus,
    sun_tilt_and_planet_lift_penalty,
    time_penalty,
    xy_pocket_align,
)
from .terminations import carrier_pushed_away, force_abort, planet_dislodged, seated_success  # noqa: F401
from .ring_actions import RingCartesianServoAction, RingCartesianServoActionCfg  # noqa: F401
from .ring_events import RingGearSceneSetter  # noqa: F401
from .ring_mdp import (  # noqa: F401
    ring_action_delay_obs,
    ring_adaptive_xy_curriculum,
    ring_axial_engagement,
    ring_axial_force_l2,
    ring_carrier_drift_state,
    ring_carrier_excess_slip,
    ring_carrier_slip_penalty,
    ring_finger_planet_clearance,
    ring_force_abort,
    ring_lateral_force_l2,
    ring_ori_rel_carrier,
    ring_planet_tooth_phase_err,
    ring_pos_rel_est,
    ring_pos_rel_live_seat,
    ring_pre_mesh_hover,
    ring_seated_hold_bonus,
    ring_seated_success,
    ring_tcp_ang_vel,
    ring_tcp_lin_vel,
    ring_tilt_penalty,
    ring_velocity,
    ring_wrench_tared_ema,
    ring_wrench_true_scaled,
    ring_xy_align,
    ring_yaw_rel_sincos,
)
from .ring_state import (  # noqa: F401
    RingGearRuntimeState,
    prestartup_ring_collision_filters,
    setup_ring_gear_d6_mount_and_friction,
)
