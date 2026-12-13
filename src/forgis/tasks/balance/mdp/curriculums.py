# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adaptive success-gated curriculum expanding carrier XY error radius from 2 mm to 8 mm."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .d6_mount import resolve_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def adaptive_carrier_xy_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    *,
    min_radius_m: float = 0.002,
    max_radius_m: float = 0.008,
    step_up_m: float = 0.001,
    step_down_m: float = 0.0005,
    promote_threshold: float = 0.75,
    demote_threshold: float = 0.40,
    min_episodes_between_updates: int = 128,
) -> float:
    """Adjust ``curriculum_xy_radius_m`` based on rolling episode success rate."""
    s = env.sun_gear_state
    s.harvest_completed_episodes(env, resolve_env_ids(env_ids, s.all_env_ids))

    if s.completed_episodes_count - s.last_curriculum_episode_count >= min_episodes_between_updates:
        r = s.curriculum_xy_radius_m
        if s.rolling_success_ema >= promote_threshold:
            r += step_up_m
        elif s.rolling_success_ema <= demote_threshold:
            r -= step_down_m
        s.curriculum_xy_radius_m = min(max_radius_m, max(min_radius_m, r))
        s.last_curriculum_episode_count = s.completed_episodes_count

    return s.curriculum_xy_radius_m * 1000.0
