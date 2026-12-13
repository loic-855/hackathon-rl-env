# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adaptive success-gated curriculum expanding perceived carrier XY error from 2 mm to 8 mm."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv


def compute_next_xy_radius_m(
    current_radius_m: float,
    rolling_success_rate: float,
    *,
    min_radius_m: float = 0.002,
    max_radius_m: float = 0.008,
    step_up_m: float = 0.001,
    step_down_m: float = 0.0005,
    promote_threshold: float = 0.75,
    demote_threshold: float = 0.40,
) -> float:
    """Pure-Python curriculum transition rule (offline unit-testable)."""
    r = float(current_radius_m)
    if rolling_success_rate >= promote_threshold:
        r = min(max_radius_m, r + step_up_m)
    elif rolling_success_rate <= demote_threshold:
        r = max(min_radius_m, r - step_down_m)
    return float(min(max_radius_m, max(min_radius_m, r)))


def adaptive_carrier_xy_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | slice | torch.Tensor | None,
    *,
    min_radius_m: float = 0.002,
    max_radius_m: float = 0.008,
    step_up_m: float = 0.001,
    step_down_m: float = 0.0005,
    promote_threshold: float = 0.75,
    demote_threshold: float = 0.40,
    min_episodes_between_updates: int = 128,
) -> float:
    """Expand ``state.curriculum_xy_radius_m`` from 2 mm -> 8 mm when rolling success exceeds 75%."""
    import torch

    from .d6_mount import get_sun_gear_state

    state = get_sun_gear_state(env)
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    elif isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    elif isinstance(env_ids, torch.Tensor):
        ids = env_ids.to(device=env.device, dtype=torch.long)
    else:
        ids = torch.as_tensor(list(env_ids), device=env.device, dtype=torch.long)
    state.harvest_completed_episodes(env, ids)

    last_update_count = int(getattr(state, "_last_curriculum_episode_count", 0))
    if state.completed_episodes_count - last_update_count >= int(min_episodes_between_updates):
        state.curriculum_xy_radius_m = compute_next_xy_radius_m(
            state.curriculum_xy_radius_m,
            state.rolling_success_ema,
            min_radius_m=min_radius_m,
            max_radius_m=max_radius_m,
            step_up_m=step_up_m,
            step_down_m=step_down_m,
            promote_threshold=promote_threshold,
            demote_threshold=demote_threshold,
        )
        state._last_curriculum_episode_count = state.completed_episodes_count  # type: ignore[attr-defined]

    return state.curriculum_xy_radius_m * 1000.0
