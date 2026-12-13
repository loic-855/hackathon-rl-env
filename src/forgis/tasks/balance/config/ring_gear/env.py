# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime ManagerBasedRLEnv subclass for ring-gear insertion (kept separate from env_cfg for Kit)."""

from __future__ import annotations

from isaaclab.cloner import CloneCfg, InclusionSet
from isaaclab.envs import ManagerBasedRLEnv

from forgis.assets.gears import GEAR_SIZES, GearSize

from ..sun_gear.env import _scale_physx_gpu_buffers
from .env_cfg import RingEnvCfg


class RingGearEnv(ManagerBasedRLEnv):
    """Spawns strictly one compatible gear kit (carrier + 4 planets + sun + ring) per environment."""

    def __init__(self, cfg: RingEnvCfg, render_mode: str | None = None, **kwargs):
        _scale_physx_gpu_buffers(cfg.sim, int(cfg.scene.num_envs))
        if cfg.kit_size is not None:
            if cfg.kit_size not in GEAR_SIZES:
                raise ValueError(f"Unknown kit_size '{cfg.kit_size}'. Expected one of {GEAR_SIZES}.")
            active_sizes: tuple[GearSize, ...] = (cfg.kit_size,)
        else:
            active_sizes = GEAR_SIZES[: min(int(cfg.scene.num_envs), len(GEAR_SIZES))]

        for size in GEAR_SIZES:
            if size not in active_sizes:
                setattr(cfg.scene, f"kit_{size}", None)

        cfg.scene.replicate_physics = False
        if len(active_sizes) > 1:
            cfg.scene.clone_cfg = CloneCfg(
                replicate_physics=False,
                clone_combinations=[InclusionSet(assets=[f"kit_{size}"]) for size in active_sizes],
            )
        else:
            cfg.scene.clone_cfg = CloneCfg(replicate_physics=False)

        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
