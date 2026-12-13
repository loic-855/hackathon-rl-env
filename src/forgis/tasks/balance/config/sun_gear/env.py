# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime ManagerBasedRLEnv subclass (kept separate from env_cfg so pxr loads only after SimulationApp)."""

from __future__ import annotations

from isaaclab.cloner import CloneCfg, InclusionSet
from isaaclab.envs import ManagerBasedRLEnv

from forgis.assets.gears import GEAR_SIZES, GearSize

from .env_cfg import BalanceEnvCfg


class SunGearEnv(ManagerBasedRLEnv):
    """Spawns strictly one compatible gear kit per environment (single-size or cycled across all 4 sizes)."""

    def __init__(self, cfg: BalanceEnvCfg, render_mode: str | None = None, **kwargs):
        if cfg.kit_size is not None:
            if cfg.kit_size not in GEAR_SIZES:
                raise ValueError(f"Unknown kit_size '{cfg.kit_size}'. Expected one of {GEAR_SIZES}.")
            active_sizes: tuple[GearSize, ...] = (cfg.kit_size,)
        else:
            active_sizes = GEAR_SIZES[: min(int(cfg.scene.num_envs), len(GEAR_SIZES))]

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
