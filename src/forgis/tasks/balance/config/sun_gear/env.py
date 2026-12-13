# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime ManagerBasedRLEnv subclass for the Forgis UR12e + inside-out Robotiq 2F-140 gear cell.

Kept in a separate module from ``env_cfg.py`` so that Isaac Lab CLI config resolution
(which imports ``env_cfg:BalanceEnvCfg`` *before* ``SimulationApp`` launches Kit) never
eagerly imports ``ManagerBasedRLEnv`` / ``InteractiveScene`` / ``pxr`` before Kit initializes
``omni.usd.libs``.
"""

from __future__ import annotations

from isaaclab.cloner import CloneCfg, InclusionSet
from isaaclab.envs import ManagerBasedRLEnv

from forgis.assets.gears import GEAR_SIZES, GearSize

from .env_cfg import BalanceEnvCfg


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
