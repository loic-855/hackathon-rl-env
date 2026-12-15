"""Residual sun-gear insertion: PPO correction on top of the real pipeline's scripted strategy."""

import gymnasium as gym

gym.register(
    id="Forgis-Sun-Residual",
    entry_point="forgis.tasks.balance.config.sun_gear.env:SunGearEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:ResidualSunEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:ResidualPPORunnerCfg",
        "rsl_rl_ppo_cfg_entry_point": f"{__name__}.agents:ResidualPPORunnerCfg",
    },
)

for task, cfg in (
    ("Forgis-Sun-Residual-Fast", "ResidualSunFastEnvCfg"),
    ("Forgis-Sun-Residual-10Hz", "ResidualSun10HzEnvCfg"),
):
    gym.register(
        id=task,
        entry_point="forgis.tasks.balance.config.sun_gear.env:SunGearEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{cfg}",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:ResidualFastPPORunnerCfg",
            "rsl_rl_ppo_cfg_entry_point": f"{__name__}.agents:ResidualFastPPORunnerCfg",
        },
    )
