"""PPO for the residual: a smaller exploration noise, since the base already does most of the work."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg

from forgis.tasks.balance.config.sun_gear.agents.rsl_rl_ppo_cfg import PPORunnerCfg


@configclass
class ResidualPPORunnerCfg(PPORunnerCfg):
    experiment_name = "forgis_sun_residual"
    max_iterations = 800
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3),
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.008,
        max_grad_norm=1.0,
    )


@configclass
class ResidualFastPPORunnerCfg(ResidualPPORunnerCfg):
    """A little more exploration than the first residual: here the policy has the whole action range."""

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.4),
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.entropy_coef = 0.004
