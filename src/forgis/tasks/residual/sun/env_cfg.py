"""Loic's sun-gear environment with the residual action, two more actor observations and sim-to-real hardening
on by default (the values of his gpu3_sim2real_hardened run)."""

from __future__ import annotations

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from forgis.tasks.balance.config.sun_gear.env_cfg import ActionsCfg, BalanceEnvCfg, ObservationsCfg, RewardsCfg

from .. import mdp as residual_mdp


@configclass
class ResidualActionsCfg(ActionsCfg):
    cartesian_servo = residual_mdp.ResidualServoActionCfg(
        asset_name="robot",
        xy_scale_m=0.0015,
        z_down_scale_m=0.0020,
        z_up_scale_m=0.0015,
        yaw_scale_rad=0.078539816,  # 4.5 deg: base.py's YAW_SCALE
        fz_max_n=18.0,
        fxy_max_n=8.0,
        min_delay_steps=1,
        max_delay_steps=3,
        max_joint_vel_rad_s=0.25,
        residual_scale=0.5,
    )


@configclass
class ResidualObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        base_action = ObsTerm(func=residual_mdp.base_action_now)
        progress = ObsTerm(func=residual_mdp.episode_progress)

    policy: PolicyCfg = PolicyCfg()


@configclass
class ResidualSunEnvCfg(BalanceEnvCfg):
    actions: ResidualActionsCfg = ResidualActionsCfg()
    observations: ResidualObservationsCfg = ResidualObservationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        p = self.events.setup_d6_mount_and_friction.params
        p["compliance_scale_range"] = (1.0, 2.5)
        p["tooth_mu_range"] = (0.12, 0.45)
        p["ecc_xy_m"] = 0.0012
        p["ecc_tilt_rad"] = 0.026
        self.events.setup_sun_gear_scene.params["table_z_noise_m"] = 0.0025
        self.rewards.action_rate.weight = -0.04
        self.rewards.carrier_drift_penalty.weight = -5.0


FAILURES = ("force_abort", "carrier_pushed_away", "planet_dislodged")


@configclass
class TimedRewardsCfg(RewardsCfg):
    time_cost = RewTerm(func=residual_mdp.time_cost, weight=-2.0)
    failed = RewTerm(func=residual_mdp.failed, weight=-400.0, params={"terms": FAILURES})


@configclass
class ResidualSunFastEnvCfg(ResidualSunEnvCfg):
    """20 Hz, the whole action left to the policy, the reward weights of the run that reached 53 % (a large
    bonus for seating), and time that costs: 2 a second, 16 for running out of it, 20 for breaking something."""

    rewards: TimedRewardsCfg = TimedRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.cartesian_servo.residual_scale = 1.0
        self.rewards.seated_hold_bonus.weight = 70.0
        self.rewards.xy_pocket_align.weight = 0.8
        self.rewards.pre_mesh_hover.weight = 0.2


@configclass
class ResidualSun10HzEnvCfg(ResidualSunFastEnvCfg):
    """The same at 10 Hz, for a real loop that cannot keep 20 Hz: a step is 100 ms (so is the least delay), an
    episode 120 steps. The terms paid once are halved, since a reward is its weight times the step."""

    def __post_init__(self) -> None:
        self.decimation = 12
        self.episode_length_s = 12.0
        super().__post_init__()
        self.actions.cartesian_servo.max_delay_steps = 2
        self.rewards.seated_hold_bonus.weight = 35.0
        self.rewards.failed.weight = -200.0
