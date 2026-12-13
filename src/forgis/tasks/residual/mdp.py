"""Residual action and observation terms over Loic's sun-gear task (forgis.tasks.balance)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils import configclass

from forgis.tasks.balance.mdp.actions import CartesianServoAction, CartesianServoActionCfg

from .base import base_action

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def scripted_action(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The scripted base action from what the real robot can observe (noisy tared wrench, goal estimate)."""
    s = env.sun_gear_state
    s.refresh(env)
    dyaw = s.wrist_yaw_now - s.wrist_yaw_init
    yaw = torch.atan2(torch.sin(dyaw), torch.cos(dyaw))
    return base_action(s.tcp_pos_w - s.p_goal_est_w, s.wrench_ema_w, yaw, env.episode_length_buf.float())


def base_action_now(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Observation: the base action about to be applied ``(N, 4)``."""
    return scripted_action(env)


def episode_progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Observation: control steps since the start over the episode's length ``(N, 1)``."""
    return (env.episode_length_buf.float() / float(env.max_episode_length)).unsqueeze(-1)


def time_cost(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward term: 1 for every step the episode is still running ``(N,)``; a negative weight makes time cost."""
    return torch.ones(env.num_envs, device=env.device)


def failed(env: ManagerBasedRLEnv, terms: tuple[str, ...]) -> torch.Tensor:
    """Reward term: 1 on the step one of these terminations ended the episode ``(N,)``. With time_cost it must
    cost more than running out of time, or ending the episode by pushing too hard would pay."""
    out = torch.zeros(env.num_envs, device=env.device)
    for name in terms:
        out += env.termination_manager.get_term(name).float()
    return out.clamp(max=1.0)


class ResidualServoAction(CartesianServoAction):
    """a = clip(base + residual_scale * clip(policy)): the policy only corrects the scripted strategy."""

    cfg: ResidualServoActionCfg

    def process_actions(self, actions: torch.Tensor) -> None:
        base = scripted_action(self._env)
        super().process_actions(base + self.cfg.residual_scale * actions.clamp(-1.0, 1.0))


@configclass
class ResidualServoActionCfg(CartesianServoActionCfg):
    class_type: type = ResidualServoAction
    residual_scale: float = 0.5
