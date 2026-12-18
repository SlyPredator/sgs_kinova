"""Shared 5-term SGS reward function (trained directly at 1g)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from kinova_sgs_mjlab.assets.compose_scene import TaskName
from kinova_sgs_mjlab.tasks.sgs_assembly.mdp.terminations import (
    _get_arm_joint_ids,
    is_assembly_success,
    is_safety_failure,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def reward_success(env: ManagerBasedRlEnv, task: TaskName) -> torch.Tensor:
    """+100 * 1[S(s_t)]."""
    return is_assembly_success(env, task).float()


def reward_failure(env: ManagerBasedRlEnv, task: TaskName) -> torch.Tensor:
    """-1 * 1[F(s_t)] (called with weight=-1.0)."""
    return is_safety_failure(env, task).float()


def reward_action_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """C(||a_t||_2^2) where C(x) = min(x, 1e4)."""
    a = env.action_manager.action
    return torch.clamp((a * a).sum(dim=-1), max=1e4)


def reward_action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """C(||a_t - a_{t-1}||_2^2) where C(x) = min(x, 1e4)."""
    a = env.action_manager.action
    prev_a = env.action_manager.prev_action
    diff = a - prev_a
    return torch.clamp((diff * diff).sum(dim=-1), max=1e4)


def reward_arm_vel_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """C(||q_dot_arm||_2^2) where C(x) = min(x, 1e4)."""
    robot = env.scene["robot"]
    arm_jids = _get_arm_joint_ids(env)
    qd = robot.data.joint_vel[:, arm_jids]
    sq_norm = torch.nan_to_num((qd * qd).sum(dim=-1), nan=1e4, posinf=1e4)
    return torch.clamp(sq_norm, max=1e4)
