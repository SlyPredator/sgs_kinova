"""SGS sampler and per-strategy metrics for TensorBoard and terminal logging."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def sgs_strategy_frac(env: ManagerBasedRlEnv, strategy_id: int) -> torch.Tensor:
    """Indicator (1.0/0.0) of whether each env was sampled from ``strategy_id``."""
    sampler = getattr(env, "_sgs_sampler", None)
    cfg_ids = getattr(env, "_sgs_config_ids", None)
    if sampler is None or cfg_ids is None:
        return torch.zeros(env.num_envs, device=env.device)
    return (sampler.strategy_id[cfg_ids] == strategy_id).float()


def sgs_explored_frac(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Fraction of the 32,768-state reset buffer visited at least once."""
    sampler = getattr(env, "_sgs_sampler", None)
    if sampler is None:
        return torch.zeros(env.num_envs, device=env.device)
    frac = (sampler.counts > 0).float().mean()
    return frac.expand(env.num_envs)


def sgs_strategy_success_rate(env: ManagerBasedRlEnv, strategy_id: int) -> torch.Tensor:
    """Mean empirical SGS success rate p_i across visited states of ``strategy_id``."""
    sampler = getattr(env, "_sgs_sampler", None)
    if sampler is None:
        return torch.zeros(env.num_envs, device=env.device)
    mask = (sampler.strategy_id == strategy_id) & (sampler.counts > 0)
    val = sampler.success_rates[mask].mean() if mask.any() else torch.tensor(0.0, device=env.device)
    return val.expand(env.num_envs)
