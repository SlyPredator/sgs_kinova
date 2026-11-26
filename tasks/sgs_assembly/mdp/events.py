"""SGS reset hook and domain randomization events."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from kinova_sgs_mjlab.assets.compose_scene import TaskName
from kinova_sgs_mjlab.sgs.sampler import SGSSampler
from kinova_sgs_mjlab.tasks.sgs_assembly.mdp.terminations import is_assembly_success

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def sgs_reset_event(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    task: TaskName,
    buffer_path: str | Path,
) -> None:
    """Update SGS sampler with terminal outcomes and sample new initial states."""
    sampler: SGSSampler | None = getattr(env, "_sgs_sampler", None)
    if sampler is None:
        sampler = SGSSampler(buffer_path=buffer_path, device=env.device)
        env._sgs_sampler = sampler  # type: ignore[attr-defined]
        env._sgs_config_ids = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)  # type: ignore[attr-defined]
        env._sgs_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)  # type: ignore[attr-defined]

    if len(env_ids) == 0:
        return

    # Update SGS history for envs that actually ran an episode
    initialized = env._sgs_initialized[env_ids]  # type: ignore[attr-defined]
    if initialized.any():
        done_ids = env_ids[initialized]
        success = is_assembly_success(env, task)[done_ids]
        sampler.update(env._sgs_config_ids[done_ids], success)  # type: ignore[attr-defined]

    # Sample next initial states from SGS
    cfg_ids, qpos, qvel = sampler.sample(len(env_ids))
    env._sgs_config_ids[env_ids] = cfg_ids  # type: ignore[attr-defined]
    env._sgs_initialized[env_ids] = True  # type: ignore[attr-defined]

    env.sim.data.qpos[env_ids] = qpos
    env.sim.data.qvel[env_ids] = qvel


def randomize_osc_gains(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    kp_range: tuple[float, float] = (0.85, 1.15),
    kd_range: tuple[float, float] = (0.85, 1.15),
) -> None:
    """Randomize per-env OSC stiffness/damping multipliers (exposed to critic)."""
    if not hasattr(env, "_sgs_dr_params"):
        env._sgs_dr_params = torch.ones((env.num_envs, 2), device=env.device, dtype=torch.float32)  # type: ignore[attr-defined]
    if len(env_ids) == 0:
        return
    n = len(env_ids)
    kp_s = torch.empty((n, 1), device=env.device).uniform_(*kp_range)
    kd_s = torch.empty((n, 1), device=env.device).uniform_(*kd_range)
    env._sgs_dr_params[env_ids] = torch.cat([kp_s, kd_s], dim=-1)  # type: ignore[attr-defined]
