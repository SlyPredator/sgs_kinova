"""Gym/mjlab task registration for Kinova 6-DOF SGS assembly tasks."""

from __future__ import annotations

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from kinova_sgs_mjlab.assets.compose_scene import TaskName
from kinova_sgs_mjlab.tasks.sgs_assembly.env_cfg import (
    sgs_assembly_env_cfg,
    sgs_ppo_runner_cfg,
)

_TASK_IDS: dict[TaskName, str] = {
    "rod_in_hole": "SGS-Kinova-RodInHole",
    "nut_and_bolt": "SGS-Kinova-NutAndBolt",
    "gear_mesh": "SGS-Kinova-GearMesh",
}

for task_name, task_id in _TASK_IDS.items():
    register_mjlab_task(
        task_id=task_id,
        env_cfg=sgs_assembly_env_cfg(task=task_name, num_envs=2048),
        play_env_cfg=sgs_assembly_env_cfg(task=task_name, num_envs=16),
        rl_cfg=sgs_ppo_runner_cfg(experiment_name=f"sgs_{task_name}"),
        runner_cls=MjlabOnPolicyRunner,
    )
