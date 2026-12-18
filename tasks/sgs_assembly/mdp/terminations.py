"""Symmetry-aware success predicate S(s_t) and safety failure predicate F(s_t)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply

from kinova_sgs_mjlab.assets.compose_scene import TaskName
from kinova_sgs_mjlab.sgs.symmetries import TASK_SYMMETRIES, symmetry_axis_alignment_error
from kinova_sgs_mjlab.tasks.sgs_assembly.task_specs import GEN3_6DOF_VEL_LIMITS, TASK_SPECS

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _get_body_ids(env: ManagerBasedRlEnv, task: TaskName) -> tuple[int, int]:
    cache_attr = f"_sgs_body_ids_{task}"
    cached = getattr(env, cache_attr, None)
    if cached is not None:
        return cached
    spec = TASK_SPECS[task]
    robot = env.scene["robot"]
    obj_local, _ = robot.find_bodies(spec.obj_body_name)
    rec_local, _ = robot.find_bodies(spec.receptacle_body_name)
    obj_id = int(robot.indexing.body_ids[obj_local[0]].item())
    rec_id = int(robot.indexing.body_ids[rec_local[0]].item())
    setattr(env, cache_attr, (obj_id, rec_id))
    return obj_id, rec_id


def _get_arm_joint_ids(env: ManagerBasedRlEnv) -> torch.Tensor:
    cached = getattr(env, "_sgs_arm_joint_ids", None)
    if cached is not None:
        return cached
    robot = env.scene["robot"]
    jids, _ = robot.find_joints(r"joint_[1-6]")
    t = torch.tensor(jids, device=env.device, dtype=torch.long)
    env._sgs_arm_joint_ids = t  # type: ignore[attr-defined]
    return t


def is_assembly_success(env: ManagerBasedRlEnv, task: TaskName) -> torch.Tensor:
    """Symmetry-aware assembly success predicate S(s_t) -> bool tensor (N,)."""
    spec = TASK_SPECS[task]
    obj_id, rec_id = _get_body_ids(env, task)

    data = env.sim.data
    obj_pos = data.xpos[:, obj_id]
    obj_quat = data.xquat[:, obj_id]
    rec_pos = data.xpos[:, rec_id]

    # Compare physical object center against goal center so 180-deg flips and mesh offsets match cleanly.
    local_center = torch.tensor(spec.local_center, device=env.device).expand_as(obj_pos)
    obj_center = obj_pos + quat_apply(obj_quat, local_center)

    goal_offset = torch.tensor(
        [
            spec.goal_pos_in_board[0],
            spec.goal_pos_in_board[1],
            spec.goal_pos_in_board[2] + spec.local_center[2],
        ],
        device=env.device,
    )
    goal_center = rec_pos + goal_offset

    diff = obj_center - goal_center
    xy_err = torch.linalg.norm(diff[:, :2], dim=-1)
    z_err = diff[:, 2].abs()
    tilt_err = symmetry_axis_alignment_error(obj_quat, allow_z_flip=spec.allow_z_flip)

    return (xy_err < spec.xy_tol) & (z_err < spec.z_tol) & (tilt_err < spec.tilt_tol_rad)


def is_safety_failure(env: ManagerBasedRlEnv, task: TaskName) -> torch.Tensor:
    """Safety failure predicate F(s_t): >2x joint vel limit or object out-of-bounds."""
    spec = TASK_SPECS[task]
    obj_id, _ = _get_body_ids(env, task)
    robot = env.scene["robot"]
    arm_jids = _get_arm_joint_ids(env)

    qd_arm = robot.data.joint_vel[:, arm_jids].abs()
    vel_limits = 2.0 * torch.tensor(GEN3_6DOF_VEL_LIMITS, device=env.device)
    vel_violation = (qd_arm > vel_limits).any(dim=-1)

    obj_pos_local = env.sim.data.xpos[:, obj_id] - env.scene.env_origins
    w_min = torch.tensor(spec.workspace_min, device=env.device)
    w_max = torch.tensor(spec.workspace_max, device=env.device)
    oob = ((obj_pos_local < w_min) | (obj_pos_local > w_max)).any(dim=-1)

    non_finite = (
        ~torch.isfinite(env.sim.data.qpos).all(dim=-1)
        | ~torch.isfinite(env.sim.data.qvel).all(dim=-1)
        | ~torch.isfinite(obj_pos_local).all(dim=-1)
    )

    return vel_violation | oob | non_finite
