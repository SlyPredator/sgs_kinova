"""Asymmetric Actor (gripper-frame point cloud) & Critic (privileged) observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_from_matrix, quat_inv, quat_mul

from kinova_sgs_mjlab.assets.compose_scene import TaskName
from kinova_sgs_mjlab.tasks.sgs_assembly.mdp.terminations import (
    _get_arm_joint_ids,
    _get_body_ids,
)
from kinova_sgs_mjlab.tasks.sgs_assembly.task_specs import TASK_SPECS, build_task_point_clouds

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _get_ee_site_id(env: ManagerBasedRlEnv) -> int:
    cached = getattr(env, "_sgs_ee_site_id", None)
    if cached is not None:
        return cached
    robot = env.scene["robot"]
    sids, _ = robot.find_sites(".*grasp_site")
    sid = int(robot.indexing.site_ids[sids[0]].item())
    env._sgs_ee_site_id = sid  # type: ignore[attr-defined]
    return sid


def _get_gripper_body_ids(env: ManagerBasedRlEnv) -> tuple[int, int, int]:
    cached = getattr(env, "_sgs_grip_body_ids", None)
    if cached is not None:
        return cached
    robot = env.scene["robot"]
    base_ids, _ = robot.find_bodies("^(gripper/)?base$")
    lpad_ids, _ = robot.find_bodies("^(gripper/)?left_pad$")
    rpad_ids, _ = robot.find_bodies("^(gripper/)?right_pad$")
    ids = (
        int(robot.indexing.body_ids[base_ids[0]].item()),
        int(robot.indexing.body_ids[lpad_ids[0]].item()),
        int(robot.indexing.body_ids[rpad_ids[0]].item()),
    )
    env._sgs_grip_body_ids = ids  # type: ignore[attr-defined]
    return ids


def _get_gripper_joint_id(env: ManagerBasedRlEnv) -> int:
    cached = getattr(env, "_sgs_grip_joint_id", None)
    if cached is not None:
        return cached
    robot = env.scene["robot"]
    jids, _ = robot.find_joints("^(gripper/)?left_driver_joint$")
    jid = int(jids[0])
    env._sgs_grip_joint_id = jid  # type: ignore[attr-defined]
    return jid


def arm_joint_sin_cos(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Encode continuous 6-DOF Gen3 joint angles as (sin q, cos q) -> (N, 12)."""
    robot = env.scene["robot"]
    arm_jids = _get_arm_joint_ids(env)
    q = robot.data.joint_pos[:, arm_jids]
    return torch.cat([torch.sin(q), torch.cos(q)], dim=-1)


def gripper_aperture(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Normalized 2F-85 driver joint angle in [0=open, 1=closed] -> (N, 1)."""
    robot = env.scene["robot"]
    jid = _get_gripper_joint_id(env)
    return (robot.data.joint_pos[:, jid : jid + 1] / 0.85).clamp(0.0, 1.0)


def ee_pose_in_env(env: ManagerBasedRlEnv) -> torch.Tensor:
    """End-effector grasp_site pose in env frame -> (N, 7) [pos, quat_wxyz]."""
    sid = _get_ee_site_id(env)
    data = env.sim.data
    pos = data.site_xpos[:, sid] - env.scene.env_origins
    quat = quat_from_matrix(data.site_xmat[:, sid])
    return torch.cat([pos, quat], dim=-1)


def previous_action(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Previous 7D policy action -> (N, 7)."""
    return env.action_manager.action


def gripper_frame_point_cloud(
    env: ManagerBasedRlEnv,
    task: TaskName,
    num_pts_per_part: int = 128,
    noise_std: float = 0.001,
) -> torch.Tensor:
    """Pre-sampled gripper, object, and receptacle point clouds rigidly transformed
    into the gripper pinch_site frame on GPU with per-step Gaussian noise.
    """
    cache_attr = f"_sgs_pcd_{task}_{num_pts_per_part}"
    pcd = getattr(env, cache_attr, None)
    if pcd is None:
        pcd = build_task_point_clouds(task, num_pts_per_part=num_pts_per_part, device=env.device)
        setattr(env, cache_attr, pcd)

    sid = _get_ee_site_id(env)
    grip_bid, lpad_bid, rpad_bid = _get_gripper_body_ids(env)
    obj_bid, rec_bid = _get_body_ids(env, task)

    data = env.sim.data
    ee_pos = data.site_xpos[:, sid]
    ee_quat = quat_from_matrix(data.site_xmat[:, sid])
    ee_quat_inv = quat_inv(ee_quat)

    parts_world = []
    for key, bid in (
        ("gripper_base", grip_bid),
        ("left_pad", lpad_bid),
        ("right_pad", rpad_bid),
        ("object", obj_bid),
        ("receptacle", rec_bid),
    ):
        local_pts = pcd[key]  # (P, 3)
        b_pos = data.xpos[:, bid].unsqueeze(1)  # (N, 1, 3)
        b_quat = data.xquat[:, bid].unsqueeze(1).expand(-1, local_pts.shape[0], -1)
        w_pts = b_pos + quat_apply(b_quat, local_pts.unsqueeze(0).expand(env.num_envs, -1, -1))
        parts_world.append(w_pts)

    world_pts = torch.cat(parts_world, dim=1)  # (N, 3*P, 3)
    ee_q_exp = ee_quat_inv.unsqueeze(1).expand(-1, world_pts.shape[1], -1)
    gripper_pts = quat_apply(ee_q_exp, world_pts - ee_pos.unsqueeze(1))

    if noise_std > 0.0:
        gripper_pts = gripper_pts + torch.randn_like(gripper_pts) * noise_std

    return gripper_pts.reshape(env.num_envs, -1)


def arm_joint_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Privileged arm joint velocities -> (N, 6)."""
    robot = env.scene["robot"]
    arm_jids = _get_arm_joint_ids(env)
    return robot.data.joint_vel[:, arm_jids]


def object_pose_in_env(env: ManagerBasedRlEnv, task: TaskName) -> torch.Tensor:
    """Privileged exact object pose in env frame -> (N, 7)."""
    obj_bid, _ = _get_body_ids(env, task)
    data = env.sim.data
    pos = data.xpos[:, obj_bid] - env.scene.env_origins
    quat = data.xquat[:, obj_bid]
    return torch.cat([pos, quat], dim=-1)


def dr_params(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Privileged sampled DR parameters (kp_scale, kd_scale) -> (N, 2)."""
    params = getattr(env, "_sgs_dr_params", None)
    if params is None:
        return torch.ones((env.num_envs, 2), device=env.device, dtype=torch.float32)
    return params
