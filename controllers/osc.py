"""6-DOF Relative Cartesian Operational Space Controller (OSC) for Kinova Gen3.

Implements both:
1. ``RelativeCartesianOSCActionCfg`` / ``RelativeCartesianOSCAction``: GPU-tensorized
   ``mjlab`` ``ActionTerm`` running at 200 Hz physics (20 substeps per 10 Hz policy step).
2. ``CartesianOSCController``: Standalone CPU MuJoCo controller for verification
   and sim-to-real reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import (
    apply_delta_pose,
    compute_pose_error,
    quat_from_matrix,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

# Kinova Gen3 6-DOF actuator torque limits (Nm): large (1-3) = 39 Nm, small (4-6) = 9 Nm.
KINOVA_6DOF_TORQUE_LIMITS: tuple[float, ...] = (39.0, 39.0, 39.0, 9.0, 9.0, 9.0)


def _quat_conjugate_np(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _axis_angle_to_quat_np(rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = rotvec / angle
    half = 0.5 * angle
    return np.array([np.cos(half), *(np.sin(half) * axis)], dtype=np.float64)


def _quat_to_axis_angle_np(q: np.ndarray) -> np.ndarray:
    if q[0] < 0.0:
        q = -q
    vec = q[1:]
    sin_half = float(np.linalg.norm(vec))
    if sin_half < 1e-8:
        return 2.0 * vec
    angle = 2.0 * np.arctan2(sin_half, float(q[0]))
    return (angle / sin_half) * vec


class CartesianOSCController:
    """Standalone 6-DOF relative Cartesian OSC for CPU MuJoCo verification.

    Computes ``tau = J^T (Kp * e_pose - Kd * (J @ qd)) + qfrc_bias`` at ``site_name``,
    clipped to Kinova Gen3 6-DOF actuator torque limits.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str = "gripper/grasp_site",
        joint_names: tuple[str, ...] = tuple(f"joint_{i}" for i in range(1, 7)),
        kp_pos: tuple[float, float, float] = (300.0, 300.0, 300.0),
        kp_ori: tuple[float, float, float] = (40.0, 40.0, 40.0),
        kd_pos: tuple[float, float, float] = (35.0, 35.0, 35.0),
        kd_ori: tuple[float, float, float] = (8.0, 8.0, 8.0),
        delta_pos_scale: float = 0.02,
        delta_ori_scale: float = 0.10,
        torque_limits: tuple[float, ...] = KINOVA_6DOF_TORQUE_LIMITS,
    ) -> None:
        self.model = model
        self.site_id = model.site(site_name).id
        self.joint_ids = np.array([model.joint(n).id for n in joint_names], dtype=np.int32)
        self.dof_ids = np.array([model.jnt_dofadr[jid] for jid in self.joint_ids], dtype=np.int32)

        self.kp = np.array([*kp_pos, *kp_ori], dtype=np.float64)
        self.kd = np.array([*kd_pos, *kd_ori], dtype=np.float64)
        self.delta_pos_scale = float(delta_pos_scale)
        self.delta_ori_scale = float(delta_ori_scale)
        self.torque_limits = np.asarray(torque_limits, dtype=np.float64)

        self.desired_pos = np.zeros(3, dtype=np.float64)
        self.desired_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)

    def get_site_pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        pos = data.site_xpos[self.site_id].copy()
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, data.site_xmat[self.site_id])
        return pos, quat

    def set_relative_target(self, data: mujoco.MjData, action_6d: np.ndarray) -> None:
        """Update desired pose from 6D normalized relative Cartesian increment [-1, 1]."""
        act = np.clip(np.asarray(action_6d, dtype=np.float64), -1.0, 1.0)
        pos, quat = self.get_site_pose(data)
        self.desired_pos = pos + act[:3] * self.delta_pos_scale
        dq_rot = _axis_angle_to_quat_np(act[3:6] * self.delta_ori_scale)
        self.desired_quat = _quat_mul_np(dq_rot, quat)

    def compute_torques(self, data: mujoco.MjData) -> np.ndarray:
        """Compute 6D joint torques for the current physics substep."""
        pos, quat = self.get_site_pose(data)
        pos_err = self.desired_pos - pos
        q_err = _quat_mul_np(self.desired_quat, _quat_conjugate_np(quat))
        ori_err = _quat_to_axis_angle_np(q_err)
        pose_err = np.concatenate([pos_err, ori_err])

        mujoco.mj_jacSite(self.model, data, self._jacp, self._jacr, self.site_id)
        J = np.vstack([self._jacp[:, self.dof_ids], self._jacr[:, self.dof_ids]])
        qd = data.qvel[self.dof_ids]
        twist = J @ qd

        wrench = self.kp * pose_err - self.kd * twist
        bias = data.qfrc_bias[self.dof_ids]
        tau = J.T @ wrench + bias
        return np.clip(tau, -self.torque_limits, self.torque_limits)


@dataclass(kw_only=True)
class RelativeCartesianOSCActionCfg(ActionTermCfg):
    """Configuration for 6-DOF relative Cartesian OSC ``ActionTerm`` in ``mjlab``."""

    entity_name: str = "robot"
    actuator_names: tuple[str, ...] = ("joint_[1-6]",)
    site_name: str = ".*grasp_site"

    # Calibrated 10 Hz action scales (kept small to avoid nut-flipping instability).
    delta_pos_scale: float = 0.02
    delta_ori_scale: float = 0.10

    # Operational-space impedance gains.
    kp_pos: tuple[float, float, float] = (300.0, 300.0, 300.0)
    kp_ori: tuple[float, float, float] = (40.0, 40.0, 40.0)
    kd_pos: tuple[float, float, float] = (35.0, 35.0, 35.0)
    kd_ori: tuple[float, float, float] = (8.0, 8.0, 8.0)

    # Kinova Gen3 6-DOF actuator torque limits (Nm).
    torque_limits: tuple[float, ...] = field(default_factory=lambda: KINOVA_6DOF_TORQUE_LIMITS)

    def build(self, env: ManagerBasedRlEnv) -> RelativeCartesianOSCAction:
        return RelativeCartesianOSCAction(self, env)


class RelativeCartesianOSCAction(ActionTerm):
    """GPU-tensorized 6-DOF relative Cartesian OSC ``ActionTerm`` for ``mjlab``."""

    cfg: RelativeCartesianOSCActionCfg
    _entity: Entity

    def __init__(self, cfg: RelativeCartesianOSCActionCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg=cfg, env=env)

        joint_ids, _ = self._entity.find_joints_by_actuator_names(cfg.actuator_names)
        self._joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
        self._joint_dof_ids = self._entity.indexing.joint_v_adr[self._joint_ids]

        site_ids, _ = self._entity.find_sites(cfg.site_name)
        local_site_id = site_ids[0]
        self._site_id = int(self._entity.indexing.site_ids[local_site_id].item())
        self._body_id = int(self._env.sim.mj_model.site_bodyid[self._site_id])

        self._raw_actions = torch.zeros(self.num_envs, 6, device=self.device)
        self._desired_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._desired_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self._desired_quat[:, 0] = 1.0

        self._kp = torch.tensor(
            [*cfg.kp_pos, *cfg.kp_ori], device=self.device, dtype=torch.float32
        )
        self._kd = torch.tensor(
            [*cfg.kd_pos, *cfg.kd_ori], device=self.device, dtype=torch.float32
        )
        self._torque_limits = torch.tensor(
            cfg.torque_limits, device=self.device, dtype=torch.float32
        )

        nworld = self.num_envs
        nv = self._env.sim.mj_model.nv
        with wp.ScopedDevice(self._env.sim.wp_device):
            self._jacp_wp = wp.zeros((nworld, 3, nv), dtype=float)
            self._jacr_wp = wp.zeros((nworld, 3, nv), dtype=float)
            self._point_wp = wp.zeros(nworld, dtype=wp.vec3)
            self._body_wp = wp.zeros(nworld, dtype=wp.int32)
            self._body_wp.fill_(self._body_id)

        self._jacp_torch = wp.to_torch(self._jacp_wp)
        self._jacr_torch = wp.to_torch(self._jacr_wp)
        self._point_torch = wp.to_torch(self._point_wp).view(nworld, 3)

    @property
    def action_dim(self) -> int:
        return 6

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    def _get_site_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        data = self._env.sim.data
        pos = data.site_xpos[:, self._site_id]
        quat = quat_from_matrix(data.site_xmat[:, self._site_id])
        return pos, quat

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions.clamp(-1.0, 1.0)
        pos, quat = self._get_site_pose()
        delta = self._raw_actions.clone()
        delta[:, :3] *= self.cfg.delta_pos_scale
        delta[:, 3:] *= self.cfg.delta_ori_scale
        target_pos, target_quat = apply_delta_pose(pos, quat, delta)
        self._desired_pos[:] = target_pos
        self._desired_quat[:] = target_quat

    def apply_actions(self) -> None:
        pos, quat = self._get_site_pose()
        pos_err, rot_err = compute_pose_error(
            pos, quat, self._desired_pos, self._desired_quat
        )
        pose_err = torch.cat([pos_err, rot_err], dim=-1)

        self._point_torch[:] = pos
        with wp.ScopedDevice(self._env.sim.wp_device):
            mjwarp.jac(
                self._env.sim.wp_model,
                self._env.sim.wp_data,
                self._jacp_wp,
                self._jacr_wp,
                self._point_wp,
                self._body_wp,
            )

        jacp = self._jacp_torch[:, :, self._joint_dof_ids]
        jacr = self._jacr_torch[:, :, self._joint_dof_ids]
        J = torch.cat([jacp, jacr], dim=1)  # (N, 6, 6)

        qd = self._entity.data.joint_vel[:, self._joint_ids]
        twist = torch.einsum("bti,bi->bt", J, qd)

        wrench = self._kp * pose_err - self._kd * twist
        bias = self._env.sim.data.qfrc_bias[:, self._joint_dof_ids]
        tau = torch.einsum("bti,bt->bi", J, wrench) + bias
        tau = torch.clamp(tau, -self._torque_limits, self._torque_limits)
        self._entity.set_joint_effort_target(tau, joint_ids=self._joint_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self._desired_pos[env_ids] = 0.0
        self._desired_quat[env_ids] = 0.0
        self._desired_quat[env_ids, 0] = 1.0
