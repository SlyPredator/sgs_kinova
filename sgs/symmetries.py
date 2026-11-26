"""Object-local discrete and continuous symmetry definitions for NIST ATB1 parts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

TaskName = Literal["rod_in_hole", "nut_and_bolt", "gear_mesh"]


@dataclass(frozen=True)
class SymmetrySpec:
    """Object-local symmetry specification around the part's Z-axis."""

    yaw_folds: int | None  # None = continuous SO(2) yaw symmetry
    allow_z_flip: bool     # True = 2-fold 180-deg flip around local X
    local_z_center: float  # Z-center in local mesh frame for clean 180-deg flip


TASK_SYMMETRIES: dict[TaskName, SymmetrySpec] = {
    # Cylindrical 16mm rod: continuous yaw + 2-fold top-to-bottom flip symmetry around z_mid=0.025.
    "rod_in_hole": SymmetrySpec(yaw_folds=None, allow_z_flip=True, local_z_center=0.025),
    # M16 hex nut: 6-fold discrete yaw (60 deg) + 2-fold flip around z_mid=0.0225.
    "nut_and_bolt": SymmetrySpec(yaw_folds=6, allow_z_flip=True, local_z_center=0.0225),
    # Medium gear: continuous yaw (teeth are symmetric around shaft axis).
    "gear_mesh": SymmetrySpec(yaw_folds=None, allow_z_flip=False, local_z_center=0.015),
}


def _quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def sample_symmetric_pose(
    task: TaskName,
    base_pos: np.ndarray,
    rng: np.random.Generator,
    extra_yaw: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a symmetry-equivalent (pos, quat_wxyz) for ``task`` at ``base_pos``."""
    spec = TASK_SYMMETRIES[task]
    if spec.yaw_folds is None:
        yaw = float(rng.uniform(0.0, 2.0 * np.pi))
    else:
        k = int(rng.integers(0, spec.yaw_folds))
        yaw = k * (2.0 * np.pi / spec.yaw_folds) + extra_yaw

    q_yaw = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)
    pos = np.array(base_pos, dtype=np.float64, copy=True)

    if spec.allow_z_flip and bool(rng.integers(0, 2)):
        # 180-deg flip around local X, compensated around local_z_center so Z height matches.
        q_flip = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        quat = _quat_mul_np(q_yaw, q_flip)
        pos[2] += 2.0 * spec.local_z_center
    else:
        quat = q_yaw

    return pos, quat


def symmetry_axis_alignment_error(
    quat_wxyz: torch.Tensor,
    allow_z_flip: bool = False,
) -> torch.Tensor:
    """Compute angular tilt (rad) of object local Z-axis from world +Z (or ±Z if flippable)."""
    w, x, y, z = quat_wxyz.unbind(-1)
    # Local +Z in world frame: [2(xz + wy), 2(yz - wx), 1 - 2(x^2 + y^2)]
    z_world_z = 1.0 - 2.0 * (x * x + y * y)
    if allow_z_flip:
        z_world_z = z_world_z.abs()
    return torch.acos(torch.clamp(z_world_z, -1.0, 1.0))
