"""Task specifications, goal tolerances, and pre-sampled local point clouds for NIST ATB1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh

from kinova_sgs_mjlab.assets.compose_scene import ASSETS_DIR, NIST_DIR, TaskName

# Kinova Gen3 6-DOF joint velocity limits (rad/s) from ros_kortex URDF.
GEN3_6DOF_VEL_LIMITS: tuple[float, ...] = (1.3963, 1.3963, 1.3963, 1.2218, 1.2218, 1.2218)


@dataclass(frozen=True)
class AssemblyTaskSpec:
    task: TaskName
    obj_body_name: str
    receptacle_body_name: str
    board_pos: tuple[float, float, float]
    goal_pos_in_board: tuple[float, float, float]
    local_center: tuple[float, float, float]
    xy_tol: float
    z_tol: float
    tilt_tol_rad: float
    allow_z_flip: bool
    workspace_min: tuple[float, float, float]
    workspace_max: tuple[float, float, float]


TASK_SPECS: dict[TaskName, AssemblyTaskSpec] = {
    "rod_in_hole": AssemblyTaskSpec(
        task="rod_in_hole",
        obj_body_name="rod_16mm",
        receptacle_body_name="hole_16mm",
        board_pos=(0.45, 0.0, 0.0),
        goal_pos_in_board=(0.0, 0.0, 0.0),
        local_center=(0.0, 0.0, 0.025),
        xy_tol=0.004,
        z_tol=0.004,
        tilt_tol_rad=0.15,
        allow_z_flip=True,
        workspace_min=(0.20, -0.30, -0.05),
        workspace_max=(0.70, 0.30, 0.45),
    ),
    "nut_and_bolt": AssemblyTaskSpec(
        task="nut_and_bolt",
        obj_body_name="nut_m16",
        receptacle_body_name="bolt_m16",
        board_pos=(0.45, 0.0, 0.0),
        goal_pos_in_board=(0.0, 0.0, -0.006),
        local_center=(0.0, 0.0, 0.0225),
        xy_tol=0.004,
        z_tol=0.005,
        tilt_tol_rad=0.15,
        allow_z_flip=True,
        workspace_min=(0.20, -0.30, -0.05),
        workspace_max=(0.70, 0.30, 0.45),
    ),
    "gear_mesh": AssemblyTaskSpec(
        task="gear_mesh",
        obj_body_name="gear_medium",
        receptacle_body_name="gear_base",
        board_pos=(0.45, 0.0, 0.0),
        goal_pos_in_board=(0.020, 0.0, 0.0),
        local_center=(0.020, 0.0, 0.015),
        xy_tol=0.005,
        z_tol=0.004,
        tilt_tol_rad=0.15,
        allow_z_flip=False,
        workspace_min=(0.20, -0.30, -0.05),
        workspace_max=(0.70, 0.30, 0.45),
    ),
}


def sample_surface_points(mesh_path: Path, num_points: int, seed: int = 0) -> torch.Tensor:
    """Uniformly sample ``num_points`` (N, 3) on a mesh surface once at startup."""
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    pts, _ = trimesh.sample.sample_surface(mesh, num_points, seed=seed)
    return torch.from_numpy(np.asarray(pts, dtype=np.float32))


def _sample_pad_points(num_points: int, seed: int) -> torch.Tensor:
    """Sample points on the two 2F-85 pad_box geoms in local left_pad/right_pad frame."""
    box1 = trimesh.creation.box(extents=[0.004, 0.022, 0.01875])
    box1.apply_translation([0.043258, 0.0, 0.12])
    box2 = trimesh.creation.box(extents=[0.004, 0.022, 0.01875])
    box2.apply_translation([0.043258, 0.0, 0.13875])
    combined = trimesh.util.concatenate([box1, box2])
    pts, _ = trimesh.sample.sample_surface(combined, num_points, seed=seed)
    return torch.from_numpy(np.asarray(pts, dtype=np.float32))


def build_task_point_clouds(
    task: TaskName,
    num_pts_per_part: int = 128,
    device: str | torch.device = "cuda",
) -> dict[str, torch.Tensor]:
    """Pre-sample local point clouds for gripper (base + moving pads), object, and receptacle."""
    spec = TASK_SPECS[task]
    task_dir = NIST_DIR / task / "visual"
    gripper_mesh = ASSETS_DIR / "robotiq_2f85" / "assets" / "base.stl"

    n_base = num_pts_per_part // 2
    n_pad = (num_pts_per_part - n_base) // 2
    # Gripper base.stl is in mm in 2f85.xml (scale 0.001)
    g_base_pts = sample_surface_points(gripper_mesh, n_base, seed=10) * 0.001
    l_pad_pts = _sample_pad_points(n_pad, seed=11)
    r_pad_pts = _sample_pad_points(num_pts_per_part - n_base - n_pad, seed=12)
    o_pts = sample_surface_points(task_dir / f"{spec.obj_body_name}.stl", num_pts_per_part, seed=20)
    if task == "gear_mesh":
        # Include adjacent fixed/hinged gears alongside gear_base so teacher sees teeth clearance.
        n_b = num_pts_per_part // 2
        n_adj = (num_pts_per_part - n_b) // 2
        r_pts = torch.cat([
            sample_surface_points(task_dir / "gear_base.stl", n_b, seed=30),
            sample_surface_points(task_dir / "gear_small.stl", n_adj, seed=31),
            sample_surface_points(task_dir / "gear_large.stl", num_pts_per_part - n_b - n_adj, seed=32),
        ], dim=0)
    else:
        r_pts = sample_surface_points(task_dir / f"{spec.receptacle_body_name}.stl", num_pts_per_part, seed=30)

    dev = torch.device(device)
    return {
        "gripper_base": g_base_pts.to(dev),
        "left_pad": l_pad_pts.to(dev),
        "right_pad": r_pad_pts.to(dev),
        "object": o_pts.to(dev),
        "receptacle": r_pts.to(dev),
    }
