"""Prepare NIST ATB1 visual and CoACD convex-decomposed collision meshes."""

from __future__ import annotations

import shutil
from pathlib import Path

import coacd
import numpy as np
import trimesh

FACTORY_MESH_DIR = (
    Path(__file__).resolve().parents[3]
    / "third_party"
    / "IsaacGymEnvs"
    / "assets"
    / "factory"
    / "mesh"
)
OUT_DIR = Path(__file__).resolve().parent

TASKS = {
    "rod_in_hole": [
        ("rod_16mm", FACTORY_MESH_DIR / "factory_insertion" / "factory_round_peg_16mm_loose.obj", 0.05, 8),
        ("hole_16mm", FACTORY_MESH_DIR / "factory_insertion" / "factory_round_hole_16mm_subdiv_3x.obj", 0.03, 32),
    ],
    "nut_and_bolt": [
        ("nut_m16", FACTORY_MESH_DIR / "factory_nut_bolt" / "factory_nut_m16_loose_subdiv_3x.obj", 0.008, 128),
        ("bolt_m16", FACTORY_MESH_DIR / "factory_nut_bolt" / "factory_bolt_m16_loose.obj", 0.008, 128),
    ],
    "gear_mesh": [
        ("gear_small", FACTORY_MESH_DIR / "factory_gears" / "factory_gear_small_space_5e-4.obj", 0.03, 32),
        ("gear_medium", FACTORY_MESH_DIR / "factory_gears" / "factory_gear_medium_space_5e-4.obj", 0.015, 64),
        ("gear_large", FACTORY_MESH_DIR / "factory_gears" / "factory_gear_large_space_5e-4.obj", 0.03, 40),
        ("gear_base", FACTORY_MESH_DIR / "factory_gears" / "factory_gear_base_loose_space_5e-4_subdiv_4x.obj", 0.015, 48),
    ],
}


def decompose_and_save(
    src_obj: Path,
    task_dir: Path,
    name: str,
    threshold: float,
    max_convex_hull: int,
) -> int:
    vis_dir = task_dir / "visual"
    col_dir = task_dir / "collision"
    vis_dir.mkdir(parents=True, exist_ok=True)
    col_dir.mkdir(parents=True, exist_ok=True)

    # Export visual mesh as binary STL with repaired outward normals for clean MuJoCo rendering
    mesh = trimesh.load(str(src_obj), force="mesh", process=True)
    trimesh.repair.fix_normals(mesh)
    vis_dst = vis_dir / f"{name}.stl"
    mesh.export(str(vis_dst))

    # Load raw mesh for CoACD convex decomposition
    mesh_raw = trimesh.load(str(src_obj), force="mesh", process=False)
    if name == "gear_medium":
        # Compensate CoACD chord sagitta on the 5.0mm inner bore so it doesn't pinch the 4.99mm shaft.
        verts = mesh_raw.vertices.copy()
        dx = verts[:, 0] - 0.020
        dy = verts[:, 1]
        r = np.sqrt(dx * dx + dy * dy)
        bore_mask = (r > 1e-6) & (r < 0.006)
        scale = (r[bore_mask] + 0.0018) / r[bore_mask]
        verts[bore_mask, 0] = 0.020 + dx[bore_mask] * scale
        verts[bore_mask, 1] = dy[bore_mask] * scale
        mesh_raw.vertices = verts
    coacd_mesh = coacd.Mesh(mesh_raw.vertices, mesh_raw.faces)
    parts = coacd.run_coacd(
        coacd_mesh,
        threshold=threshold,
        max_convex_hull=max_convex_hull,
        preprocess_mode="auto",
    )

    for idx, (verts, faces) in enumerate(parts):
        part_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        part_mesh.export(str(col_dir / f"{name}_col_{idx:02d}.obj"))

    bounds = mesh.bounds
    size = bounds[1] - bounds[0]
    print(
        f"[{task_dir.name}/{name}] hulls={len(parts)}, "
        f"bounds_min={np.round(bounds[0], 4)}, bounds_max={np.round(bounds[1], 4)}, "
        f"size={np.round(size, 4)}"
    )
    return len(parts)


def main() -> None:
    coacd.set_log_level("error")
    for task_name, items in TASKS.items():
        task_dir = OUT_DIR / task_name
        for name, src_obj, thresh, max_hulls in items:
            assert src_obj.exists(), f"Missing source mesh: {src_obj}"
            decompose_and_save(src_obj, task_dir, name, thresh, max_hulls)


if __name__ == "__main__":
    main()
