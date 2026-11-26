"""Compose the 6-DOF Kinova Gen3 + Robotiq 2F-85 + NIST ATB1 scene via mujoco.MjSpec."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import mujoco

ASSETS_DIR = Path(__file__).resolve().parent
GEN3_6DOF_XML = ASSETS_DIR / "kinova_gen3_6dof" / "gen3_6dof.xml"
ROBOTIQ_2F85_XML = ASSETS_DIR / "robotiq_2f85" / "2f85.xml"
NIST_DIR = ASSETS_DIR / "nist_atb1"

TaskName = Literal["rod_in_hole", "nut_and_bolt", "gear_mesh"]

# Receptacle (static) and insertive (dynamic freejoint) parts per NIST ATB1 task.
_TASK_PARTS: dict[TaskName, dict[str, list[str]]] = {
    "rod_in_hole": {
        "static": ["hole_16mm"],
        "dynamic": ["rod_16mm"],
    },
    "nut_and_bolt": {
        "static": ["bolt_m16"],
        "dynamic": ["nut_m16"],
    },
    "gear_mesh": {
        "static": ["gear_base"],
        "dynamic": ["gear_small", "gear_medium", "gear_large"],
    },
}


def compose_robot_spec() -> mujoco.MjSpec:
    """Load 6-DOF Kinova Gen3 and attach Robotiq 2F-85 (mu=2.0 pads) at bracelet_link."""
    spec = mujoco.MjSpec.from_file(str(GEN3_6DOF_XML))
    gripper_spec = mujoco.MjSpec.from_file(str(ROBOTIQ_2F85_XML))

    # Attach 2F-85 at the bracelet_link end-effector flange (0, 0, -0.061525) rotated 180 deg about X.
    bracelet = spec.body("bracelet_link")
    attach_frame = bracelet.add_frame(
        name="tool_attach",
        pos=[0.0, 0.0, -0.061525],
        quat=[0.0, 1.0, 0.0, 0.0],
    )
    spec.attach(gripper_spec, prefix="gripper/", frame=attach_frame)

    # Physics settings: 200 Hz (dt=0.005), elliptic cone, impratio=10 for 2F-85 noslip.
    spec.option.timestep = 0.005
    spec.option.impratio = 10.0
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 50
    spec.option.ls_iterations = 50

    return spec


def _add_mesh_part(
    spec: mujoco.MjSpec,
    task_dir: Path,
    part_name: str,
    body: mujoco.MjsBody,
    rgba: list[float],
    is_static: bool,
) -> None:
    """Register visual + CoACD collision meshes for a NIST part and attach geoms to body."""
    vis_file = task_dir / "visual" / f"{part_name}.obj"
    col_files = sorted((task_dir / "collision").glob(f"{part_name}_col_*.obj"))
    assert vis_file.exists(), f"Missing visual mesh: {vis_file}"
    assert col_files, f"Missing CoACD collision meshes for {part_name} in {task_dir / 'collision'}"

    vis_mesh_name = f"{part_name}_vis"
    spec.add_mesh(
        name=vis_mesh_name,
        file=str(vis_file),
        inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
    )
    body.add_geom(
        name=f"{part_name}_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=vis_mesh_name,
        contype=0,
        conaffinity=0,
        group=2,
        density=0.0,
        rgba=rgba,
    )

    for idx, col_file in enumerate(col_files):
        col_mesh_name = f"{part_name}_col_{idx:02d}"
        spec.add_mesh(name=col_mesh_name, file=str(col_file))
        body.add_geom(
            name=col_mesh_name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=col_mesh_name,
            contype=1,
            conaffinity=1,
            group=3,
            condim=4,
            friction=[0.6, 0.005, 0.0001],
            density=7800.0 if not is_static else 1000.0,
        )


def compose_scene_spec(
    task: TaskName | None = "rod_in_hole",
    board_pos: tuple[float, float, float] = (0.45, 0.0, 0.0),
) -> mujoco.MjSpec:
    """Compose full workspace scene: Gen3 6-DOF + 2F-85 + table + cameras + optional NIST task."""
    spec = compose_robot_spec()
    wb = spec.worldbody

    # Lighting and third-person side camera
    wb.add_light(
        name="overhead_light",
        pos=[0.4, 0.0, 1.5],
        dir=[0.0, 0.0, -1.0],
        diffuse=[0.8, 0.8, 0.8],
        specular=[0.2, 0.2, 0.2],
    )
    wb.add_camera(
        name="side_camera",
        pos=[0.85, -0.55, 0.50],
        xyaxes=[0.78, 0.62, 0.0, -0.35, 0.44, 0.82],
        fovy=45.0,
        resolution=[640, 480],
    )

    # Static tabletop plane at z=0
    wb.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, 0.0],
        size=[2.0, 2.0, 0.01],
        rgba=[0.18, 0.30, 0.48, 1.0],  # Matte blue painter's tape look
        friction=[0.8, 0.005, 0.0001],
        condim=4,
    )

    if task is not None:
        task_dir = NIST_DIR / task
        parts = _TASK_PARTS[task]

        # Static receptacle(s) on the worldbody
        for static_name in parts["static"]:
            static_body = wb.add_body(
                name=static_name,
                pos=list(board_pos),
            )
            _add_mesh_part(
                spec, task_dir, static_name, static_body,
                rgba=[0.35, 0.35, 0.38, 1.0], is_static=True,
            )

        # Dynamic insertive object(s) with freejoint
        for idx, dyn_name in enumerate(parts["dynamic"]):
            offset_y = (idx - (len(parts["dynamic"]) - 1) / 2.0) * 0.08
            dyn_body = wb.add_body(
                name=dyn_name,
                pos=[board_pos[0], board_pos[1] + offset_y, board_pos[2] + 0.08],
            )
            dyn_body.add_freejoint(name=f"{dyn_name}_joint")
            _add_mesh_part(
                spec, task_dir, dyn_name, dyn_body,
                rgba=[0.75, 0.55, 0.25, 1.0], is_static=False,
            )

    return spec


if __name__ == "__main__":
    for t in ("rod_in_hole", "nut_and_bolt", "gear_mesh"):
        s = compose_scene_spec(t)
        m = s.compile()
        d = mujoco.MjData(m)
        mujoco.mj_step(m, d, 10)
        print(f"[{t}] compiled OK: nq={m.nq}, nv={m.nv}, nu={m.nu}, ngeom={m.ngeom}, ncam={m.ncam}")
