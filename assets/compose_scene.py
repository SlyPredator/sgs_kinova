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

# Receptacle (static), hinged (1-DOF shaft), and insertive (6-DOF freejoint) parts per task.
_TASK_PARTS: dict[TaskName, dict[str, list[str]]] = {
    "rod_in_hole": {
        "static": ["hole_16mm"],
        "hinged": [],
        "dynamic": ["rod_16mm"],
    },
    "nut_and_bolt": {
        "static": ["bolt_m16"],
        "hinged": [],
        "dynamic": ["nut_m16"],
    },
    "gear_mesh": {
        "static": ["gear_base"],
        "hinged": ["gear_small", "gear_large"],
        "dynamic": ["gear_medium"],
    },
}

# Shaft axis X-offsets (in gear_base frame) for hinged gears.
_GEAR_SHAFT_X: dict[str, float] = {
    "gear_small": 0.0505,
    "gear_large": -0.0305,
}


def compose_robot_spec(torque_control: bool = True) -> mujoco.MjSpec:
    """Load 6-DOF Kinova Gen3 and attach Robotiq 2F-85 (mu=2.0 pads) at bracelet_link."""
    spec = mujoco.MjSpec.from_file(str(GEN3_6DOF_XML))
    if torque_control:
        # Convert arm position actuators to direct torque motors for 200 Hz OSC.
        for i in range(1, 7):
            act = spec.actuator(f"joint_{i}")
            limit = 39.0 if i <= 3 else 9.0
            act.gainprm[0] = 1.0
            act.biasprm[:3] = [0.0, 0.0, 0.0]
            act.biastype = mujoco.mjtBias.mjBIAS_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.ctrlrange = [-limit, limit]
            act.forcerange = [-limit, limit]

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
    spec.visual.map.znear = 0.002

    return spec


def _add_mesh_part(
    spec: mujoco.MjSpec,
    task_dir: Path,
    part_name: str,
    body: mujoco.MjsBody,
    rgba: list[float],
    is_static: bool,
    friction: tuple[float, float, float] = (0.6, 0.005, 0.0001),
) -> None:
    """Register visual + CoACD collision meshes for a NIST part and attach geoms to body."""
    vis_file = task_dir / "visual" / f"{part_name}.stl"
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
            friction=list(friction),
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
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    wb.add_light(
        name="overhead_light",
        pos=[0.4, 0.0, 2.5],
        dir=[0.0, 0.0, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.75, 0.75, 0.75],
        specular=[0.1, 0.1, 0.1],
    )
    wb.add_light(
        name="fill_light",
        pos=[-0.6, 0.8, 1.8],
        dir=[0.4, -0.4, -0.8],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=False,
        diffuse=[0.35, 0.35, 0.35],
        specular=[0.0, 0.0, 0.0],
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
        fric = (
            (0.15, 0.005, 0.0001)
            if task == "nut_and_bolt"
            else (0.25, 0.005, 0.0001)
            if task == "gear_mesh"
            else (0.6, 0.005, 0.0001)
        )
        # Static receptacle(s) on the worldbody
        for static_name in parts["static"]:
            static_body = wb.add_body(
                name=static_name,
                pos=list(board_pos),
            )
            _add_mesh_part(
                spec, task_dir, static_name, static_body,
                rgba=[0.35, 0.35, 0.38, 1.0], is_static=True, friction=fric,
            )

        # 1-DOF shaft-hinged parts (e.g., gear_small and gear_large)
        for hinged_name in parts["hinged"]:
            hinged_body = wb.add_body(
                name=hinged_name,
                pos=list(board_pos),
            )
            hinged_body.add_joint(
                name=f"{hinged_name}_joint",
                type=mujoco.mjtJoint.mjJNT_HINGE,
                pos=[_GEAR_SHAFT_X[hinged_name], 0.0, 0.0],
                axis=[0.0, 0.0, 1.0],
                damping=0.01,
            )
            _add_mesh_part(
                spec, task_dir, hinged_name, hinged_body,
                rgba=[0.55, 0.55, 0.60, 1.0], is_static=False, friction=fric,
            )
            # Shaft hinges already constrain small/large gears to gear_base; exclude
            # static shaft overlap contacts to save ~300 contacts/env in mujoco_warp.
            spec.add_exclude(bodyname1="gear_base", bodyname2=hinged_name)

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
                rgba=[0.75, 0.55, 0.25, 1.0], is_static=False, friction=fric,
            )

    return spec


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compose and optionally view the Kinova SGS scene.")
    parser.add_argument("--task", choices=["rod_in_hole", "nut_and_bolt", "gear_mesh", "none"], default="rod_in_hole")
    parser.add_argument("--view", action="store_true", help="Launch interactive MuJoCo viewer.")
    args = parser.parse_args()

    task_arg: TaskName | None = None if args.task == "none" else args.task  # type: ignore[assignment]
    s = compose_scene_spec(task_arg)
    m = s.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    print(f"[{args.task}] compiled OK: nq={m.nq}, nv={m.nv}, nu={m.nu}, ngeom={m.ngeom}, ncam={m.ncam}")

    if args.view:
        import mujoco.viewer
        mujoco.viewer.launch(m, d)
