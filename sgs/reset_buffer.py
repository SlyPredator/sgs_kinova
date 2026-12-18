"""Offline collision-checked 32,768-state OmniReset buffer generator."""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np
import torch

from kinova_sgs_mjlab.assets.compose_scene import TaskName, compose_scene_spec
from kinova_sgs_mjlab.sgs.symmetries import sample_symmetric_pose

# Insertive object name and receptacle Z-bounds per task (in board_pos frame).
_TASK_GEOM: dict[TaskName, dict] = {
    "rod_in_hole": {
        "obj_name": "rod_16mm",
        "z_goal": 0.000,
        "z_rim": 0.009,
        "z_table": 0.000,
        "obj_grasp_z": 0.032,  # Grasp near upper half of 50mm rod
        "closed_driver": 0.72,
    },
    "nut_and_bolt": {
        "obj_name": "nut_m16",
        "z_goal": -0.006,
        "z_rim": 0.025,
        "z_table": -0.016,
        "obj_grasp_z": 0.0225,
        "closed_driver": 0.65,
    },
    "gear_mesh": {
        "obj_name": "gear_medium",
        "z_goal": 0.000,
        "z_rim": 0.022,
        "z_table": -0.005,
        "obj_grasp_z": 0.021,  # Grasp 22mm top hub clear of gear_base & adjacent gears
        "closed_driver": 0.52,
    },
}


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _quat_err_rotvec(q_des: np.ndarray, q_cur: np.ndarray) -> np.ndarray:
    q_conj = np.array([q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]], dtype=np.float64)
    qe = _quat_mul(q_des, q_conj)
    if qe[0] < 0.0:
        qe = -qe
    s = float(np.linalg.norm(qe[1:]))
    if s < 1e-8:
        return 2.0 * qe[1:]
    return (2.0 * np.arctan2(s, float(qe[0])) / s) * qe[1:]


def _solve_ik(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    site_id: int,
    arm_qadr: np.ndarray,
    arm_vadr: np.ndarray,
    jnt_low: np.ndarray,
    jnt_high: np.ndarray,
    jnt_limited: np.ndarray,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    jacp: np.ndarray,
    jacr: np.ndarray,
    max_iters: int = 30,
) -> tuple[bool, float]:
    """Damped least-squares IK for the 6-DOF Gen3 arm."""
    lam2 = 1e-3
    cur_quat = np.zeros(4, dtype=np.float64)
    for _ in range(max_iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        cur_pos = d.site_xpos[site_id]
        mujoco.mju_mat2Quat(cur_quat, d.site_xmat[site_id])

        ep = target_pos - cur_pos
        er = _quat_err_rotvec(target_quat, cur_quat)
        err = np.concatenate([ep, er])
        if np.linalg.norm(ep) < 0.002 and np.linalg.norm(er) < 0.02:
            return True, float(np.linalg.norm(ep))

        mujoco.mj_jacSite(m, d, jacp, jacr, site_id)
        J = np.vstack([jacp[:, arm_vadr], jacr[:, arm_vadr]])
        dq = np.linalg.solve(J.T @ J + lam2 * np.eye(6), J.T @ err)
        dq = np.clip(dq, -0.3, 0.3)
        q = d.qpos[arm_qadr] + dq
        q[jnt_limited] = np.clip(q[jnt_limited], jnt_low[jnt_limited], jnt_high[jnt_limited])
        d.qpos[arm_qadr] = q

    mujoco.mj_kinematics(m, d)
    pos_err = float(np.linalg.norm(target_pos - d.site_xpos[site_id]))
    mujoco.mju_mat2Quat(cur_quat, d.site_xmat[site_id])
    ori_err = float(np.linalg.norm(_quat_err_rotvec(target_quat, cur_quat)))
    return (pos_err < 0.005 and ori_err < 0.08), pos_err


def _worker_generate(args: tuple[TaskName, int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    task, count, seed, worker_id = args
    rng = np.random.default_rng(seed + worker_id * 10007)
    m = compose_scene_spec(task).compile()
    d = mujoco.MjData(m)
    cfg = _TASK_GEOM[task]
    board_pos = np.array([0.45, 0.0, 0.0], dtype=np.float64)

    site_id = m.site("gripper/grasp_site").id
    arm_jids = np.array([m.joint(f"joint_{i}").id for i in range(1, 7)], dtype=np.int32)
    arm_qadr = np.array([m.jnt_qposadr[j] for j in arm_jids], dtype=np.int32)
    arm_vadr = np.array([m.jnt_dofadr[j] for j in arm_jids], dtype=np.int32)
    jnt_limited = m.jnt_limited[arm_jids].astype(bool)
    jnt_low = m.jnt_range[arm_jids, 0]
    jnt_high = m.jnt_range[arm_jids, 1]

    obj_qadr = m.jnt_qposadr[m.joint(f"{cfg['obj_name']}_joint").id]
    grip_jids = np.array([
        m.joint(n).id for n in (
            "gripper/left_driver_joint",
            "gripper/left_spring_link_joint",
            "gripper/left_follower",
            "gripper/right_driver_joint",
            "gripper/right_spring_link_joint",
            "gripper/right_follower_joint",
        )
    ], dtype=np.int32)
    grip_qadr = np.array([m.jnt_qposadr[j] for j in grip_jids], dtype=np.int32)

    # Pre-compute 4-bar linkage gripper qpos lookup table for ctrl in [0, 255].
    grip_lut = []
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.qpos[obj_qadr + 2] = -1.0  # Keep object away during LUT build
    for ctrl_val in np.linspace(0.0, 230.0, 32):
        d.ctrl[6] = ctrl_val
        for _ in range(25):
            mujoco.mj_step(m, d)
        grip_lut.append((float(d.qpos[grip_qadr[0]]), d.qpos[grip_qadr].copy()))
    lut_drv = np.array([g[0] for g in grip_lut])
    lut_qpos = np.array([g[1] for g in grip_lut])

    jacp = np.zeros((3, m.nv), dtype=np.float64)
    jacr = np.zeros((3, m.nv), dtype=np.float64)

    qpos_out = np.zeros((count, m.nq), dtype=np.float32)
    obj_pose_out = np.zeros((count, 7), dtype=np.float32)
    strat_out = np.zeros((count,), dtype=np.int64)

    # Top-down gripper orientation: +Z of grasp_site pointing downward (-Z world).
    q_down = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

    collected = 0
    attempts = 0
    max_attempts = count * 50
    while collected < count and attempts < max_attempts:
        attempts += 1
        family = collected % 4  # 0: Near-Goal, 1: Stable-Grasp, 2: Resting-PreGrasp, 3: Reaching
        strategy = 1 if family == 2 else (2 if family == 3 else family)
        mujoco.mj_resetDataKeyframe(m, d, 0)

        if family == 0:
            # Near-Goal: object along assembly axis
            frac = float(rng.uniform(0.0, 1.1))
            z = cfg["z_goal"] + frac * (cfg["z_rim"] - cfg["z_goal"])
            xy_jit = rng.uniform(-0.0005, 0.0005, size=2) if frac > 0.85 else np.zeros(2)
            base = np.array([board_pos[0] + xy_jit[0], board_pos[1] + xy_jit[1], z])
            extra_yaw = 2.0 * np.pi * (z - cfg["z_goal"]) / 0.002 if task == "nut_and_bolt" else 0.0
            obj_pos, obj_quat = sample_symmetric_pose(task, base, rng, extra_yaw=extra_yaw)
            grasp_center = obj_pos.copy()
            if task == "gear_mesh":
                # gear_medium mesh is offset +0.020 m in local X from body origin; keep centered on shaft.
                yaw_g = 2.0 * np.arctan2(obj_quat[3], obj_quat[0])
                shaft_world = np.array([board_pos[0] + 0.020 + xy_jit[0], board_pos[1] + xy_jit[1], z])
                obj_pos = shaft_world - np.array([0.020 * np.cos(yaw_g), 0.020 * np.sin(yaw_g), 0.0])
                grasp_center = shaft_world
            ee_target = np.array([
                grasp_center[0] + rng.uniform(-0.003, 0.003),
                grasp_center[1] + rng.uniform(-0.003, 0.003),
                base[2] + cfg["obj_grasp_z"] + rng.uniform(-0.004, 0.004),
            ])
            drv = float(rng.uniform(cfg["closed_driver"] - 0.15, cfg["closed_driver"] + 0.05))
        elif family == 1:
            # Stable-Grasp (ObjectAnywhereEEGrasped): object above receptacle with snug aperture
            base = np.array([
                board_pos[0] + rng.uniform(-0.04, 0.04),
                board_pos[1] + rng.uniform(-0.04, 0.04),
                cfg["z_rim"] + rng.uniform(0.01, 0.06),
            ])
            obj_pos, obj_quat = sample_symmetric_pose(task, base, rng)
            grasp_center = obj_pos.copy()
            if task == "gear_mesh":
                yaw_g = 2.0 * np.arctan2(obj_quat[3], obj_quat[0])
                grasp_center = obj_pos + np.array([0.020 * np.cos(yaw_g), 0.020 * np.sin(yaw_g), 0.0])
            ee_target = np.array([
                grasp_center[0] + rng.uniform(-0.003, 0.003),
                grasp_center[1] + rng.uniform(-0.003, 0.003),
                base[2] + cfg["obj_grasp_z"] + rng.uniform(-0.004, 0.004),
            ])
            drv = float(rng.uniform(cfg["closed_driver"] - 0.04, cfg["closed_driver"] + 0.02))
        elif family == 2:
            # ObjectRestingEEGrasped: object resting on table, gripper open/poised over grasp target
            if task == "gear_mesh":
                y_sign = -1.0 if bool(rng.integers(0, 2)) else 1.0
                y_off = y_sign * float(rng.uniform(0.055, 0.14))
            else:
                y_off = float(rng.uniform(-0.10, 0.10))
            base = np.array([
                board_pos[0] + rng.uniform(-0.08, 0.08),
                board_pos[1] + y_off,
                cfg["z_table"],
            ])
            obj_pos, obj_quat = sample_symmetric_pose(task, base, rng)
            grasp_center = obj_pos.copy()
            if task == "gear_mesh":
                yaw_g = 2.0 * np.arctan2(obj_quat[3], obj_quat[0])
                grasp_center = obj_pos + np.array([0.020 * np.cos(yaw_g), 0.020 * np.sin(yaw_g), 0.0])
            ee_target = np.array([
                grasp_center[0] + rng.uniform(-0.004, 0.004),
                grasp_center[1] + rng.uniform(-0.004, 0.004),
                base[2] + cfg["obj_grasp_z"] + rng.uniform(0.002, 0.015),
            ])
            drv = float(rng.uniform(0.0, 0.35))
        else:
            # Reaching (ObjectAnywhereEEAnywhere): object anywhere on board, EE above board
            if task == "gear_mesh":
                # Spawn gear_medium clear of gear_base (y in [-0.03, 0.03]) so it lands on the table.
                y_sign = -1.0 if bool(rng.integers(0, 2)) else 1.0
                y_off = y_sign * float(rng.uniform(0.055, 0.14))
            else:
                y_off = float(rng.uniform(-0.10, 0.10))
            base = np.array([
                board_pos[0] + rng.uniform(-0.08, 0.08),
                board_pos[1] + y_off,
                float(rng.uniform(0.03, 0.08)),
            ])
            obj_pos, obj_quat = sample_symmetric_pose(task, base, rng)
            ee_target = np.array([
                board_pos[0] + rng.uniform(-0.10, 0.10),
                board_pos[1] + rng.uniform(-0.12, 0.12),
                float(rng.uniform(0.12, 0.28)),
            ])
            drv = float(rng.uniform(0.0, 0.65))

        yaw_ee = float(rng.uniform(-np.pi / 4, np.pi / 4))
        q_yaw = np.array([np.cos(0.5 * yaw_ee), 0.0, 0.0, np.sin(0.5 * yaw_ee)])
        ee_quat = _quat_mul(q_yaw, q_down)

        # Set object pose & 4-bar-consistent gripper aperture
        d.qpos[obj_qadr : obj_qadr + 3] = obj_pos
        d.qpos[obj_qadr + 3 : obj_qadr + 7] = obj_quat
        drv = float(np.clip(drv, 0.0, float(lut_drv[-1])))
        idx = int(np.argmin(np.abs(lut_drv - drv)))
        d.qpos[grip_qadr] = lut_qpos[idx]

        ok, _ = _solve_ik(
            m, d, site_id, arm_qadr, arm_vadr,
            jnt_low, jnt_high, jnt_limited,
            ee_target, ee_quat, jacp, jacr,
        )
        if not ok:
            continue

        mujoco.mj_forward(m, d)
        # Reject severe interpenetrations (> 3 mm), ignoring static-to-hinged shaft contacts.
        if d.ncon > 0:
            bad = False
            for ci in range(d.ncon):
                c = d.contact[ci]
                if c.dist < -0.003:
                    b1 = m.body(m.geom_bodyid[c.geom1]).name
                    b2 = m.body(m.geom_bodyid[c.geom2]).name
                    if {b1, b2} in ({"gear_base", "gear_small"}, {"gear_base", "gear_large"}):
                        continue
                    bad = True
                    break
            if bad:
                continue

        qpos_out[collected] = d.qpos.astype(np.float32)
        obj_pose_out[collected, :3] = obj_pos.astype(np.float32)
        obj_pose_out[collected, 3:] = obj_quat.astype(np.float32)
        strat_out[collected] = strategy
        collected += 1

    if collected < count:
        raise RuntimeError(
            f"[{task}] Worker {worker_id} only collected {collected}/{count} states "
            f"after {max_attempts} attempts."
        )
    return qpos_out, obj_pose_out, strat_out


def generate_reset_buffer(
    task: TaskName,
    num_states: int = 32768,
    out_path: Path | str | None = None,
    seed: int = 42,
    num_workers: int = 8,
) -> dict[str, torch.Tensor | str]:
    """Generate and optionally save a collision-checked reset buffer of ``num_states``."""
    num_workers = max(1, min(num_workers, num_states))
    base_count = num_states // num_workers
    counts = [base_count + (1 if i < num_states % num_workers else 0) for i in range(num_workers)]
    args = [(task, c, seed, i) for i, c in enumerate(counts)]

    if num_workers == 1:
        results = [_worker_generate(args[0])]
    else:
        with mp.Pool(processes=num_workers) as pool:
            results = pool.map(_worker_generate, args)

    qpos = torch.from_numpy(np.concatenate([r[0] for r in results], axis=0))
    obj_pose = torch.from_numpy(np.concatenate([r[1] for r in results], axis=0))
    strategy_id = torch.from_numpy(np.concatenate([r[2] for r in results], axis=0))

    m = compose_scene_spec(task).compile()
    qvel = torch.zeros((num_states, m.nv), dtype=torch.float32)

    # Shuffle deterministically so strategies are mixed across indices
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_states, generator=gen)
    buffer = {
        "qpos": qpos[perm],
        "qvel": qvel,
        "obj_pose": obj_pose[perm],
        "strategy_id": strategy_id[perm],
        "task": task,
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(buffer, out_path)

    return buffer
