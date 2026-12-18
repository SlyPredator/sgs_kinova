"""ManagerBasedRLEnvCfg and rsl_rl PPO config for Kinova 6-DOF SGS assembly."""

from __future__ import annotations

from pathlib import Path

from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import time_out
from mjlab.managers import (
    EventTermCfg,
    MetricsTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg

from kinova_sgs_mjlab.assets.compose_scene import TaskName, compose_scene_spec
from kinova_sgs_mjlab.controllers.gripper import BinaryGripperActionCfg
from kinova_sgs_mjlab.controllers.osc import RelativeCartesianOSCActionCfg
from kinova_sgs_mjlab.tasks.sgs_assembly.mdp import (
    events,
    metrics,
    observations,
    rewards,
    terminations,
)

_PKG_ROOT = Path(__file__).resolve().parents[2]


def sgs_assembly_env_cfg(
    task: TaskName = "rod_in_hole",
    num_envs: int = 2048,
    buffer_path: str | Path | None = None,
    episode_length_s: float = 10.0,
) -> ManagerBasedRlEnvCfg:
    """Build ``ManagerBasedRlEnvCfg`` for a NIST ATB1 assembly task (200 Hz sim, 10 Hz policy)."""
    if buffer_path is None:
        buffer_path = _PKG_ROOT / "buffers" / f"{task}_reset_buffer.pt"

    articulation = EntityArticulationInfoCfg(
        actuators=(
            XmlActuatorCfg(
                target_names_expr=("joint_[1-6]",),
                command_field="effort",
                transmission_type=TransmissionType.JOINT,
            ),
            XmlActuatorCfg(
                target_names_expr=(".*split",),
                command_field="position",
                transmission_type=TransmissionType.TENDON,
            ),
        ),
        soft_joint_pos_limit_factor=0.95,
    )

    def _build_mjlab_spec():
        spec = compose_scene_spec(task=task)
        for key in list(spec.keys):
            spec.delete(key)
        return spec

    robot_entity = EntityCfg(
        spec_fn=_build_mjlab_spec,
        articulation=articulation,
    )

    # nut_and_bolt can generate up to ~610 contacts/env; gear_mesh peaks around ~420 contacts / 1875 constraints.
    _ncon_map = {"rod_in_hole": 128, "gear_mesh": 520, "nut_and_bolt": 650}
    _njmax_map = {"rod_in_hole": 576, "gear_mesh": 2200, "nut_and_bolt": 2664}
    contacts_per_env = _ncon_map[task]
    njmax_per_env = _njmax_map[task]

    actor_terms = {
        "arm_sin_cos": ObservationTermCfg(func=observations.arm_joint_sin_cos),
        "gripper_pos": ObservationTermCfg(func=observations.gripper_aperture),
        "ee_pose": ObservationTermCfg(func=observations.ee_pose_in_env),
        "prev_action": ObservationTermCfg(func=observations.previous_action),
        "point_cloud": ObservationTermCfg(
            func=observations.gripper_frame_point_cloud,
            params={"task": task, "num_pts_per_part": 128, "noise_std": 0.001},
        ),
    }

    critic_terms = {
        **actor_terms,
        "arm_vel": ObservationTermCfg(func=observations.arm_joint_vel),
        "obj_pose": ObservationTermCfg(
            func=observations.object_pose_in_env,
            params={"task": task},
        ),
        "dr_params": ObservationTermCfg(func=observations.dr_params),
    }

    return ManagerBasedRlEnvCfg(
        decimation=20,  # 200 Hz physics / 20 = 10 Hz policy
        episode_length_s=episode_length_s,
        scale_rewards_by_dt=False,
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=1.5,
            entities={"robot": robot_entity},
        ),
        sim=SimulationCfg(
            nconmax=contacts_per_env,
            njmax=njmax_per_env,
            mujoco=MujocoCfg(
                timestep=0.005,
                integrator="implicitfast",
                impratio=10.0,
                cone="elliptic",
                iterations=50,
                ls_iterations=50,
            ),
        ),
        observations={
            "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True),
            "critic": ObservationGroupCfg(terms=critic_terms, concatenate_terms=True),
        },
        actions={
            "arm_osc": RelativeCartesianOSCActionCfg(entity_name="robot"),
            "gripper": BinaryGripperActionCfg(entity_name="robot"),
        },
        rewards={
            "success": RewardTermCfg(
                func=rewards.reward_success,
                weight=100.0,
                params={"task": task},
            ),
            "failure": RewardTermCfg(
                func=rewards.reward_failure,
                weight=-1.0,
                params={"task": task},
            ),
            "action_l2": RewardTermCfg(
                func=rewards.reward_action_l2,
                weight=-1e-5,
            ),
            "action_rate_l2": RewardTermCfg(
                func=rewards.reward_action_rate_l2,
                weight=-1e-4,
            ),
            "arm_vel_l2": RewardTermCfg(
                func=rewards.reward_arm_vel_l2,
                weight=-1e-4,
            ),
        },
        terminations={
            "time_out": TerminationTermCfg(func=time_out, time_out=True),
            "success": TerminationTermCfg(
                func=terminations.is_assembly_success,
                params={"task": task},
            ),
            "failure": TerminationTermCfg(
                func=terminations.is_safety_failure,
                params={"task": task},
            ),
        },
        events={
            "sgs_reset": EventTermCfg(
                func=events.sgs_reset_event,
                mode="reset",
                params={"task": task, "buffer_path": str(buffer_path)},
            ),
            "dr_osc_gains": EventTermCfg(
                func=events.randomize_osc_gains,
                mode="reset",
            ),
        },
        metrics={
            "sgs/frac_near_goal": MetricsTermCfg(
                func=metrics.sgs_strategy_frac, params={"strategy_id": 0}, reduce="last"
            ),
            "sgs/frac_stable_grasp": MetricsTermCfg(
                func=metrics.sgs_strategy_frac, params={"strategy_id": 1}, reduce="last"
            ),
            "sgs/frac_reaching": MetricsTermCfg(
                func=metrics.sgs_strategy_frac, params={"strategy_id": 2}, reduce="last"
            ),
            "sgs/p_near_goal": MetricsTermCfg(
                func=metrics.sgs_strategy_success_rate, params={"strategy_id": 0}, reduce="last"
            ),
            "sgs/p_stable_grasp": MetricsTermCfg(
                func=metrics.sgs_strategy_success_rate, params={"strategy_id": 1}, reduce="last"
            ),
            "sgs/p_reaching": MetricsTermCfg(
                func=metrics.sgs_strategy_success_rate, params={"strategy_id": 2}, reduce="last"
            ),
            "sgs/explored_frac": MetricsTermCfg(
                func=metrics.sgs_explored_frac, reduce="last"
            ),
        },
    )


def sgs_ppo_runner_cfg(
    experiment_name: str = "sgs_rod_in_hole",
    max_iterations: int = 1500,
) -> RslRlOnPolicyRunnerCfg:
    """PPO runner configuration for point-cloud teacher RL."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.5,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment_name,
        logger="tensorboard",
        save_interval=50,
        num_steps_per_env=24,
        max_iterations=max_iterations,
    )
