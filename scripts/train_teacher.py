"""Train point-cloud PPO teacher with Success Guided Sampling (SGS) in mjlab."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from kinova_sgs_mjlab.tasks.sgs_assembly.env_cfg import (
    sgs_assembly_env_cfg,
    sgs_ppo_runner_cfg,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SGS point-cloud PPO teacher.")
    parser.add_argument(
        "--task",
        choices=["rod_in_hole", "nut_and_bolt", "gear_mesh"],
        default="rod_in_hole",
    )
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--max-iterations", type=int, default=1500)
    parser.add_argument("--num-steps-per-env", type=int, default=24)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--log-dir", type=str, default="logs/teacher")
    parser.add_argument("--resume", type=str, default=None, help="Path to model_*.pt to resume from.")
    args = parser.parse_args()

    env_cfg = sgs_assembly_env_cfg(task=args.task, num_envs=args.num_envs)
    rl_cfg = sgs_ppo_runner_cfg(
        experiment_name=f"sgs_{args.task}",
        max_iterations=args.max_iterations,
    )
    rl_cfg.num_steps_per_env = args.num_steps_per_env

    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    log_dir = Path(args.log_dir) / args.task
    log_dir.mkdir(parents=True, exist_ok=True)
    runner = MjlabOnPolicyRunner(
        vec_env,
        asdict(rl_cfg),
        log_dir=str(log_dir),
        device=args.device,
    )
    if args.resume is not None:
        runner.load(args.resume)
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
