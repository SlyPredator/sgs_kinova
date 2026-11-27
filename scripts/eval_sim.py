"""Evaluate a trained SGS teacher policy and optionally play it back in MuJoCo viewer."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict

import mujoco
import mujoco.viewer
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from kinova_sgs_mjlab.assets.compose_scene import compose_scene_spec
from kinova_sgs_mjlab.tasks.sgs_assembly.env_cfg import (
    sgs_assembly_env_cfg,
    sgs_ppo_runner_cfg,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate / play back SGS teacher policy.")
    parser.add_argument(
        "--task",
        choices=["rod_in_hole", "nut_and_bolt", "gear_mesh"],
        default="rod_in_hole",
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model_*.pt")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--strategy", choices=["all", "near_goal", "stable_grasp", "reaching"], default="all")
    parser.add_argument("--view", action="store_true", help="Launch live MuJoCo 3D playback.")
    parser.add_argument("--episodes", type=int, default=10, help="Episodes to play when --view is set.")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    num_envs = 1 if args.view else args.num_envs
    env_cfg = sgs_assembly_env_cfg(task=args.task, num_envs=num_envs)
    env_cfg.observations["actor"].terms["point_cloud"].params["noise_std"] = 0.0
    rl_cfg = sgs_ppo_runner_cfg(experiment_name=f"sgs_{args.task}")

    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=1.0)
    runner = MjlabOnPolicyRunner(vec_env, asdict(rl_cfg), log_dir=None, device=args.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=args.device)

    strat_map = {"near_goal": 0, "stable_grasp": 1, "reaching": 2}
    if args.strategy != "all":
        sid = strat_map[args.strategy]
        sampler = env._sgs_sampler
        mask = sampler.strategy_id == sid
        sampler.probs[:] = mask.float() / mask.sum().float()
        env.reset()

    if args.view:
        m = compose_scene_spec(args.task).compile()
        d = mujoco.MjData(m)
        obs = vec_env.get_observations()
        with mujoco.viewer.launch_passive(m, d) as viewer:
            ep = 0
            while viewer.is_running() and ep < args.episodes:
                with torch.no_grad():
                    actions = policy(obs)
                obs, rew, dones, _ = vec_env.step(actions)
                d.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                mujoco.mj_forward(m, d)
                viewer.sync()
                time.sleep(0.1)  # 10 Hz policy rate
                if dones[0]:
                    ep += 1
                    status = "SUCCESS" if rew[0] > 50.0 else ("FAIL" if rew[0] < -0.5 else "TIMEOUT")
                    print(f"Episode {ep}/{args.episodes}: {status} (rew={rew[0].item():.1f})")
    else:
        obs = vec_env.get_observations()
        init_strat = env._sgs_sampler.strategy_id[env._sgs_config_ids].clone()
        done_mask = torch.zeros(num_envs, dtype=torch.bool, device=args.device)
        succeeded = torch.zeros(num_envs, dtype=torch.bool, device=args.device)
        failed = torch.zeros(num_envs, dtype=torch.bool, device=args.device)
        ep_len = torch.zeros(num_envs, dtype=torch.long, device=args.device)

        with torch.no_grad():
            for step in range(100):
                actions = policy(obs)
                obs, rew, dones, _ = vec_env.step(actions)
                newly_done = dones.bool() & (~done_mask)
                if newly_done.any():
                    succeeded[newly_done] = rew[newly_done] > 50.0
                    failed[newly_done] = rew[newly_done] < -0.5
                    ep_len[newly_done] = step + 1
                    done_mask |= newly_done
                if done_mask.all():
                    break
        ep_len[~done_mask] = 100
        print(
            f"[{args.task}] success={succeeded.float().mean().item()*100:.1f}%, "
            f"fail={failed.float().mean().item()*100:.1f}%, mean_len={ep_len.float().mean().item():.1f}"
        )
        for s_id, name in enumerate(("Near-Goal", "Stable-Grasp", "Reaching")):
            m = init_strat == s_id
            if m.any():
                print(f"  {name:13s} (n={int(m.sum()):3d}): success={succeeded[m].float().mean().item()*100:5.1f}%")

    env.close()


if __name__ == "__main__":
    main()
