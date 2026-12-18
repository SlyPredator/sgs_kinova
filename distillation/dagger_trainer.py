"""Online 1-step DAgger trainer with 6.67% held-out evaluation pool."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.sensor import CameraSensorCfg

from kinova_sgs_mjlab.assets.compose_scene import TaskName
from kinova_sgs_mjlab.distillation.student_net import DualRGBStudent
from kinova_sgs_mjlab.distillation.visual_dr import VisualDomainRandomizer
from kinova_sgs_mjlab.tasks.sgs_assembly.env_cfg import (
    sgs_assembly_env_cfg,
    sgs_ppo_runner_cfg,
)


def _extract_rgb(sensor_data: torch.Tensor) -> torch.Tensor:
    """Convert CameraSensorData.rgb (N, H, W, 3) uint8/float -> (N, 3, H, W) float [0, 1]."""
    x = sensor_data.permute(0, 3, 1, 2).contiguous()
    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    else:
        x = x.float().clamp(0.0, 1.0)
    return x


class OnlineDAggerTrainer:
    """Distills a frozen point-cloud PPO teacher into a Dual-RGB ResNet-18 student
    using online 1-step DAgger (zero replay buffer) and a 6.67% held-out eval pool.
    """

    def __init__(
        self,
        task: TaskName,
        teacher_ckpt: str | Path,
        num_envs: int = 64,
        img_size: tuple[int, int] = (128, 128),
        lr: float = 3e-4,
        heldout_frac: float = 0.0667,
        device: str = "cuda:0",
        log_dir: str | Path = "logs/student",
    ) -> None:
        self.task = task
        self.device = torch.device(device)
        self.log_dir = Path(log_dir) / task
        self.log_dir.mkdir(parents=True, exist_ok=True)

        env_cfg = sgs_assembly_env_cfg(task=task, num_envs=num_envs)
        env_cfg.observations["actor"].terms["point_cloud"].params["noise_std"] = 0.0

        h, w = img_size
        env_cfg.scene.sensors = (env_cfg.scene.sensors or ()) + (
            CameraSensorCfg(
                name="wrist_camera",
                camera_name="robot/gripper/wrist_camera",
                height=h,
                width=w,
                data_types=("rgb",),
                enabled_geom_groups=(0, 1, 2),
                use_shadows=False,
                use_textures=True,
            ),
            CameraSensorCfg(
                name="side_camera",
                camera_name="robot/side_camera",
                height=h,
                width=w,
                data_types=("rgb",),
                enabled_geom_groups=(0, 1, 2),
                use_shadows=False,
                use_textures=True,
            ),
        )

        self.env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        self.vec_env = RslRlVecEnvWrapper(self.env, clip_actions=1.0)

        rl_cfg = sgs_ppo_runner_cfg(experiment_name=f"sgs_{task}")
        runner = MjlabOnPolicyRunner(self.vec_env, asdict(rl_cfg), log_dir=None, device=device)
        runner.load(str(teacher_ckpt))
        self.teacher = runner.get_inference_policy(device=device)

        obs0 = self.vec_env.get_observations()["actor"]
        self.proprio_dim = 26 if obs0.shape[-1] == 1178 else 27
        self.student = DualRGBStudent(proprio_dim=self.proprio_dim, action_dim=7).to(self.device)
        self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=lr, weight_decay=1e-4)
        self.visual_dr = VisualDomainRandomizer().to(self.device)

        # Reserve 6.67% of parallel environments strictly for autonomous student eval
        self.num_eval = max(1, round(heldout_frac * num_envs))
        self.num_train = num_envs - self.num_eval
        assert self.num_train >= 1, "num_envs must be >= 2 to split train and held-out eval pools."

    def train(self, max_steps: int = 5000, log_interval: int = 50) -> dict[str, float]:
        obs = self.vec_env.get_observations()
        wrist_cam = self.env.scene["wrist_camera"]
        side_cam = self.env.scene["side_camera"]

        eval_successes = 0
        eval_episodes = 0
        best_eval_sr = -1.0
        last_loss = 0.0

        for step in range(1, max_steps + 1):
            with torch.no_grad():
                teacher_act = self.teacher(obs).clamp(-1.0, 1.0)

            actor_obs = obs["actor"]
            proprio = actor_obs[:, : self.proprio_dim]

            wrist_rgb = _extract_rgb(wrist_cam.data.rgb)
            side_rgb = _extract_rgb(side_cam.data.rgb)

            # 1-step online DAgger update on training pool only (6.67% held-out excluded)
            self.student.train()
            train_side = self.visual_dr(side_rgb[: self.num_train])
            train_wrist = self.visual_dr(wrist_rgb[: self.num_train])
            pred_train = self.student(train_side, train_wrist, proprio[: self.num_train])
            loss = F.mse_loss(pred_train, teacher_act[: self.num_train])

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
            self.optimizer.step()
            last_loss = float(loss.item())

            # Held-out eval pool acts autonomously using student (no DR, no gradients)
            self.student.eval()
            with torch.no_grad():
                eval_act = self.student(
                    side_rgb[self.num_train :],
                    wrist_rgb[self.num_train :],
                    proprio[self.num_train :],
                )

            env_act = torch.cat([teacher_act[: self.num_train], eval_act], dim=0)
            obs, rew, dones, _ = self.vec_env.step(env_act)

            # Track held-out eval pool episode outcomes
            eval_dones = dones[self.num_train :].bool()
            if eval_dones.any():
                eval_rew = rew[self.num_train :][eval_dones]
                eval_successes += int((eval_rew > 50.0).sum().item())
                eval_episodes += int(eval_dones.sum().item())

            if step % log_interval == 0 or step == max_steps:
                eval_sr = (eval_successes / eval_episodes * 100.0) if eval_episodes > 0 else 0.0
                print(
                    f"[DAgger step {step:5d}/{max_steps}] "
                    f"mse_loss={last_loss:.5f} | "
                    f"heldout_eval_sr={eval_sr:.1f}% ({eval_successes}/{eval_episodes})"
                )
                if eval_episodes >= 5 and eval_sr > best_eval_sr:
                    best_eval_sr = eval_sr
                    torch.save(self.student.state_dict(), self.log_dir / "student_best.pt")
                eval_successes = 0
                eval_episodes = 0

        torch.save(self.student.state_dict(), self.log_dir / "student_latest.pt")
        self.env.close()
        return {"final_mse_loss": last_loss, "best_heldout_sr": best_eval_sr}
