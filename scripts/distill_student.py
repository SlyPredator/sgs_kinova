"""CLI script for online 1-step DAgger RGB student distillation."""

from __future__ import annotations

import argparse

from kinova_sgs_mjlab.distillation.dagger_trainer import OnlineDAggerTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill point-cloud teacher into Dual-RGB student.")
    parser.add_argument(
        "--task",
        choices=["rod_in_hole", "nut_and_bolt", "gear_mesh"],
        default="rod_in_hole",
    )
    parser.add_argument("--teacher-ckpt", type=str, required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--log-dir", type=str, default="logs/student")
    args = parser.parse_args()

    trainer = OnlineDAggerTrainer(
        task=args.task,
        teacher_ckpt=args.teacher_ckpt,
        num_envs=args.num_envs,
        img_size=(args.img_size, args.img_size),
        lr=args.lr,
        device=args.device,
        log_dir=args.log_dir,
    )
    trainer.train(max_steps=args.max_steps, log_interval=args.log_interval)


if __name__ == "__main__":
    main()
