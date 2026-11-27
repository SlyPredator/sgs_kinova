"""CLI script to build the 32,768-state OmniReset buffer for a NIST ATB1 task."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from kinova_sgs_mjlab.sgs.reset_buffer import generate_reset_buffer


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SGS/OmniReset initial-state buffer.")
    parser.add_argument(
        "--task",
        choices=["rod_in_hole", "nut_and_bolt", "gear_mesh"],
        default="rod_in_hole",
    )
    parser.add_argument("--num-states", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output .pt path (defaults to buffers/<task>_reset_buffer.pt).",
    )
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else Path("buffers") / f"{args.task}_reset_buffer.pt"
    t0 = time.perf_counter()
    buf = generate_reset_buffer(
        task=args.task,
        num_states=args.num_states,
        out_path=out_path,
        seed=args.seed,
        num_workers=args.workers,
    )
    dt = time.perf_counter() - t0
    counts = [(buf["strategy_id"] == i).sum().item() for i in range(3)]
    print(
        f"[{args.task}] Generated {args.num_states} states in {dt:.1f}s -> {out_path}\n"
        f"  qpos={tuple(buf['qpos'].shape)}, qvel={tuple(buf['qvel'].shape)}, "
        f"obj_pose={tuple(buf['obj_pose'].shape)}, strategy_counts={counts}"
    )


if __name__ == "__main__":
    main()
