"""Policy-gradient training entry point for REINFORCE, PPO, and A2C."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a masked policy-gradient referral policy")
    parser.add_argument("algorithm", choices=("reinforce", "ppo", "a2c"))
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    raise NotImplementedError(
        f"Policy-gradient trainer is the next implementation milestone ({args.algorithm}, steps={args.steps}, seed={args.seed})."
    )


if __name__ == "__main__":
    main()
