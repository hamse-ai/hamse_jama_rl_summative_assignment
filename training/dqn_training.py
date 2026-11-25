"""DQN training entry point (implementation follows environment validation)."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a masked DQN referral policy")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    raise NotImplementedError(
        f"DQN trainer is the next implementation milestone (steps={args.steps}, seed={args.seed})."
    )


if __name__ == "__main__":
    main()
