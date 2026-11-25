"""Evaluate simple baseline policies on repeatable environment seeds."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable

import numpy as np

from environment.custom_env import MaternRouteEnv
from environment.custom_env import EnvironmentConfig
from training.baselines import (
    fifo_action,
    nearest_compatible_action,
    random_valid_action,
    urgency_first_action,
)

Policy = Callable[[np.ndarray, np.ndarray, np.random.Generator], int]


def _random(obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
    return random_valid_action(mask, rng)


def _fifo(obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
    return fifo_action(mask, obs)


def _urgency(obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
    return urgency_first_action(mask, obs)


def _nearest(obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
    return nearest_compatible_action(mask, obs)


POLICIES: dict[str, Policy] = {
    "random_valid": _random,
    "fifo": _fifo,
    "urgency_first": _urgency,
    "nearest_compatible": _nearest,
}


def _run_episode(
    policy: Policy,
    seed: int,
    config: EnvironmentConfig | None = None,
) -> dict[str, float | int]:
    env = MaternRouteEnv(config)
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 1_000_003)
    episode_reward = 0.0
    while True:
        action = policy(obs, info["action_mask"], rng)
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        if terminated or truncated:
            break
    row: dict[str, float | int] = {
        "seed": seed,
        "episode_reward": episode_reward,
        "generated_referrals": env._generated,
        "completed_referrals": info["completed_referrals"],
        "unresolved_referrals": info["unresolved_referrals"],
    }
    row.update(info["episode_metrics"])
    env.close()
    return row


def evaluate_baselines(
    episodes: int = 20,
    seed: int = 7,
    output_dir: str | Path = "outputs/baselines",
) -> tuple[list[dict], list[dict]]:
    """Run every baseline on the same seeds and write detailed and summary CSVs."""
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    per_episode: list[dict] = []
    summary: list[dict] = []
    metric_names: list[str] | None = None

    for policy_name, policy in POLICIES.items():
        rows = []
        for episode in range(episodes):
            result = _run_episode(policy, seed + episode)
            result["policy"] = policy_name
            rows.append(result)
            per_episode.append(result)
        if metric_names is None:
            metric_names = [key for key, value in rows[0].items() if isinstance(value, (float, int)) and key != "seed"]
        summary_row: dict[str, str | float | int] = {"policy": policy_name, "episodes": episodes}
        for metric in metric_names:
            values = np.asarray([row[metric] for row in rows], dtype=np.float64)
            summary_row[f"{metric}_mean"] = float(values.mean())
            summary_row[f"{metric}_std"] = float(values.std(ddof=1)) if episodes > 1 else 0.0
        summary.append(summary_row)

    _write_csv(destination / "baseline_episodes.csv", per_episode)
    _write_csv(destination / "baseline_summary.csv", summary)
    return per_episode, summary


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate referral allocation baselines")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default="outputs/baselines")
    args = parser.parse_args()
    _, summary = evaluate_baselines(args.episodes, args.seed, args.output_dir)
    print(f"Saved baseline results to {Path(args.output_dir).resolve()}")
    for row in summary:
        print(
            f"{row['policy']}: reward={row['episode_reward_mean']:.2f} +/- "
            f"{row['episode_reward_std']:.2f}, success={row['successful_referral_rate_mean']:.1%}"
        )


if __name__ == "__main__":
    main()
