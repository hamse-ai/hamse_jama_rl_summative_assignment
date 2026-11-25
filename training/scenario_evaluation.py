"""Compare baseline and trained policies across fixed operating scenarios."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from environment.scenarios import SCENARIOS
from training.agents import load_agent
from training.evaluation import POLICIES, _run_episode


def evaluate_scenarios(
    episodes: int = 20,
    seed: int = 7,
    checkpoints: dict[str, str | Path] | None = None,
    scenarios: tuple[str, ...] | None = None,
    output_dir: str | Path = "outputs/scenario_evaluation",
) -> tuple[list[dict], list[dict]]:
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    chosen_scenarios = scenarios or tuple(SCENARIOS)
    unknown = set(chosen_scenarios) - SCENARIOS.keys()
    if unknown:
        raise ValueError(f"Unknown scenario(s): {', '.join(sorted(unknown))}")

    policies = dict(POLICIES)
    for algorithm, path in (checkpoints or {}).items():
        if path:
            policies[algorithm] = load_agent(path, algorithm)

    episode_rows: list[dict] = []
    summary_rows: list[dict] = []
    for scenario_name in chosen_scenarios:
        config = SCENARIOS[scenario_name]
        for policy_name, policy in policies.items():
            results = []
            for index in range(episodes):
                current_seed = seed + index
                result = _run_episode(policy, current_seed, config)
                result.update(scenario=scenario_name, policy=policy_name, seed=current_seed)
                results.append(result)
                episode_rows.append(result)
            metrics = [key for key, value in results[0].items()
                       if isinstance(value, (float, int)) and key not in {"seed"}]
            row: dict[str, str | int | float] = {
                "scenario": scenario_name,
                "policy": policy_name,
                "episodes": episodes,
            }
            for metric in metrics:
                values = np.asarray([result[metric] for result in results], dtype=np.float64)
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_std"] = float(values.std(ddof=1)) if episodes > 1 else 0.0
            summary_rows.append(row)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "scenario_episodes.csv", episode_rows)
    _write_csv(output / "scenario_summary.csv", summary_rows)
    return episode_rows, summary_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline and trained policies across scenarios")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--scenario", action="append", choices=tuple(SCENARIOS), dest="scenarios")
    parser.add_argument("--dqn", help="DQN checkpoint path")
    parser.add_argument("--reinforce", help="REINFORCE checkpoint path")
    parser.add_argument("--ppo", help="PPO checkpoint path")
    parser.add_argument("--a2c", help="A2C checkpoint path")
    parser.add_argument("--output-dir", default="outputs/scenario_evaluation")
    args = parser.parse_args()
    checkpoints = {name: path for name, path in {
        "dqn": args.dqn, "reinforce": args.reinforce, "ppo": args.ppo, "a2c": args.a2c,
    }.items() if path}
    _, summary = evaluate_scenarios(args.episodes, args.seed, checkpoints, tuple(args.scenarios) if args.scenarios else None, args.output_dir)
    print(f"Saved scenario results to {Path(args.output_dir).resolve()}")
    for row in summary:
        print(f"{row['scenario']}/{row['policy']}: reward={row['episode_reward_mean']:.2f}, "
              f"success={row['successful_referral_rate_mean']:.1%}")


if __name__ == "__main__":
    main()
