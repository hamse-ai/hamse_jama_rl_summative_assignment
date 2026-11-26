"""Kaggle entry point: train 10 configurations per RL algorithm and evaluate."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

# KAGGLE_EMBEDDED_SOURCE_BOOTSTRAP

def ensure_dependencies() -> None:
    """Use Kaggle's preinstalled torch and avoid downloads in offline kernels."""
    missing = [package for module, package in (("gymnasium", "gymnasium>=1.0,<2"),
                                                ("matplotlib", "matplotlib>=3.9,<3.11"))
               if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", *missing,
        ])


def config_grid(steps: int, smoke: bool):
    from training.dqn_training import DQNConfig
    from training.pg_training import PGConfig

    # lr, gamma, batch, target interval, replay capacity, epsilon decay
    dqn_values = [
        (1e-4, .95, 64, 250, 10000, .25), (3e-4, .95, 64, 500, 20000, .50),
        (1e-3, .95, 128, 500, 20000, .75), (3e-4, .99, 128, 1000, 50000, .50),
        (1e-4, .99, 128, 1000, 50000, .75), (1e-3, .99, 64, 500, 10000, .25),
        (3e-4, .98, 256, 1000, 50000, .25), (1e-4, .98, 64, 250, 20000, .50),
        (1e-3, .97, 256, 500, 10000, .75), (3e-4, .97, 128, 250, 50000, .25),
    ]
    dqn_configs = [
        DQNConfig(total_steps=steps, learning_rate=lr, gamma=gamma, batch_size=batch,
                  replay_capacity=capacity, learning_starts=max(256, batch),
                  target_update_frequency=target,
                  epsilon_decay_steps=max(int(steps * epsilon_fraction), 1),
                  seed=700 + i)
        for i, (lr, gamma, batch, target, capacity, epsilon_fraction) in enumerate(dqn_values)
    ]
    pg_configs = {}
    # REINFORCE: vary its actual return-estimation and exploration controls.
    reinforce_values = [
        (1e-4,.95,.001,64,True), (3e-4,.95,.005,128,True), (1e-3,.95,.01,128,False),
        (3e-4,.99,.001,256,True), (1e-4,.99,.005,128,False), (1e-3,.99,.01,64,True),
        (3e-4,.98,.02,128,False), (1e-4,.98,.01,64,True), (1e-3,.97,.005,256,False),
        (3e-4,.97,.001,64,True),
    ]
    pg_configs["reinforce"] = [
        PGConfig(algorithm="reinforce", total_steps=steps, learning_rate=lr, gamma=gamma,
                 entropy_coefficient=entropy, hidden_size=hidden,
                 normalize_returns=normalize, seed=1700+i)
        for i,(lr,gamma,entropy,hidden,normalize) in enumerate(reinforce_values)
    ]

    # PPO: vary clipping, GAE, entropy, and update epochs alongside shared controls.
    ppo_values = [
        (1e-4,.95,.90,.10,.001,64,2), (3e-4,.95,.95,.20,.005,128,4),
        (1e-3,.95,.97,.30,.01,128,8), (3e-4,.99,.90,.20,.001,256,2),
        (1e-4,.99,.95,.10,.005,128,4), (1e-3,.99,.97,.30,.01,64,2),
        (3e-4,.98,.90,.30,.02,128,8), (1e-4,.98,.97,.20,.01,64,4),
        (1e-3,.97,.95,.10,.005,256,4), (3e-4,.97,.97,.10,.001,64,8),
    ]
    pg_configs["ppo"] = [
        PGConfig(algorithm="ppo", total_steps=steps, learning_rate=lr, gamma=gamma,
                 gae_lambda=gae, clip_epsilon=clip, entropy_coefficient=entropy,
                 hidden_size=hidden, update_epochs=epochs, seed=2700+i)
        for i,(lr,gamma,gae,clip,entropy,hidden,epochs) in enumerate(ppo_values)
    ]

    # A2C: vary n-step advantage estimation, entropy, value weighting, and capacity.
    a2c_values = [
        (1e-4,.95,.90,.001,.25,64), (3e-4,.95,.95,.005,.50,128),
        (1e-3,.95,.97,.01,1.0,128), (3e-4,.99,.90,.001,.50,256),
        (1e-4,.99,.95,.005,1.0,128), (1e-3,.99,.97,.01,.25,64),
        (3e-4,.98,.90,.02,1.0,128), (1e-4,.98,.97,.01,.50,64),
        (1e-3,.97,.95,.005,.25,256), (3e-4,.97,.97,.001,1.0,64),
    ]
    pg_configs["a2c"] = [
        PGConfig(algorithm="a2c", total_steps=steps, learning_rate=lr, gamma=gamma,
                 gae_lambda=gae, entropy_coefficient=entropy, value_coefficient=value,
                 hidden_size=hidden, seed=3700+i)
        for i,(lr,gamma,gae,entropy,value,hidden) in enumerate(a2c_values)
    ]
    if smoke:
        dqn_configs = [dqn_configs[0]]
        pg_configs = {name: values[:1] for name, values in pg_configs.items()}
    return dqn_configs, pg_configs


def main() -> None:
    ensure_dependencies()
    import torch
    from training.agents import load_agent
    from training.dqn_training import DQNConfig, train_dqn
    from training.evaluation import _run_episode
    from training.pg_training import train_policy_gradient

    smoke = os.getenv("MATERNROUTE_SMOKE", "0") == "1"
    steps = int(os.getenv("MATERNROUTE_STEPS", "128" if smoke else "20000"))
    eval_episodes = int(os.getenv("MATERNROUTE_EVAL_EPISODES", "2" if smoke else "5"))
    output = Path(os.getenv("MATERNROUTE_OUTPUT_DIR", "/kaggle/working/maternroute_experiments"))
    output.mkdir(parents=True, exist_ok=True)
    print(f"Python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.cuda.is_available()}")
    print(f"Configurations: 10 per algorithm; steps/config={steps}; validation episodes={eval_episodes}")

    dqn_configs, pg_configs = config_grid(steps, smoke)
    experiments = [("dqn", index, config) for index, config in enumerate(dqn_configs)]
    experiments += [(algorithm, index, config) for algorithm, configs in pg_configs.items()
                    for index, config in enumerate(configs)]
    results = []
    best_checkpoints = {}
    best_scores = {}
    results_file = output / "hyperparameter_results.csv"
    progress_file = output / "progress.json"

    for algorithm, index, config in experiments:
        tag = f"{algorithm}_{index + 1:02d}"
        checkpoint = output / "checkpoints" / f"{tag}.pt"
        log_path = output / "logs" / f"{tag}.csv"
        run_config = asdict(config)
        run_config["checkpoint_path"] = str(checkpoint)
        run_config["log_path"] = str(log_path)
        print(f"\nStarting {tag}: {run_config}", flush=True)
        if algorithm == "dqn":
            train_dqn(DQNConfig(**run_config))
        else:
            train_policy_gradient(type(config)(**run_config))
        policy = load_agent(checkpoint, algorithm)
        episodes = [_run_episode(policy, 9000 + episode) for episode in range(eval_episodes)]
        mean_reward = float(np.mean([episode["episode_reward"] for episode in episodes]))
        mean_success = float(np.mean([episode["successful_referral_rate"] for episode in episodes]))
        mean_wait = float(np.mean([episode["average_waiting_time_steps"] for episode in episodes]))
        row = {
            "algorithm": algorithm, "config_id": tag, "steps": steps,
            "validation_episodes": eval_episodes, "mean_reward": mean_reward,
            "std_reward": float(np.std([episode["episode_reward"] for episode in episodes], ddof=1)) if eval_episodes > 1 else 0.0,
            "mean_success_rate": mean_success, "mean_wait_steps": mean_wait,
            "checkpoint": str(checkpoint), "config_json": json.dumps(run_config, sort_keys=True),
        }
        results.append(row)
        if algorithm not in best_scores or mean_reward > best_scores[algorithm]:
            best_scores[algorithm] = mean_reward
            best_checkpoints[algorithm] = checkpoint
        with results_file.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        progress_file.write_text(json.dumps({
            "completed": len(results), "total": len(experiments),
            "best_checkpoints": {key: str(value) for key, value in best_checkpoints.items()},
        }, indent=2), encoding="utf-8")
        print(f"Finished {tag}: reward={mean_reward:.2f} success={mean_success:.1%} wait={mean_wait:.2f}", flush=True)

    from training.scenario_evaluation import evaluate_scenarios
    checkpoint_paths = {name: str(path) for name, path in best_checkpoints.items()}
    evaluate_scenarios(
        episodes=max(eval_episodes, 10) if not smoke else eval_episodes,
        seed=12000,
        checkpoints=checkpoint_paths,
        output_dir=output / "best_policy_scenarios",
    )
    from training.reporting import create_report
    create_report(
        output / "best_policy_scenarios" / "scenario_summary.csv",
        output / "report",
    )
    print("Best-per-algorithm scenario evaluation complete.", flush=True)
    print(f"All results saved under {output}", flush=True)


if __name__ == "__main__":
    main()
