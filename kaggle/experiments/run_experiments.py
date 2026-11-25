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

# Kaggle script kernels execute a single file; bootstrap the bundled packages.
import base64 as _base64
import sys as _sys
import zipfile as _zipfile
import os as _os
from pathlib import Path as _Path

if not (_Path(__file__).resolve().parent / "training").is_dir():
    _bundle_root = _Path(_os.getenv("MATERNROUTE_BUNDLE_ROOT", "/kaggle/working/maternroute_source"))
    _bundle_root.mkdir(parents=True, exist_ok=True)
    _encoded_source = (
    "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"
)
    (_bundle_root / "source.zip").write_bytes(_base64.b64decode(_encoded_source))
    with _zipfile.ZipFile(_bundle_root / "source.zip") as _archive:
        _archive.extractall(_bundle_root)
    _sys.path.insert(0, str(_bundle_root))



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

    dqn_values = [
        (1e-4, .95, 64, 250), (3e-4, .95, 64, 500), (1e-3, .95, 128, 500),
        (3e-4, .99, 128, 1000), (1e-4, .99, 128, 1000), (1e-3, .99, 64, 500),
        (3e-4, .98, 256, 1000), (1e-4, .98, 64, 250), (1e-3, .97, 256, 500),
        (3e-4, .97, 128, 250),
    ]
    dqn_configs = [
        DQNConfig(total_steps=steps, learning_rate=lr, gamma=gamma, batch_size=batch,
                  replay_capacity=20_000, learning_starts=max(256, batch),
                  target_update_frequency=target, epsilon_decay_steps=max(steps // 2, 1),
                  seed=700 + i)
        for i, (lr, gamma, batch, target) in enumerate(dqn_values)
    ]
    pg_configs = {}
    for algorithm in ("reinforce", "ppo", "a2c"):
        values = [
            (1e-4, .95, .001, 64, 2), (3e-4, .95, .005, 128, 4),
            (1e-3, .95, .01, 128, 4), (3e-4, .99, .001, 256, 2),
            (1e-4, .99, .005, 128, 4), (1e-3, .99, .01, 64, 2),
            (3e-4, .98, .02, 128, 8), (1e-4, .98, .01, 64, 4),
            (1e-3, .97, .005, 256, 4), (3e-4, .97, .001, 64, 8),
        ]
        pg_configs[algorithm] = [
            PGConfig(algorithm=algorithm, total_steps=steps, learning_rate=lr, gamma=gamma,
                     gae_lambda=gae, entropy_coefficient=entropy, hidden_size=hidden,
                     update_epochs=epochs, seed=1700 + i)
            for i, (lr, gamma, entropy, hidden, epochs) in enumerate(values)
            for gae in [(.90, .95, .97)[i % 3]]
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
