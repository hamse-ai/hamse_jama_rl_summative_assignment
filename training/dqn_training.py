"""Masked DQN trainer backed by a TorchRL replay buffer."""

from __future__ import annotations

import argparse
import csv
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from environment.custom_env import MaternRouteEnv


@dataclass(frozen=True)
class DQNConfig:
    total_steps: int = 100_000
    replay_capacity: int = 50_000
    batch_size: int = 128
    learning_rate: float = 1e-3
    gamma: float = 0.99
    learning_starts: int = 1_000
    train_frequency: int = 1
    target_update_frequency: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 30_000
    hidden_size: int = 128
    seed: int = 7
    checkpoint_path: str = "models/dqn/best.pt"
    log_path: str = "logs/dqn_training.csv"


def train_dqn(config: DQNConfig = DQNConfig()) -> Path:
    """Train a masked DQN and save a loadable checkpoint and episode log."""
    try:
        import torch
        if os.getenv("MATERNROUTE_FORCE_TORCH_FALLBACK") == "1":
            raise ImportError("PyTorch fallback requested")
        from tensordict import TensorDict
        from torchrl.data import LazyTensorStorage, ReplayBuffer
        torchrl_available = True
    except ImportError:
        import torch
        torchrl_available = False

    if min(config.total_steps, config.replay_capacity, config.batch_size, config.target_update_frequency) < 1:
        raise ValueError("Step, capacity, batch, and target-update settings must be positive")
    if not 0 <= config.epsilon_end <= config.epsilon_start <= 1:
        raise ValueError("Epsilon values must satisfy 0 <= end <= start <= 1")

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = MaternRouteEnv()
    obs_size, action_count = env.observation_space.shape[0], env.action_space.n

    class QNetwork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.Sequential(
                torch.nn.Linear(obs_size, config.hidden_size),
                torch.nn.ReLU(),
                torch.nn.Linear(config.hidden_size, config.hidden_size),
                torch.nn.ReLU(),
                torch.nn.Linear(config.hidden_size, action_count),
            )

        def forward(self, observations):
            return self.layers(observations)

    online = QNetwork().to(device)
    target = QNetwork().to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=config.learning_rate)
    if torchrl_available:
        replay = ReplayBuffer(
            storage=LazyTensorStorage(max_size=config.replay_capacity),
            batch_size=config.batch_size,
        )
        fallback_replay = None
    else:
        # Keep Kaggle runs working in offline kernels without TorchRL wheels.
        replay = None
        fallback_replay: list[dict[str, torch.Tensor]] = []

    obs, info = env.reset(seed=config.seed)
    episode_reward = 0.0
    episode_index = 0
    episode_losses: list[float] = []
    log_rows: list[dict[str, float | int]] = []
    loss_fn = torch.nn.SmoothL1Loss()

    for step in range(1, config.total_steps + 1):
        fraction = min(step / max(config.epsilon_decay_steps, 1), 1.0)
        epsilon = config.epsilon_start + fraction * (config.epsilon_end - config.epsilon_start)
        valid_actions = np.flatnonzero(info["action_mask"])
        if rng.random() < epsilon:
            action = int(rng.choice(valid_actions))
        else:
            with torch.no_grad():
                q_values = online(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[0]
                mask = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=device)
                q_values = q_values.masked_fill(~mask, -torch.inf)
                action = int(q_values.argmax().item())

        next_obs, reward, terminated, truncated, next_info = env.step(action)
        done = terminated or truncated
        transition_fields = {
            "obs": torch.as_tensor(obs, dtype=torch.float32),
            "mask": torch.as_tensor(info["action_mask"], dtype=torch.bool),
            "action": torch.tensor(action, dtype=torch.int64),
            "reward": torch.tensor(reward, dtype=torch.float32),
            "next_obs": torch.as_tensor(next_obs, dtype=torch.float32),
            "next_mask": torch.as_tensor(next_info["action_mask"], dtype=torch.bool),
            "done": torch.tensor(done, dtype=torch.float32),
        }
        if torchrl_available:
            replay.add(TensorDict(transition_fields, batch_size=[]))
            replay_size = len(replay)
        else:
            fallback_replay.append(transition_fields)
            if len(fallback_replay) > config.replay_capacity:
                fallback_replay.pop(0)
            replay_size = len(fallback_replay)
        obs, info = next_obs, next_info
        episode_reward += reward

        if replay_size >= max(config.learning_starts, config.batch_size) and step % config.train_frequency == 0:
            if torchrl_available:
                batch = replay.sample().to(device)
            else:
                sampled = rng.choice(replay_size, size=config.batch_size, replace=False)
                batch = {
                    key: torch.stack([fallback_replay[int(i)][key] for i in sampled]).to(device)
                    for key in transition_fields
                }
            q_values = online(batch["obs"]).gather(1, batch["action"].unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_q_values = target(batch["next_obs"])
                next_q_values = next_q_values.masked_fill(~batch["next_mask"], -torch.inf)
                next_values = next_q_values.max(dim=1).values
                targets = batch["reward"] + config.gamma * (1.0 - batch["done"]) * next_values
            loss = loss_fn(q_values, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), max_norm=10.0)
            optimizer.step()
            episode_losses.append(float(loss.item()))

        if step % config.target_update_frequency == 0:
            target.load_state_dict(online.state_dict())

        if done:
            episode_index += 1
            log_rows.append({
                "episode": episode_index,
                "step": step,
                "episode_reward": episode_reward,
                "mean_loss": float(np.mean(episode_losses)) if episode_losses else 0.0,
                "epsilon": epsilon,
                "completed_referrals": next_info["completed_referrals"],
                "unresolved_referrals": next_info["unresolved_referrals"],
            })
            obs, info = env.reset(seed=config.seed + episode_index)
            episode_reward = 0.0
            episode_losses.clear()

    checkpoint = Path(config.checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "algorithm": "dqn",
        "model_state_dict": online.state_dict(),
        "observation_size": obs_size,
        "action_count": action_count,
        "config": asdict(config),
    }, checkpoint)
    log_path = Path(config.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(log_rows[0]) if log_rows else [
            "episode", "step", "episode_reward", "mean_loss", "epsilon", "completed_referrals", "unresolved_referrals"
        ])
        writer.writeheader()
        writer.writerows(log_rows)
    env.close()
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a masked DQN referral policy")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint", default="models/dqn/best.pt")
    parser.add_argument("--log", default="logs/dqn_training.csv")
    args = parser.parse_args()
    checkpoint = train_dqn(DQNConfig(total_steps=args.steps, seed=args.seed,
                                     checkpoint_path=args.checkpoint, log_path=args.log))
    print(f"Saved DQN checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
