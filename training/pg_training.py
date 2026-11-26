"""Masked REINFORCE, PPO, and A2C trainers using TorchRL distributions."""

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
class PGConfig:
    algorithm: str = "ppo"
    total_steps: int = 100_000
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    update_epochs: int = 4
    hidden_size: int = 128
    normalize_returns: bool = True
    seed: int = 7
    checkpoint_path: str = "models/pg/ppo.pt"
    log_path: str = "logs/pg_training.csv"


def train_policy_gradient(config: PGConfig = PGConfig()) -> Path:
    """Train one masked policy-gradient algorithm and persist weights and logs."""
    if config.algorithm not in {"reinforce", "ppo", "a2c"}:
        raise ValueError("algorithm must be one of: reinforce, ppo, a2c")
    if config.total_steps < 1 or config.update_epochs < 1:
        raise ValueError("total_steps and update_epochs must be positive")
    if not 0.0 <= config.gamma <= 1.0 or not 0.0 <= config.gae_lambda <= 1.0:
        raise ValueError("gamma and gae_lambda must be between 0 and 1")

    try:
        import torch
        if os.getenv("MATERNROUTE_FORCE_TORCH_FALLBACK") == "1":
            raise ImportError("PyTorch fallback requested")
        from torchrl.modules import MaskedCategorical
    except ImportError:
        import torch

        class MaskedCategorical:
            """PyTorch fallback matching the small MaskedCategorical interface."""

            def __init__(self, *, logits, mask):
                self.distribution = torch.distributions.Categorical(
                    logits=logits.masked_fill(~mask.bool(), -torch.inf)
                )

            def sample(self):
                return self.distribution.sample()

            def log_prob(self, action):
                return self.distribution.log_prob(action)

            def entropy(self):
                return self.distribution.entropy()

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = MaternRouteEnv()
    observation_size = env.observation_space.shape[0]
    action_count = env.action_space.n

    class ActorCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = torch.nn.Sequential(
                torch.nn.Linear(observation_size, config.hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(config.hidden_size, config.hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(config.hidden_size, action_count),
            )
            self.critic = torch.nn.Sequential(
                torch.nn.Linear(observation_size, config.hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(config.hidden_size, config.hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(config.hidden_size, 1),
            )

        def distribution(self, observations, masks):
            return MaskedCategorical(logits=self.actor(observations), mask=masks.bool())

        def value(self, observations):
            return self.critic(observations).squeeze(-1)

    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    obs, info = env.reset(seed=config.seed)
    global_step = 0
    rollout_index = 0
    rows: list[dict[str, float | int | str]] = []
    rollout_losses: list[float] = []
    rollout_reward = 0.0

    while global_step < config.total_steps:
        observations: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        actions: list[int] = []
        rewards: list[float] = []
        dones: list[float] = []
        old_log_probs: list[float] = []
        values: list[float] = []
        behavior_entropies: list[float] = []
        done = False

        while global_step < config.total_steps and not done:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            mask_tensor = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=device).unsqueeze(0)
            with torch.no_grad():
                distribution = model.distribution(obs_tensor, mask_tensor)
                action_tensor = distribution.sample()
                log_prob = distribution.log_prob(action_tensor)
                entropy = distribution.entropy()
                value = model.value(obs_tensor)
            action = int(action_tensor.item())
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            done = terminated or truncated
            observations.append(obs.copy())
            masks.append(info["action_mask"].copy())
            actions.append(action)
            rewards.append(float(reward))
            dones.append(float(done))
            old_log_probs.append(float(log_prob.item()))
            behavior_entropies.append(float(entropy.item()))
            values.append(float(value.item()))
            rollout_reward += reward
            global_step += 1
            obs, info = next_obs, next_info

        next_value = 0.0
        if not done:
            with torch.no_grad():
                next_value = float(model.value(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)).item())

        reward_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        value_tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
        done_tensor = torch.as_tensor(dones, dtype=torch.float32, device=device)
        advantages = torch.zeros_like(reward_tensor)
        gae = torch.tensor(0.0, device=device)
        for t in reversed(range(len(rewards))):
            following_value = torch.tensor(next_value, device=device) if t == len(rewards) - 1 else value_tensor[t + 1]
            nonterminal = 1.0 - done_tensor[t]
            delta = reward_tensor[t] + config.gamma * following_value * nonterminal - value_tensor[t]
            gae = delta + config.gamma * config.gae_lambda * nonterminal * gae
            advantages[t] = gae
        returns = advantages + value_tensor
        if config.algorithm == "reinforce":
            # REINFORCE uses complete discounted returns; bootstrap only applies to a step-limited partial rollout.
            returns = torch.zeros_like(reward_tensor)
            running = torch.tensor(next_value, device=device)
            for t in reversed(range(len(rewards))):
                running = reward_tensor[t] + config.gamma * running * (1.0 - done_tensor[t])
                returns[t] = running
            advantages = returns
            if config.normalize_returns and len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        obs_batch = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=device)
        mask_batch = torch.as_tensor(np.asarray(masks), dtype=torch.bool, device=device)
        action_batch = torch.as_tensor(actions, dtype=torch.int64, device=device)
        old_log_prob_batch = torch.as_tensor(old_log_probs, dtype=torch.float32, device=device)
        old_value_batch = value_tensor
        actor_advantages = advantages.detach()
        for _ in range(config.update_epochs if config.algorithm == "ppo" else 1):
            distribution = model.distribution(obs_batch, mask_batch)
            new_log_probs = distribution.log_prob(action_batch)
            entropy = distribution.entropy().mean()
            predicted_values = model.value(obs_batch)
            if config.algorithm == "reinforce":
                policy_loss = -(new_log_probs * actor_advantages).mean()
                value_loss = torch.zeros((), device=device)
            elif config.algorithm == "a2c":
                policy_loss = -(new_log_probs * actor_advantages).mean()
                value_loss = torch.nn.functional.smooth_l1_loss(predicted_values, returns.detach())
            else:
                ratio = (new_log_probs - old_log_prob_batch).exp()
                unclipped = ratio * actor_advantages
                clipped = ratio.clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon) * actor_advantages
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = torch.nn.functional.mse_loss(predicted_values, returns.detach())
            loss = policy_loss + config.value_coefficient * value_loss - config.entropy_coefficient * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            rollout_losses.append(float(loss.item()))

        rollout_index += 1
        rows.append({
            "rollout": rollout_index,
            "step": global_step,
            "algorithm": config.algorithm,
            "rollout_reward": rollout_reward,
            "mean_loss": float(np.mean(rollout_losses)),
            "mean_policy_entropy": float(np.mean(behavior_entropies)),
            "rollout_length": len(rewards),
        })
        rollout_reward = 0.0
        rollout_losses.clear()
        if done and global_step < config.total_steps:
            obs, info = env.reset(seed=config.seed + rollout_index)

    checkpoint = Path(config.checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "algorithm": config.algorithm,
        "model_state_dict": model.state_dict(),
        "observation_size": observation_size,
        "action_count": action_count,
        "config": asdict(config),
    }, checkpoint)
    log_path = Path(config.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    env.close()
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a masked REINFORCE, PPO, or A2C agent")
    parser.add_argument("algorithm", choices=("reinforce", "ppo", "a2c"))
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--log", default="logs/pg_training.csv")
    args = parser.parse_args()
    checkpoint = args.checkpoint or f"models/pg/{args.algorithm}.pt"
    result = train_policy_gradient(PGConfig(algorithm=args.algorithm, total_steps=args.steps,
                                             seed=args.seed, checkpoint_path=checkpoint,
                                             log_path=args.log))
    print(f"Saved {args.algorithm} checkpoint: {result}")


if __name__ == "__main__":
    main()
