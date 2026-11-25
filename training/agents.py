"""Load trained checkpoints as evaluation-time action policies."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_agent(path: str | Path, algorithm: str):
    """Return a callable policy ``(obs, mask, rng) -> action`` for a checkpoint."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install training dependencies with `uv sync --extra train`.") from exc

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    hidden_size = int(checkpoint.get("config", {}).get("hidden_size", 128))
    observation_size = int(checkpoint["observation_size"])
    action_count = int(checkpoint["action_count"])

    if algorithm == "dqn":
        model = torch.nn.Sequential(
            torch.nn.Linear(observation_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, action_count),
        )
        # Match the named Sequential modules in DQN's QNetwork.layers.
        model.load_state_dict({key.removeprefix("layers."): value
                               for key, value in checkpoint["model_state_dict"].items()})
        model.eval()

        def policy(obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
            with torch.no_grad():
                q_values = model(torch.as_tensor(obs, dtype=torch.float32))
            q_values[~torch.as_tensor(mask, dtype=torch.bool)] = -torch.inf
            return int(q_values.argmax().item())

        return policy

    if algorithm not in {"reinforce", "ppo", "a2c"}:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    actor = torch.nn.Sequential(
        torch.nn.Linear(observation_size, hidden_size),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden_size, hidden_size),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden_size, action_count),
    )
    class ActorCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = actor
            self.critic = torch.nn.Sequential(
                torch.nn.Linear(observation_size, hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, 1),
            )
    model = ActorCritic()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    def policy(obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
        with torch.no_grad():
            logits = model.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        logits[~mask.astype(bool)] = -np.inf
        logits -= np.max(logits)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        return int(rng.choice(action_count, p=probabilities))

    return policy
