"""Simple masked policies used as reference points for learned agents."""

from __future__ import annotations

import numpy as np

from environment.custom_env import MaternRouteEnv


def random_valid_action(action_mask: np.ndarray, rng: np.random.Generator) -> int:
    """Choose uniformly from the currently valid actions, including wait."""
    valid = np.flatnonzero(action_mask)
    return int(rng.choice(valid))


def _valid_allocations(action_mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    allocations = []
    for action in np.flatnonzero(action_mask):
        if action == 0:
            continue
        patient, hospital, ambulance = MaternRouteEnv._decode_action(int(action))
        allocations.append((int(action), patient, hospital, ambulance))
    return allocations


def _travel_time(observation: np.ndarray | None, hospital: int) -> float:
    if observation is None:
        return float(MaternRouteEnv.HOSPITAL_TRAVEL_STEPS[hospital])
    return float(observation[48 + hospital * 7 + 6])


def fifo_action(action_mask: np.ndarray, observation: np.ndarray | None = None) -> int:
    """Dispatch the lowest-index waiting slot using the nearest valid hospital."""
    allocations = _valid_allocations(action_mask)
    if not allocations:
        return 0
    allocations.sort(key=lambda item: (item[1], _travel_time(observation, item[2]), item[3]))
    return allocations[0][0]


def urgency_first_action(action_mask: np.ndarray, observation: np.ndarray) -> int:
    """Prioritize highest observed urgency, breaking ties by waiting time."""
    allocations = _valid_allocations(action_mask)
    if not allocations:
        return 0
    # Four patient records contain urgency and normalized waiting time at offsets 3 and 4.
    def key(item: tuple[int, int, int, int]) -> tuple[float, float, int, int, int]:
        _, patient, hospital, ambulance = item
        base = patient * 12
        return (
            -float(observation[base + 3]),
            -float(observation[base + 4]),
            _travel_time(observation, hospital),
            patient,
            ambulance,
        )

    return min(allocations, key=key)[0]


def nearest_compatible_action(action_mask: np.ndarray, observation: np.ndarray | None = None) -> int:
    """Choose the shortest-travel valid allocation, then the oldest slot."""
    allocations = _valid_allocations(action_mask)
    if not allocations:
        return 0
    return min(
        allocations,
        key=lambda item: (_travel_time(observation, item[2]), item[1], item[3]),
    )[0]
