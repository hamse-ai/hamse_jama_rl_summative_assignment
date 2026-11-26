"""Gymnasium environment for synthetic maternal referral coordination."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class EnvironmentConfig:
    timestep_minutes: int = 15
    episode_steps: int = 96
    patient_slots: int = 4
    hospital_capacities: tuple[int, int, int] = (3, 4, 5)
    ambulance_count: int = 2
    arrival_probability: float = 0.22
    overflow_limit: int = 32
    max_wait_steps: int = 96
    mean_stay_steps: int = 20
    hospital_travel_steps: tuple[int, int, int] = (4, 6, 8)
    ambulance_outage: tuple[int, int, int] | None = None  # ambulance index, start step, end step
    hospital_capacity_outage: tuple[int, int, int, int] | None = None  # hospital, reduction, start, end


class MaternRouteEnv(gym.Env[np.ndarray, int]):
    """A logistics-only referral environment with a fixed, masked action space.

    Observation layout: 48 patient values, 21 hospital values, 4 ambulance
    values, and 7 global values. ``info['action_mask']`` is a 25-element bool
    array; action zero means wait.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    # Requirement bits correspond to surgery, transfusion, and critical care.
    HOSPITAL_SERVICES = np.asarray(
        [[1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=np.int8
    )
    HOSPITAL_TRAVEL_STEPS = np.asarray([4, 6, 8], dtype=np.int32)

    def __init__(self, config: EnvironmentConfig | None = None, render_mode: str | None = None):
        super().__init__()
        self.config = config or EnvironmentConfig()
        if self.config.patient_slots != 4 or len(self.config.hospital_capacities) != 3:
            raise ValueError("The current observation/action layout requires 4 patient slots and 3 hospitals")
        if self.config.ambulance_count != 2:
            raise ValueError("The current action layout requires exactly 2 ambulances")
        if any(capacity < 1 for capacity in self.config.hospital_capacities):
            raise ValueError("Hospital capacities must all be positive")
        if self.config.episode_steps < 1 or self.config.max_wait_steps < 1 or self.config.mean_stay_steps < 1:
            raise ValueError("Episode, waiting, and stay durations must all be positive")
        if self.config.overflow_limit < 1:
            raise ValueError("Overflow limit must be positive")
        if not 0.0 <= self.config.arrival_probability <= 1.0:
            raise ValueError("Arrival probability must be between 0 and 1")
        if len(self.config.hospital_travel_steps) != 3 or any(t < 1 for t in self.config.hospital_travel_steps):
            raise ValueError("Exactly 3 positive hospital travel times are required")
        if self.config.ambulance_outage is not None:
            ambulance, start, end = self.config.ambulance_outage
            if ambulance not in range(2) or start < 0 or end <= start:
                raise ValueError("Ambulance outage must be (valid index, non-negative start, end > start)")
        if self.config.hospital_capacity_outage is not None:
            hospital, reduction, start, end = self.config.hospital_capacity_outage
            if hospital not in range(3) or reduction < 1 or start < 0 or end <= start:
                raise ValueError("Hospital capacity outage values are invalid")
        if render_mode not in (None, "ansi"):
            raise ValueError(f"Unsupported render mode: {render_mode}")
        self.render_mode = render_mode
        self.observation_space = spaces.Box(0.0, 1.0, shape=(80,), dtype=np.float32)
        self.action_space = spaces.Discrete(25)
        self._step = 0
        self._patients: list[dict | None] = [None] * 4
        self._overflow: list[dict] = []
        self._ambulances: list[dict] = []
        self._occupied = np.zeros(3, dtype=np.int32)
        self._reserved = np.zeros(3, dtype=np.int32)
        self._generated = 0
        self._completed = 0
        self._unresolved = 0
        self._hospital_stays: list[list[int]] = []
        self._metrics: dict[str, float] = {}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        seed_sequence = np.random.SeedSequence(seed)
        demand_seed, travel_seed, stay_seed = seed_sequence.spawn(3)
        self._demand_rng = np.random.default_rng(demand_seed)
        self._travel_rng = np.random.default_rng(travel_seed)
        self._stay_rng = np.random.default_rng(stay_seed)
        self._step = 0
        self._patients = [None] * self.config.patient_slots
        self._overflow = []
        self._ambulances = [{"available": True, "return_in": 0, "phase": "idle",
                             "hospital": -1, "route_elapsed": 0, "route_duration": 0} for _ in range(2)]
        self._occupied = np.zeros(3, dtype=np.int32)
        self._reserved = np.zeros(3, dtype=np.int32)
        self._generated = self._completed = self._unresolved = 0
        self._hospital_stays = []
        self._metrics = {
            "waiting_time_sum": 0.0,
            "waiting_referrals": 0.0,
            "high_urgency_wait_sum": 0.0,
            "high_urgency_referrals": 0.0,
            "travel_time_sum": 0.0,
            "ambulance_busy_steps": 0.0,
            "occupied_bed_steps": 0.0,
            "invalid_actions": 0.0,
            "capacity_violations": 0.0,
            "compatibility_violations": 0.0,
            "dropped_referrals": 0.0,
        }
        # Start with a referral so that the initial observation has meaningful choices.
        self._add_patient()
        obs = self._observation()
        return obs, self._info()

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Action must be an integer in [0, 24], got {action!r}")
        mask = self._action_mask()
        reward = 0.0
        dispatched = False
        if not mask[int(action)]:
            reward -= 1.0
            self._metrics["invalid_actions"] += 1
        elif action != 0:
            patient_index, hospital_index, ambulance_index = self._decode_action(int(action))
            patient = self._patients[patient_index]
            assert patient is not None
            self._record_wait(patient)
            base_travel = self.config.hospital_travel_steps[hospital_index]
            travel = max(1, int(base_travel * self._travel_rng.uniform(0.8, 1.2)))
            patient.update(status="transit", hospital=hospital_index, ambulance=ambulance_index,
                           travel=travel, travel_duration=travel)
            self._reserved[hospital_index] += 1
            self._ambulances[ambulance_index].update(
                available=False, return_in=2 * travel, phase="outbound", hospital=hospital_index,
                route_elapsed=0, route_duration=travel,
            )
            reward += 1.0
            dispatched = True

        # Advance one 15-minute interval.
        self._step += 1
        self._last_arrival_reward = 0.0
        reward -= 0.05 * sum(p["urgency"] for p in self._patients if p and p["status"] == "waiting")
        reward -= 0.05 * sum(p["urgency"] for p in self._overflow)
        reward -= 0.02 * sum(p is not None and p["status"] == "transit" for p in self._patients)
        self._advance_stays()
        self._advance_transfers()
        reward += self._last_arrival_reward
        self._advance_ambulances()
        self._promote_overflow()
        if self._step < self.config.episode_steps and self._demand_rng.random() < self.config.arrival_probability:
            self._add_patient()

        terminated = False
        truncated = self._step >= self.config.episode_steps
        if truncated:
            unresolved = [p for p in self._patients if p is not None] + self._overflow
            for patient in unresolved:
                if patient["status"] == "waiting":
                    self._record_wait(patient)
            self._unresolved += len(unresolved)
            reward -= 4.0 * sum(p["urgency"] for p in unresolved)
        self._metrics["ambulance_busy_steps"] += sum(not a["available"] for a in self._ambulances)
        self._metrics["occupied_bed_steps"] += float(self._occupied.sum())
        obs = self._observation()
        info = self._info()
        info["dispatched"] = dispatched
        return obs, float(reward), terminated, truncated, info

    def render(self):
        waiting = sum(p is not None and p["status"] == "waiting" for p in self._patients)
        state = f"step={self._step}/{self.config.episode_steps} waiting={waiting} overflow={len(self._overflow)} completed={self._completed}"
        return state if self.render_mode == "ansi" else None

    def snapshot(self) -> dict:
        """Return a JSON-friendly view of patients, facilities, and transport."""
        patients = []
        for slot, patient in enumerate(self._patients):
            if patient is not None:
                patients.append({
                    "id": patient["id"], "slot": slot, "status": patient["status"],
                    "urgency": patient["urgency"], "wait": patient["wait"],
                    "requirements": patient["requirements"].astype(int).tolist(),
                    "hospital": patient["hospital"], "ambulance": patient["ambulance"],
                    "travel_remaining": patient["travel"],
                })
        for index, patient in enumerate(self._overflow):
            patients.append({
                "id": patient["id"], "slot": None, "status": "overflow",
                "urgency": patient["urgency"], "wait": patient["wait"],
                "requirements": patient["requirements"].astype(int).tolist(),
                "hospital": -1, "ambulance": -1, "travel_remaining": 0,
            })
        hospitals = []
        for index, capacity in enumerate(self.config.hospital_capacities):
            hospitals.append({
                "id": index, "capacity": capacity, "effective_capacity": self._hospital_capacity(index),
                "occupied": int(self._occupied[index]), "reserved": int(self._reserved[index]),
                "services": self.HOSPITAL_SERVICES[index].astype(int).tolist(),
                "travel_steps": self.config.hospital_travel_steps[index],
            })
        return {
            "step": self._step, "episode_steps": self.config.episode_steps,
            "patients": patients, "hospitals": hospitals,
            "ambulances": [dict(item, available=self._ambulance_is_available(i))
                           for i, item in enumerate(self._ambulances)],
            "metrics": self._episode_metrics(),
            "generated": self._generated, "completed": self._completed,
            "unresolved": self._unresolved,
        }

    @staticmethod
    def _decode_action(action: int) -> tuple[int, int, int]:
        index = action - 1
        patient = index // 6
        hospital = (index % 6) // 2
        ambulance = index % 2
        return patient, hospital, ambulance

    def _action_mask(self) -> np.ndarray:
        mask = np.zeros(25, dtype=np.int8)
        mask[0] = 1
        for action in range(1, 25):
            p_idx, h_idx, a_idx = self._decode_action(action)
            patient = self._patients[p_idx]
            if patient is None or patient["status"] != "waiting" or not self._ambulance_is_available(a_idx):
                continue
            has_services = np.all(self.HOSPITAL_SERVICES[h_idx] >= patient["requirements"])
            has_capacity = self._occupied[h_idx] + self._reserved[h_idx] < self._hospital_capacity(h_idx)
            max_travel = int(self.config.hospital_travel_steps[h_idx] * 1.2)
            arrives_in_horizon = self._step + max_travel <= self.config.episode_steps
            mask[action] = int(has_services and has_capacity and arrives_in_horizon)
        return mask

    def _ambulance_is_available(self, ambulance_index: int) -> bool:
        if not self._ambulances[ambulance_index]["available"]:
            return False
        outage = self.config.ambulance_outage
        if outage is not None:
            index, start, end = outage
            if ambulance_index == index and start <= self._step < end:
                return False
        return True

    def _hospital_capacity(self, hospital_index: int) -> int:
        capacity = self.config.hospital_capacities[hospital_index]
        outage = self.config.hospital_capacity_outage
        if outage is not None:
            index, reduction, start, end = outage
            if hospital_index == index and start <= self._step < end:
                capacity = max(0, capacity - reduction)
        return capacity

    def _observation(self) -> np.ndarray:
        values: list[float] = []
        urgency_scale = 3.0
        for patient in self._patients:
            if patient is None:
                values.extend([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
                continue
            status = patient["status"]
            values.extend([
                0,
                float(status == "waiting"),
                float(status == "transit"),
                patient["urgency"] / urgency_scale,
                min(patient["wait"] / self.config.max_wait_steps, 1),
                *patient["requirements"].astype(float).tolist(),
                min(patient["travel"] / self.config.episode_steps, 1),
                *[float(patient["hospital"] == i) for i in range(3)],
            ])
        for i in range(3):
            cap = self.config.hospital_capacities[i]
            available_capacity = self._hospital_capacity(i)
            values.extend([
                max(0, available_capacity - self._occupied[i] - self._reserved[i]) / cap,
                self._occupied[i] / cap,
                self._reserved[i] / cap,
                *self.HOSPITAL_SERVICES[i].astype(float).tolist(),
                self.config.hospital_travel_steps[i] / self.config.episode_steps,
            ])
        for i, ambulance in enumerate(self._ambulances):
            values.extend([float(self._ambulance_is_available(i)), min(ambulance["return_in"] / self.config.episode_steps, 1)])
        waiting = [p for p in self._patients if p and p["status"] == "waiting"]
        values.extend([
            max(0, self.config.episode_steps - self._step) / self.config.episode_steps,
            len(waiting) / self.config.patient_slots,
            min(len(self._overflow) / self.config.overflow_limit, 1),
            min(max((p["wait"] for p in self._overflow), default=0) / self.config.max_wait_steps, 1),
            max((p["urgency"] for p in self._overflow), default=0) / urgency_scale,
            min(self._generated / (self.config.episode_steps + self.config.overflow_limit), 1),
            min(self._completed / (self.config.episode_steps + self.config.overflow_limit), 1),
        ])
        return np.asarray(values, dtype=np.float32)

    def _info(self) -> dict:
        return {
            "action_mask": self._action_mask(),
            "step": self._step,
            "waiting_patients": sum(p is not None and p["status"] == "waiting" for p in self._patients),
            "overflow_size": len(self._overflow),
            "completed_referrals": self._completed,
            "unresolved_referrals": self._unresolved,
            "occupied_beds": self._occupied.copy(),
            "reserved_beds": self._reserved.copy(),
            "episode_metrics": self._episode_metrics(),
        }

    def _record_wait(self, patient: dict) -> None:
        self._metrics["waiting_time_sum"] += patient["wait"]
        self._metrics["waiting_referrals"] += 1
        if patient["urgency"] == 3:
            self._metrics["high_urgency_wait_sum"] += patient["wait"]
            self._metrics["high_urgency_referrals"] += 1

    def _episode_metrics(self) -> dict[str, float]:
        steps = max(self._step, 1)
        total_capacity = sum(self.config.hospital_capacities)
        generated = max(self._generated, 1)
        return {
            "average_waiting_time_steps": self._metrics["waiting_time_sum"] / max(self._metrics["waiting_referrals"], 1),
            "high_urgency_waiting_time_steps": self._metrics["high_urgency_wait_sum"] / max(self._metrics["high_urgency_referrals"], 1),
            "successful_referral_rate": self._completed / generated,
            "average_travel_time_steps": self._metrics["travel_time_sum"] / max(self._completed, 1),
            "ambulance_utilization": self._metrics["ambulance_busy_steps"] / (self.config.ambulance_count * steps),
            "hospital_bed_utilization": self._metrics["occupied_bed_steps"] / (total_capacity * steps),
            "capacity_violations": self._metrics["capacity_violations"],
            "compatibility_violations": self._metrics["compatibility_violations"],
            "invalid_actions": self._metrics["invalid_actions"],
            "dropped_referrals": self._metrics["dropped_referrals"],
        }

    def _add_patient(self) -> None:
        urgency = int(self._demand_rng.choice([1, 2, 3], p=[0.5, 0.3, 0.2]))
        needs = self._demand_rng.choice(3, size=int(self._demand_rng.choice([1, 2])), replace=False)
        patient = {"id": self._generated, "status": "waiting", "urgency": urgency, "wait": 0,
                   "requirements": np.eye(3, dtype=np.int8)[needs].max(axis=0),
                   "travel": 0, "hospital": -1, "ambulance": -1, "stay": 0}
        self._generated += 1
        try:
            slot = self._patients.index(None)
        except ValueError:
            if len(self._overflow) < self.config.overflow_limit:
                self._overflow.append(patient)
            else:
                self._metrics["dropped_referrals"] += 1
        else:
            self._patients[slot] = patient

    def _advance_transfers(self) -> None:
        for i, patient in enumerate(self._patients):
            if patient and patient["status"] == "transit":
                patient["travel"] -= 1
                if patient["travel"] <= 0:
                    h = patient["hospital"]
                    ambulance_index = patient["ambulance"]
                    self._reserved[h] -= 1
                    self._occupied[h] += 1
                    patient.update(status="delivered", stay=max(1, int(self._stay_rng.exponential(self.config.mean_stay_steps))))
                    self._completed += 1
                    # The active slot represents a patient awaiting transport; delivered patients leave it.
                    self._patients[i] = None
                    self._hospital_stays.append([h, patient["stay"]])
                    self._metrics["travel_time_sum"] += patient["travel_duration"]
                    self._ambulances[ambulance_index].update(phase="return", route_elapsed=0)
                    self._last_arrival_reward += 8.0

    def _advance_ambulances(self) -> None:
        for ambulance in self._ambulances:
            if not ambulance["available"]:
                ambulance["return_in"] -= 1
                ambulance["route_elapsed"] += 1
                if ambulance["return_in"] <= 0:
                    ambulance.update(available=True, return_in=0, phase="idle", hospital=-1,
                                     route_elapsed=0, route_duration=0)

    def _advance_stays(self) -> None:
        remaining = []
        for hospital, steps in self._hospital_stays:
            steps -= 1
            if steps <= 0:
                self._occupied[hospital] -= 1
            else:
                remaining.append([hospital, steps])
        self._hospital_stays = remaining

    def _promote_overflow(self) -> None:
        for slot in range(4):
            if self._patients[slot] is None and self._overflow:
                self._patients[slot] = self._overflow.pop(0)
        for patient in self._patients:
            if patient and patient["status"] == "waiting":
                patient["wait"] += 1
        for patient in self._overflow:
            patient["wait"] += 1
