"""Controlled operating scenarios for policy evaluation."""

from __future__ import annotations

from environment.custom_env import EnvironmentConfig


SCENARIOS: dict[str, EnvironmentConfig] = {
    "normal": EnvironmentConfig(),
    "patient_surge": EnvironmentConfig(arrival_probability=0.55),
    "resource_shortage": EnvironmentConfig(
        ambulance_outage=(0, 24, 56),
        hospital_capacity_outage=(2, 2, 24, 56),
    ),
    "transport_disruption": EnvironmentConfig(hospital_travel_steps=(8, 12, 16)),
}
