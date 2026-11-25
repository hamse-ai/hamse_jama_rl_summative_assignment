# Hamse_Jama_rl_summative

Reinforcement learning research project for emergency maternal referral allocation in a synthetic, resource-constrained healthcare network. This is a logistics simulation, not a clinical decision-support system. Scenario values are configurable assumptions and do not describe actual hospital infrastructure.

## Start

```bash
uv sync
uv run main.py
```

The starter application resets the referral environment and prints its initial state and valid actions. Python 3.11 or newer is required.

## Project layout

```text
environment/   Gymnasium environment and terminal rendering helpers
training/      Baseline policies and algorithm training entry points
models/        Saved DQN and policy-gradient checkpoints
logs/          Experiment records
assets/        Visualization assets
tests/         Environment and training checks
```

## Current scope

- Gymnasium environment with 4 patient slots, 3 receiving hospitals, 2 ambulances, 15-minute steps, and a 24-hour horizon.
- 80-value observation and 25 discrete actions (wait plus patient/hospital/ambulance combinations).
- Compatibility and capacity checks exposed through an action mask in `info`.
- Configurable synthetic arrival, travel, and length-of-stay assumptions.
- Random valid, FIFO, urgency-first, and nearest-compatible baseline policies.

The environment and baselines are implemented. DQN and policy-gradient training modules are scaffolded; the next build step is implementing masked training loops, followed by evaluation and visualization.

## Baseline evaluation

Run all four baseline policies on the same episode seeds:

```bash
uv run python -m training.evaluation --episodes 20 --seed 7
```

This writes per-episode records and mean/standard-deviation summaries to `outputs/baselines/`. Metrics include reward, referral waiting time, high-urgency waiting time, completion rate, travel time, ambulance and bed utilization, and allocation violations.

Next components are baseline policies, metrics and scenario evaluation, then masked RL agents and the visualization service.
