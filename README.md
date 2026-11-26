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

The Gymnasium environment, all four RL trainers, baseline evaluation, scenario evaluation, and Three.js visualization are implemented. Kaggle hyperparameter experiments have completed; see the Kaggle experiment section for the selected checkpoints and results.

The full state/action and reward rationale, termination semantics, feature-by-feature provenance and normalization, and observation-to-agent data path are documented in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

## DQN training

Install the optional training dependencies and start a run:

```bash
uv sync --extra train
uv run python -m training.dqn_training --steps 100000 --seed 7
```

The trainer uses a TorchRL replay buffer and masks invalid actions during exploration, greedy action selection, and next-state value calculation. It saves a checkpoint under `models/dqn/` and episode logs under `logs/` by default. PyTorch is configured with its CPU wheel index for smaller, hardware-independent installs; training runs on CPU unless a CUDA-capable PyTorch build is selected.

## Policy-gradient training

Train REINFORCE, PPO, or A2C with the same masked categorical action policy:

```bash
uv run python -m training.pg_training reinforce --steps 100000
uv run python -m training.pg_training ppo --steps 100000
uv run python -m training.pg_training a2c --steps 100000
```

These runs save algorithm checkpoints under `models/pg/` and rollout logs under `logs/`. PPO uses clipped probability ratios over multiple update epochs; A2C uses a learned value baseline and generalized advantage estimates.

## Scenario evaluation

Evaluate baselines and any trained checkpoints across normal operations, patient surge, resource shortage, and transportation disruption:

```bash
uv run python -m training.scenario_evaluation --episodes 20 --seed 7 \
  --dqn models/dqn/best.pt --reinforce models/pg/reinforce.pt \
  --ppo models/pg/ppo.pt --a2c models/pg/a2c.pt
```

Checkpoint flags are optional; all four baselines are always included, and trained agents are included when their checkpoint is supplied. Detailed episode rows and mean/standard-deviation summaries are written to `outputs/scenario_evaluation/`. Each policy sees identical patient demand for a given scenario seed; travel-time and hospital-stay randomness use separate random streams.

## Interactive visualization

Start the simulation API in one terminal:

```bash
uv sync --extra viz --extra train
uv run uvicorn visualization.server:app --reload --port 8000
```

In another terminal, start the Three.js page:

```bash
cd web
npm install
npm run dev
```

Open the local Vite address printed by npm. Select an operating scenario and baseline or trained checkpoint, then start or pause the live simulation. Trained checkpoint choices become available after the matching model files exist under `models/`.

## Research outputs

Run a 20-episode baseline comparison across all scenarios and create comparison plots and a PDF report:

```bash
uv run python -m training.scenario_evaluation --episodes 20 --seed 2026 \
  --output-dir outputs/full_baseline_evaluation
uv run --extra analysis python -m training.reporting \
  --summary outputs/full_baseline_evaluation/scenario_summary.csv \
  --output-dir outputs/reports
```

The report generator includes all policies found in its input summary. The full Kaggle scenario run evaluates the selected checkpoint from each algorithm and includes them in the generated comparison report. Generate a video using a selected trained checkpoint with:

```bash
uv run --extra analysis python -m training.make_demo_video \
  --scenario normal --policy ppo --checkpoint models/pg/ppo.pt
```

Generated reports and videos are saved under `outputs/` and are git-ignored.

Build the summative assignment report using the course template (the command creates editable DOCX and PDF files; PDF conversion uses LibreOffice):

```bash
uv run --extra analysis python -m training.assignment_report \
  --student-name "Hamse Jama" \
  --output-dir outputs/reports
```

Add `--video-url` and `--github-url` when those links are ready. Hyperparameter results, training logs, and held-out scenario summaries are read from the latest Kaggle outputs by default.

## Kaggle experiments

The Kaggle CLI is authenticated from the local user token file at `~/.kaggle/access_token` (mode `600`). Never commit or upload that credential. Refresh the private experiment kernel bundle and submit it to the configured T4 accelerator with:

```bash
python kaggle/prepare_kernel.py
kaggle kernels push -p kaggle/experiments --timeout 14400 --accelerator NvidiaTeslaT4
```

The private kernel runs ten configurations per algorithm, validates each, selects the best configuration per algorithm, evaluates those checkpoints across scenarios, and creates a report. Check progress and download results with:

```bash
kaggle kernels status hamzajama1/maternroute-rl-hyperparameter-experiments
kaggle kernels logs hamzajama1/maternroute-rl-hyperparameter-experiments
kaggle kernels output hamzajama1/maternroute-rl-hyperparameter-experiments -p outputs/kaggle
```

The kernel includes a bundled source fallback for Kaggle sessions where internet access is unavailable and TorchRL cannot be installed; local development still uses TorchRL when installed.

The latest Kaggle run trained 40 configurations (10 per algorithm), each for 20,000 environment steps. The sweep varies DQN replay/exploration/target controls, REINFORCE return and normalization controls, PPO clipping/GAE/epochs, and A2C GAE/entropy/value weighting. PG training logs include rollout entropy. Selected configurations on five validation episodes: DQN `dqn_04` (118.57), REINFORCE `reinforce_03` (108.13), PPO `ppo_02` (126.30), A2C `a2c_09` (114.21). Their checkpoints are copied to `models/`; full logs, per-configuration results, report, and scenario outcomes are in `outputs/kaggle/maternroute_experiments/`.

In the ten-episode scenario evaluation, PPO slightly exceeded FIFO in normal operations (108.49 vs 107.34 mean reward), DQN slightly exceeded nearest-compatible under resource shortage (81.14 vs 80.69), while nearest-compatible remained stronger in patient surge (-195.10 vs PPO -203.96). Under transport disruption, urgency-first had the highest mean reward (-38.16); nearest-compatible and DQN tied for highest completion rate (44.1%). These small-run differences are descriptive, not evidence of statistical significance. Kaggle reported `torch.cuda=False`, so training used CPU despite the requested T4 accelerator.

## Baseline evaluation

Run all four baseline policies on the same episode seeds:

```bash
uv run python -m training.evaluation --episodes 20 --seed 7
```

This writes per-episode records and mean/standard-deviation summaries to `outputs/baselines/`. Metrics include reward, referral waiting time, high-urgency waiting time, completion rate, travel time, ambulance and bed utilization, and allocation violations.
