"""Render a short MP4 demonstration of a simulated referral episode."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import numpy as np

from environment.scenarios import SCENARIOS
from environment.custom_env import MaternRouteEnv
from training.agents import load_agent
from training.evaluation import POLICIES

FACILITIES = np.asarray([[0.0, 0.0], [4.2, 0.0], [-2.1, 3.6], [-2.1, -3.6]])
URGENCY_COLORS = {1: "#64b5e5", 2: "#efc46c", 3: "#ef786d"}


def make_demo_video(
    policy_name: str = "nearest_compatible",
    scenario_name: str = "normal",
    seed: int = 7,
    checkpoint: str | None = None,
    output: str | Path = "outputs/demo/hamse_jama_rl_summative_demo.mp4",
    summary_csv: str | Path | None = None,
) -> Path:
    if scenario_name not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario_name}")
    if checkpoint:
        policy = load_agent(checkpoint, policy_name)
    elif policy_name in POLICIES:
        policy = POLICIES[policy_name]
    else:
        raise ValueError(f"Policy {policy_name} requires a checkpoint")

    env = MaternRouteEnv(SCENARIOS[scenario_name])
    observation, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 1_000_003)
    frames = []
    total_reward = 0.0
    last_action = 0
    done = False
    while not done:
        last_action = int(policy(observation, info["action_mask"], rng))
        observation, reward, terminated, truncated, info = env.step(last_action)
        total_reward += reward
        done = terminated or truncated
        frames.append({
            "state": env.snapshot(), "action": last_action, "reward": reward,
            "total_reward": total_reward, "done": done,
        })
    env.close()

    summary_path = Path(summary_csv) if summary_csv else Path(
        "outputs/kaggle/maternroute_experiments/best_policy_scenarios/scenario_summary.csv"
    )
    if not summary_path.exists():
        summary_path = Path("outputs/full_baseline_evaluation/scenario_summary.csv")
    reference = None
    if summary_path.exists():
        with summary_path.open(newline="", encoding="utf-8") as file:
            reference = next((row for row in csv.DictReader(file)
                              if row["scenario"] == scenario_name and row["policy"] == policy_name), None)

    fig = plt.figure(figsize=(12, 6.75), facecolor="#10191f")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.8, 1], wspace=0.08)
    network = fig.add_subplot(grid[0, 0])
    dashboard = fig.add_subplot(grid[0, 1])
    fig.suptitle("Hamse_Jama_rl_summative · Synthetic Referral Simulation", x=0.06, ha="left",
                 color="#e5efed", fontsize=18, fontweight="bold")
    fig.text(0.06, 0.91, "SIMULATED NETWORK · NOT A GEOGRAPHIC MAP", color="#8eaaa7", fontsize=9)
    dashboard.set_facecolor("#152229")
    network.set_facecolor("#142027")
    network.set_xlim(-4.5, 6.3)
    network.set_ylim(-5.1, 5.1)
    network.set_aspect("equal")
    network.axis("off")
    for hospital_point in FACILITIES[1:]:
        network.plot([FACILITIES[0, 0], hospital_point[0]], [FACILITIES[0, 1], hospital_point[1]],
                     color="#536b6b", linewidth=3, zorder=1)
        network.plot([FACILITIES[0, 0], hospital_point[0]], [FACILITIES[0, 1], hospital_point[1]],
                     color="#9aafaa", linewidth=0.7, linestyle=(0, (5, 7)), zorder=2)
    network.scatter(*FACILITIES[0], s=900, marker="s", color="#48c6a6", edgecolor="#d9fff3", linewidth=1.4, zorder=4)
    network.text(*FACILITIES[0] + np.asarray([0, -0.55]), "DISTRICT FACILITY", ha="center", color="#dcebe7", fontsize=8)
    for index, point in enumerate(FACILITIES[1:]):
        network.scatter(*point, s=700, marker="s", color=["#69c6b0", "#7bbad1", "#ad9dde"][index],
                        edgecolor="#e6f1ee", linewidth=1.2, zorder=4)
        network.text(point[0], point[1] - 0.55, f"HOSPITAL {index + 1}", ha="center", color="#dcebe7", fontsize=8)
    patient_scatter = network.scatter([], [], s=[], c=[], edgecolors="#f2f5ed", linewidths=0.8, zorder=7)
    ambulance_scatter = network.scatter([], [], s=115, marker="D", c="#f4f5ec", edgecolors="#2ac7a1", linewidths=2, zorder=8)
    dashboard.axis("off")
    text = dashboard.text(0.06, 0.94, "", transform=dashboard.transAxes, va="top", color="#e1ebe8",
                          fontsize=11, linespacing=1.8, family="monospace")
    progress, = dashboard.plot([], [], color="#5de0c1", linewidth=2, transform=dashboard.transAxes)
    dashboard.text(0.06, 0.13, "Episode reward", transform=dashboard.transAxes, color="#90a7a3", fontsize=9)

    def update(frame_index):
        frame = frames[frame_index]
        state = frame["state"]
        coords, colors, sizes = [], [], []
        for position, patient in enumerate(state["patients"]):
            if patient["status"] == "transit":
                ambulance = state["ambulances"][patient["ambulance"]]
                hospital_point = FACILITIES[patient["hospital"] + 1]
                fraction = min(ambulance["route_elapsed"] / max(ambulance["route_duration"], 1), 1)
                point = FACILITIES[0] + fraction * (hospital_point - FACILITIES[0])
            else:
                point = FACILITIES[0] + np.asarray([-0.65 + 0.22 * (position % 5), -0.75 - 0.22 * (position // 5)])
            coords.append(point)
            colors.append(URGENCY_COLORS[patient["urgency"]])
            sizes.append(110 if patient["status"] != "overflow" else 65)
        patient_scatter.set_offsets(np.asarray(coords).reshape(-1, 2) if coords else np.empty((0, 2)))
        patient_scatter.set_color(colors)
        patient_scatter.set_sizes(sizes)
        ambulance_coords = []
        for index, ambulance in enumerate(state["ambulances"]):
            if ambulance["phase"] in {"outbound", "return"}:
                hospital_point = FACILITIES[ambulance["hospital"] + 1]
                start, end = ((FACILITIES[0], hospital_point) if ambulance["phase"] == "outbound"
                              else (hospital_point, FACILITIES[0]))
                fraction = min(ambulance["route_elapsed"] / max(ambulance["route_duration"], 1), 1)
                ambulance_coords.append(start + fraction * (end - start))
            else:
                ambulance_coords.append(FACILITIES[0] + np.asarray([0.45, 0.45 if index == 0 else 0.15]))
        ambulance_scatter.set_offsets(np.asarray(ambulance_coords))
        hospitals = "\n".join(
            f"Hospital {hospital['id'] + 1}: {hospital['occupied'] + hospital['reserved']}/{hospital['effective_capacity']} beds"
            for hospital in state["hospitals"]
        )
        minutes = state["step"] * 15
        action_label = "Wait" if frame["action"] == 0 else f"Allocation action {frame['action']}"
        text.set_text(
            f"SCENARIO  {scenario_name.replace('_', ' ').upper()}\n"
            f"POLICY    {policy_name.replace('_', ' ')}\n"
            f"TIME      {minutes // 60:02d}:{minutes % 60:02d}\n"
            f"\n{hospitals}\n\n"
            f"Waiting: {sum(p['status'] == 'waiting' for p in state['patients'])}\n"
            f"Overflow: {sum(p['status'] == 'overflow' for p in state['patients'])}\n"
            f"Completed: {state['completed']}\n"
            f"\nLast action: {action_label}\n"
            f"Step reward: {frame['reward']:+.2f}\n"
            f"Total reward: {frame['total_reward']:+.2f}\n\n"
            + (f"{reference['episodes']}-EPISODE EVALUATION\nMean reward: {float(reference['episode_reward_mean']):.1f}\n"
               f"Completion: {float(reference['successful_referral_rate_mean']):.1%}\n"
               if reference else "Baseline comparison not loaded\n")
        )
        progress.set_data([0.06, 0.06 + 0.82 * (frame_index + 1) / len(frames)], [0.09, 0.09])
        network.set_title(f"Episode step {state['step']:02d} / {state['episode_steps']}",
                          color="#9bb1ae", fontsize=10, loc="left", pad=12)
        return patient_scatter, ambulance_scatter, text, progress

    animation = FuncAnimation(fig, update, frames=len(frames), interval=1000 / 12, blit=False)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    animation.save(destination, writer=FFMpegWriter(fps=12, bitrate=1400))
    plt.close(fig)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a referral network demo video")
    parser.add_argument("--scenario", default="normal", choices=tuple(SCENARIOS))
    parser.add_argument("--policy", default="nearest_compatible")
    parser.add_argument("--checkpoint")
    parser.add_argument("--summary", help="Optional scenario summary CSV for the policy results panel")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="outputs/demo/hamse_jama_rl_summative_demo.mp4")
    args = parser.parse_args()
    path = make_demo_video(args.policy, args.scenario, args.seed, args.checkpoint, args.output, args.summary)
    print(f"Saved demonstration video: {path}")


if __name__ == "__main__":
    main()
