"""Build the summative report using the course-provided assignment template."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


BEST = {"dqn": "dqn_04", "reinforce": "reinforce_03", "ppo": "ppo_02", "a2c": "a2c_09"}
ALGORITHMS = ("dqn", "reinforce", "ppo", "a2c")
POLICY_COLORS = {"dqn": "#3366a8", "reinforce": "#e28b35", "ppo": "#378a66", "a2c": "#8557a8"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def make_figures(results: list[dict], scenarios: list[dict], logs_dir: Path, asset_dir: Path) -> dict[str, Path]:
    asset_dir.mkdir(parents=True, exist_ok=True)
    figure_paths: dict[str, Path] = {}

    # One subplot per method, showing rollout/episode return and a 10-episode mean.
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    for axis, algorithm in zip(axes.flat, ALGORITHMS):
        log = read_csv(logs_dir / f"{BEST[algorithm]}.csv")
        rewards = np.asarray([float(row.get("episode_reward", row.get("rollout_reward", 0))) for row in log])
        episodes = np.arange(1, len(rewards) + 1)
        axis.plot(episodes, rewards, color=POLICY_COLORS[algorithm], alpha=.28, linewidth=.8, label="Episode/rollout return")
        if len(rewards) >= 10:
            moving = np.convolve(rewards, np.ones(10) / 10, mode="valid")
            axis.plot(np.arange(10, len(rewards) + 1), moving, color=POLICY_COLORS[algorithm], linewidth=2, label="10-episode moving mean")
        axis.set_title(f"{algorithm.upper()} · {BEST[algorithm]}")
        axis.set_xlabel("Episode / rollout")
        axis.set_ylabel("Reward")
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    path = asset_dir / "best_model_episode_returns.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figure_paths["returns"] = path

    # DQN objective and policy-gradient entropy, as requested in the template.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    dqn_log = read_csv(logs_dir / f"{BEST['dqn']}.csv")
    axes[0].plot([int(r["step"]) for r in dqn_log], [float(r["mean_loss"]) for r in dqn_log], color=POLICY_COLORS["dqn"])
    axes[0].set_title("DQN objective (episode mean loss)")
    axes[0].set_xlabel("Environment steps")
    axes[0].set_ylabel("Smooth L1 loss")
    axes[0].grid(alpha=.2)
    for algorithm in ("reinforce", "ppo", "a2c"):
        log = read_csv(logs_dir / f"{BEST[algorithm]}.csv")
        axes[1].plot([int(r["step"]) for r in log], [float(r["mean_policy_entropy"]) for r in log], label=algorithm.upper(), color=POLICY_COLORS[algorithm])
    axes[1].set_title("Policy-gradient action entropy")
    axes[1].set_xlabel("Environment steps")
    axes[1].set_ylabel("Entropy (nats)")
    axes[1].grid(alpha=.2)
    axes[1].legend(frameon=False)
    path = asset_dir / "training_stability.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figure_paths["stability"] = path

    # Hold-out scenario return for learned policies and simple baselines.
    scenario_names = list(dict.fromkeys(r["scenario"] for r in scenarios))
    policies = list(dict.fromkeys(r["policy"] for r in scenarios))
    lookup = {(r["scenario"], r["policy"]): float(r["episode_reward_mean"]) for r in scenarios}
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    x = np.arange(len(scenario_names))
    width = .82 / max(len(policies), 1)
    for i, policy in enumerate(policies):
        values = [lookup[(scenario, policy)] for scenario in scenario_names]
        ax.bar(x + (i - (len(policies) - 1) / 2) * width, values, width, label=policy.replace("_", " "))
    ax.axhline(0, color="#333333", linewidth=.8)
    ax.set_xticks(x, [name.replace("_", " ").title() for name in scenario_names])
    ax.set_ylabel("Mean episode reward (10 held-out episodes)")
    ax.set_title("Generalization to held-out seeds and operating scenarios")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, ncols=4, fontsize=8)
    path = asset_dir / "held_out_scenario_rewards.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figure_paths["generalization"] = path

    validation = {}
    for row in results:
        validation.setdefault(row["algorithm"], []).append(row)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    for axis, algorithm in zip(axes.flat, ALGORITHMS):
        group = validation[algorithm]
        vals = [float(row["mean_reward"]) for row in group]
        axis.plot(range(1, len(vals) + 1), vals, marker="o", color=POLICY_COLORS[algorithm])
        best_index = max(range(len(vals)), key=lambda i: vals[i])
        axis.scatter([best_index + 1], [vals[best_index]], marker="*", s=140, color="#bd4a3b", zorder=3)
        axis.set_title(f"{algorithm.upper()} validation reward (5 episodes)")
        axis.set_xlabel("Configuration")
        axis.set_ylabel("Mean reward")
        axis.grid(alpha=.2)
    path = asset_dir / "validation_reward_by_configuration.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figure_paths["validation"] = path
    return figure_paths


def _set_cell(cell, text: str, bold: bool = False) -> None:
    cell.text = str(text)
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            run.bold = bold
            run.font.size = Pt(8)


def _add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, text in zip(table.rows[0].cells, headers):
        _set_cell(cell, text, True)
    for values in rows:
        row = table.add_row()
        row_properties = row._tr.get_or_add_trPr()
        row_properties.append(__import__("docx").oxml.OxmlElement("w:cantSplit"))
        for cell, text in zip(row.cells, values):
            _set_cell(cell, text)


def _insert_figure(document: Document, path: Path, caption: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(6.5))
    caption_paragraph = document.add_paragraph(caption)
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in caption_paragraph.runs:
        run.italic = True
        run.font.size = Pt(9)


def build_report(results_csv: Path, scenarios_csv: Path, logs_dir: Path, output_dir: Path,
                 student_name: str, video_url: str, github_url: str) -> Path:
    results = read_csv(results_csv)
    scenarios = read_csv(scenarios_csv)
    figures = make_figures(results, scenarios, logs_dir, output_dir / "assets")
    document = Document()
    section = document.sections[0]
    section.top_margin, section.bottom_margin = Inches(.6), Inches(.6)
    section.left_margin, section.right_margin = Inches(.65), Inches(.65)
    normal = document.styles["Normal"]
    normal.font.name, normal.font.size = "Aptos", Pt(9)
    normal.font.color.rgb = RGBColor(38, 52, 60)
    normal.paragraph_format.keep_together = True
    for name in ("Title", "Heading 1", "Heading 2"):
        document.styles[name].font.name = "Aptos Display"
        document.styles[name].font.color.rgb = RGBColor(26, 91, 82)

    document.add_heading("Reinforcement Learning Summative Assignment Report", 0)
    document.add_paragraph(f"Student Name: {student_name}")
    document.add_paragraph(f"Video Recording: {video_url} (3 minutes max; camera on; share the entire screen)")
    document.add_paragraph(f"GitHub Repository: {github_url}")

    document.add_heading("1. Project Overview", level=1)
    document.add_paragraph(
        "Hamse_Jama_rl_summative studies emergency maternal referral allocation in a synthetic, resource-constrained network. "
        "A district coordinator must assign waiting referrals to compatible hospitals while ambulances and beds remain limited. "
        "The Gymnasium environment models arrivals, urgency, travel, hospital capability, capacity, and a 24-hour operating horizon. "
        "Masked DQN, REINFORCE, PPO, and A2C agents learn sequential dispatch policies and are compared with simple baselines. "
        "All demand and facility values are experimental assumptions; the system is not a clinical decision-support tool."
    )

    document.add_heading("2. Environment Description", level=1)
    document.add_heading("2.1 Agent(s)", level=2)
    document.add_paragraph(
        "Each agent represents a district referral coordinator making one decision every 15 minutes. The agent observes an 80-value "
        "summary of active referrals, hospital beds and capabilities, ambulance availability, queue pressure, and time remaining. "
        "It can wait or dispatch one waiting patient with a selected hospital and ambulance. A separate action mask prevents choices "
        "that violate patient status, service compatibility, capacity, ambulance availability, or the episode horizon."
    )
    document.add_heading("2.2 Action Space", level=2)
    document.add_paragraph(
        "The action space is discrete with 25 actions. Action 0 means wait. For patient slot p ∈ {0,1,2,3}, hospital h ∈ {0,1,2}, "
        "and ambulance a ∈ {0,1}, dispatch action ID = 1 + 6p + 2h + a. This formula enumerates all 24 patient–hospital–ambulance "
        "combinations (IDs 1–24); the mask exposes only currently feasible dispatches."
    )
    document.add_page_break()
    document.add_heading("2.3 Observation Space", level=2)
    document.add_paragraph(
        "The observation is not the full simulator object: it is a normalized float32 vector of length 80. Every feature is in [0,1]; "
        "categorical states use one-hot bits. No real sensors or external clinical API are connected. All values come from the synthetic "
        "simulator; the source column below names plausible operational data systems only as a future real-world analogue."
    )
    observation_rows = [
        ["Patient status (4 slots)", "Empty / waiting / in transit one-hot", "Synthetic simulator state; no sensor/API", "float32 one-hot", "0 or 1"],
        ["Patient urgency (4)", "Ordinal urgency level scaled by 3", "Synthetic referral generator; analogue: referral API", "float32", "{1/3, 2/3, 1}"],
        ["Patient elapsed wait (4)", "Elapsed wait divided by maximum wait", "Simulator clock; analogue: referral timestamp API", "float32", "[0,1]"],
        ["Service requirements (12 bits)", "Surgery, transfusion, critical care requirements", "Synthetic referral generator; analogue: referral record", "float32 bits", "0 or 1"],
        ["Transit time and destination (16)", "Remaining travel scaled by horizon; hospital one-hot", "Simulator route; analogue: ambulance dispatch API/GPS", "float32 / one-hot", "[0,1]"],
        ["Hospital state (3 × 7)", "Free, occupied, reserved beds; services; travel-time estimate", "Simulator facility config/state; analogue: bed-management API", "float32 / bits", "[0,1]"],
        ["Ambulance state (2 × 2)", "Availability bit and return time scaled by horizon", "Simulator fleet state; analogue: dispatch API/GPS", "float32 / bit", "[0,1]"],
        ["Time remaining (1)", "Fraction of episode steps remaining", "Simulator clock; analogue: system clock", "float32", "[0,1]"],
        ["Active waiting count (1)", "Waiting referrals divided by four active slots", "Synthetic queue state; analogue: referral API", "float32", "[0,1]"],
        ["Overflow state (3)", "Queue size, oldest wait, highest urgency, each normalized", "Synthetic overflow queue; analogue: referral API", "float32", "[0,1]"],
        ["Episode counters (2)", "Generated referrals and completed transfers, normalized", "Synthetic episode metrics; analogue: referral system API", "float32", "[0,1]"],
    ]
    _add_table(document, ["Observation", "Description", "Source (Sensor/API/Dataset)", "Encoding / Data Type", "Range"], observation_rows)
    document.add_paragraph("Index layout: patient slots 0–47; hospitals 48–68; ambulances 69–72; global features 73–79.")

    document.add_heading("2.4 Reward Structure", level=2)
    document.add_paragraph(
        "At each step the reward is the sum of dispatch and delivery incentives, waiting and travel costs, and any invalid-action cost. "
        "At the horizon, unresolved referrals receive an additional urgency-weighted penalty. For waiting set Wₜ, transit set Tₜ, "
        "dispatch indicator dₜ, compatible-delivery indicator cₜ, invalid-action indicator iₜ, and unresolved set U at termination:"
    )
    formula = document.add_paragraph("rₜ = 1·dₜ + 8·cₜ − 0.05·Σᵢ∈Wₜ urgencyᵢ − 0.02·|Tₜ| − 1·iₜ − 4·Σᵢ∈U urgencyᵢ (terminal only)")
    formula.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in formula.runs:
        run.bold = True
    document.add_paragraph(
        "Urgency levels are 1, 2, and 3. No reward is given merely for consuming more beds or ambulances. The coefficients are "
        "simulation design choices, not clinical utilities or estimates of patient outcomes."
    )

    document.add_heading("3. System Analysis And Design", level=1)
    document.add_heading("3.1 Deep Q-Network (DQN)", level=2)
    document.add_paragraph(
        "DQN maps the 80-value state through a 128-unit ReLU layer, a second 128-unit ReLU layer, and a 25-value Q output. "
        "The agent uses epsilon-greedy exploration, a replay buffer, Smooth L1 temporal-difference loss, and a separate target network "
        "copied at the configured target-update interval. Invalid actions are masked during exploration, greedy choice, and next-state "
        "bootstrapping. This fixed action mask is the main adaptation to constrained referral allocation."
    )
    document.add_heading("3.2 Policy Gradient Methods (REINFORCE / PPO)", level=2)
    document.add_paragraph(
        "The policy-gradient methods use a masked categorical actor with two 128-unit Tanh layers and 25 action logits. A matching "
        "value network estimates returns for PPO and A2C. REINFORCE updates the policy with complete discounted returns (optionally "
        "normalized); PPO uses generalized advantage estimation, a clipped probability ratio, and repeated minibatch-free rollout updates. "
        "Entropy regularization encourages exploration. A2C is included as an additional actor-critic comparison."
    )

    document.add_heading("4. Implementation", level=1)
    document.add_paragraph(
        "Each algorithm tested ten configurations for 20,000 environment steps per configuration. The best was selected by mean reward "
        "over five validation episodes. The mean-reward column below is validation performance, not the separate held-out scenario score."
    )
    columns = {
        "dqn": (["Config", "Learning rate", "Gamma", "Replay size", "Batch", "Epsilon decay steps", "Mean reward"],
                lambda c, r: [r["config_id"], c["learning_rate"], c["gamma"], c["replay_capacity"], c["batch_size"], c["epsilon_decay_steps"], f"{float(r['mean_reward']):.2f}"]),
        "reinforce": (["Config", "Learning rate", "Gamma", "Entropy coef.", "Hidden size", "Normalize returns", "Mean reward"],
                      lambda c, r: [r["config_id"], c["learning_rate"], c["gamma"], c["entropy_coefficient"], c["hidden_size"], c["normalize_returns"], f"{float(r['mean_reward']):.2f}"]),
        "ppo": (["Config", "Learning rate", "Gamma", "GAE λ", "Clip ε", "Update epochs", "Mean reward"],
                lambda c, r: [r["config_id"], c["learning_rate"], c["gamma"], c["gae_lambda"], c["clip_epsilon"], c["update_epochs"], f"{float(r['mean_reward']):.2f}"]),
        "a2c": (["Config", "Learning rate", "Gamma", "GAE λ", "Entropy coef.", "Value coef.", "Mean reward"],
                lambda c, r: [r["config_id"], c["learning_rate"], c["gamma"], c["gae_lambda"], c["entropy_coefficient"], c["value_coefficient"], f"{float(r['mean_reward']):.2f}"]),
    }
    for i, algorithm in enumerate(ALGORITHMS):
        label = {"dqn": "DQN", "reinforce": "REINFORCE", "ppo": "PPO", "a2c": "A2C (additional method)"}[algorithm]
        document.add_heading(f"4.{i+1} {label}", level=2)
        group = [row for row in results if row["algorithm"] == algorithm]
        headers, formatter = columns[algorithm]
        grid = []
        for row in group:
            config = json.loads(row["config_json"])
            grid.append(formatter(config, row))
        _add_table(document, headers, grid)

    document.add_heading("5. Results Discussion", level=1)
    document.add_heading("5.1 Cumulative Rewards", level=2)
    document.add_paragraph(
        "The panels plot completed episode or rollout returns for each selected checkpoint, with a ten-episode moving mean. "
        "Returns generally improve from early training, but remain variable because patient arrivals, travel, and stays are stochastic. "
        "PPO's selected configuration had the highest five-episode validation reward (126.30); this is a tuning result and may be optimistic."
    )
    _insert_figure(document, figures["returns"], "Figure 1. Episode/rollout returns and ten-episode moving means for the selected configurations.")
    document.add_heading("5.2 Training Stability", level=2)
    document.add_paragraph(
        "The left panel shows DQN's episode-mean Smooth L1 objective; the right panel shows the behavior-policy entropy recorded during "
        "training. DQN loss varies with the sampled replay batches and is not expected to decrease monotonically. Entropy describes action "
        "distribution spread, not task performance. The curves support qualitative comparison only; no formal stability test was applied."
    )
    _insert_figure(document, figures["stability"], "Figure 2. DQN objective and policy-gradient entropy for the selected checkpoints.")
    document.add_heading("5.3 Episodes To Converge", level=2)
    document.add_paragraph(
        "The experiment used a fixed 20,000-step budget and did not stop on a convergence criterion, so a precise episode of convergence "
        "cannot be claimed. The selected logs contain 208 DQN episodes and 209 rollouts for each policy-gradient method (rollouts are full "
        "96-step episodes except the final partial rollout). For a descriptive early-versus-late comparison, mean return over the first 20 "
        "versus final 20 logged episodes was: DQN 61.54→102.70; REINFORCE 68.69→99.86; PPO 57.07→110.43; A2C 70.97→84.00. This indicates "
        "improvement over the budget but does not prove convergence; late-window variance remains and independent training seeds are needed."
    )
    _insert_figure(document, figures["validation"], "Figure 3. Mean validation reward for all 40 tested configurations; stars mark the selected configuration in each method.")
    document.add_heading("5.4 Generalization", level=2)
    document.add_paragraph(
        "After tuning on validation seeds 9000–9004, the selected models were evaluated on separate seeds 12000–12009 in four operating "
        "scenarios. Thus the initial demand/travel/stay draws were held out from configuration selection. PPO had the highest mean reward "
        "in normal operations (108.49); nearest-compatible was strongest under patient surge (−195.10); DQN was slightly ahead under "
        "resource shortage (81.14); urgency-first had the highest mean reward under transport disruption (−38.16). Scenario differences are "
        "descriptive across ten episodes, not statistically significant. The changed demand and capacity settings provide a limited stress "
        "test, not evidence of transfer to real hospitals."
    )
    _insert_figure(document, figures["generalization"], "Figure 4. Mean reward by policy across ten held-out episodes per operating scenario.")
    document.add_paragraph("Selected validation results (five episodes): DQN dqn_04 = 118.57; REINFORCE reinforce_03 = 108.13; PPO ppo_02 = 126.30; A2C a2c_09 = 114.21.")
    document.add_paragraph("Held-out results for the learned policies (mean reward and completed-referral rate, ten episodes per scenario):")
    learned_rows = []
    for row in scenarios:
        if row["policy"] in ALGORITHMS:
            learned_rows.append([
                row["scenario"].replace("_", " ").title(), row["policy"].upper(),
                f"{float(row['episode_reward_mean']):.2f} ± {float(row['episode_reward_std']):.2f}",
                f"{float(row['successful_referral_rate_mean']):.1%}",
            ])
    _add_table(document, ["Scenario", "Policy", "Mean reward ± SD", "Completion"], learned_rows)

    document.add_heading("6. Conclusion and Discussion", level=1)
    document.add_paragraph(
        "PPO achieved the strongest selected validation reward and performed well in the normal scenario, while no learned policy was best "
        "in every stress scenario. DQN slightly led under resource shortage, and simple urgency-first or nearest-compatible baselines remained "
        "competitive in other settings. DQN benefits from replay and explicit target stabilization but is sensitive to exploration and replay "
        "settings. REINFORCE is simple but has high-variance returns; PPO constrains policy updates and performed best in validation; A2C "
        "provides a value baseline but was less consistent here. The results come from ten-configuration sweeps, five-episode validation, and "
        "ten-episode scenario tests. Kaggle reported CUDA unavailable, so training ran on CPU. Future work should use more independent training "
        "and test seeds, a declared convergence criterion, stronger uncertainty analysis, and domain-reviewed operational assumptions. The model "
        "is synthetic and must not be used for clinical decisions or interpreted as evidence of improved maternal outcomes."
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "hamse_jama_rl_summative_assignment_report.docx"
    document.save(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("outputs/kaggle/maternroute_experiments/hyperparameter_results.csv"))
    parser.add_argument("--scenarios", type=Path, default=Path("outputs/kaggle/maternroute_experiments/best_policy_scenarios/scenario_summary.csv"))
    parser.add_argument("--logs-dir", type=Path, default=Path("outputs/kaggle/maternroute_experiments/logs"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reports"))
    parser.add_argument("--student-name", default="[Add student name]")
    parser.add_argument("--video-url", default="[Add video link after recording]")
    parser.add_argument("--github-url", default="[Add repository URL]")
    args = parser.parse_args()
    docx_path = build_report(args.results, args.scenarios, args.logs_dir, args.output_dir,
                             args.student_name, args.video_url, args.github_url)
    print(f"Created {docx_path}")
    libreoffice = shutil.which("libreoffice") or shutil.which("soffice")
    if libreoffice:
        subprocess.run([libreoffice, "--headless", "--convert-to", "pdf", "--outdir", str(args.output_dir), str(docx_path)], check=True, capture_output=True)
        print(f"Created {docx_path.with_suffix('.pdf')}")
    else:
        print("LibreOffice is not installed; DOCX created, PDF export skipped.")


if __name__ == "__main__":
    main()
