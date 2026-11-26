"""Create summary plots and PDF/DOCX reports from scenario CSV results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


METRICS = (
    ("episode_reward", "Mean episode reward", "reward"),
    ("successful_referral_rate", "Successful referral rate", "rate"),
    ("average_waiting_time_steps", "Mean referral waiting time (15-minute steps)", "steps"),
)


def create_report(
    summary_csv: str | Path = "outputs/full_baseline_evaluation/scenario_summary.csv",
    output_dir: str | Path = "outputs/reports",
) -> Path:
    source = Path(summary_csv)
    if not source.is_file():
        raise FileNotFoundError(f"Evaluation summary not found: {source}")
    with source.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("Evaluation summary contains no results")

    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    policies = list(dict.fromkeys(row["policy"] for row in rows))
    episodes = max(int(row["episodes"]) for row in rows)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    figures = {}

    for metric, title, kind in METRICS:
        figure, axes = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
        x = np.arange(len(scenarios))
        width = 0.8 / len(policies)
        for index, policy in enumerate(policies):
            selected = {(row["scenario"], row["policy"]): row for row in rows}
            means = [float(selected[(scenario, policy)][f"{metric}_mean"]) for scenario in scenarios]
            stds = [float(selected[(scenario, policy)][f"{metric}_std"]) for scenario in scenarios]
            bars = axes.bar(x + (index - (len(policies) - 1) / 2) * width, means,
                            width, yerr=stds, capsize=3, label=policy.replace("_", " "))
            if kind == "rate":
                axes.bar_label(bars, labels=[f"{value:.0%}" for value in means], fontsize=7, padding=2)
        axes.set_title(title, loc="left", fontweight="bold", pad=12)
        axes.set_xticks(x, [scenario.replace("_", " ").title() for scenario in scenarios])
        axes.set_ylabel(title)
        axes.grid(axis="y", alpha=0.2)
        axes.set_axisbelow(True)
        axes.legend(frameon=False, ncols=min(4, len(policies)), loc="best")
        figures[metric] = figure
        figure.savefig(output / f"{metric}.png", dpi=180)

    experiment_dir = source.parent.parent
    best_configs = _read_rows(experiment_dir / "hyperparameter_results.csv")
    training_figures = _training_figures(best_configs, experiment_dir, output) if best_configs else {}

    report_path = output / "hamse_jama_rl_summative_evaluation_report.pdf"
    with PdfPages(report_path, metadata={"Title": "Hamse_Jama_rl_summative Evaluation and Training Analysis", "Author": "Hamse_Jama_rl_summative research project"}) as pdf:
        _page(pdf, "Hamse_Jama_rl_summative\nEmergency Maternal Referral Allocation",
              f"Baseline evaluation report\n\n{episodes} episodes per policy and scenario · Seeds from the configured evaluation run\n\n"
              "This report summarizes synthetic operational simulations. It does not estimate maternal mortality or clinical outcomes.")
        _page(pdf, "Study design",
              "The simulation represents one district referral facility, three receiving hospitals, four active patient slots, two ambulances, and 15-minute steps over a 24-hour episode. Patients arrive with synthetic urgency and service requirements. Dispatches are permitted only when a compatible hospital has capacity and an ambulance is available.\n\n"
              f"Policies evaluated: {', '.join(policies)}.\nScenarios: {', '.join(s.replace('_', ' ') for s in scenarios)}.\n"
              f"Episodes per policy/scenario: {episodes}.\n\nScenario seeds are shared across policies, and patient-demand randomness is separated from travel and stay-time randomness.")
        _page(pdf, "Mean episode reward",
              "Reward combines dispatch and delivery incentives with waiting, travel, invalid-action, and unresolved-referral penalties. These weights are experimental design choices, not clinical utilities.", figure=figures["episode_reward"])
        _page(pdf, "Referral completion and delay",
              "Completion rate is completed transfers divided by generated referrals. Waiting time is reported in simulation steps; each step equals 15 minutes.",
              figure=figures["successful_referral_rate"])
        _page(pdf, "Waiting time by scenario",
              "Error bars show one standard deviation across evaluation episodes. Differences from this baseline run are descriptive; the report does not claim statistical significance.",
              figure=figures["average_waiting_time_steps"])
        table_text = _reward_table(rows, scenarios, policies)
        _page(pdf, "Reward summary", table_text)
        if training_figures:
            _page(pdf, "Hyperparameter validation", "All forty configurations are shown using mean episodic reward from the validation episodes. Configurations are compared within the same environment and training-step budget. The selected model is not an independent test result.", figure=training_figures["hyperparameter_validation"])
            _page(pdf, "Training curves and DQN objective", "Episode or rollout rewards and training losses for each algorithm's top validation configuration. These curves describe this run and are not a guarantee of convergence.", figure=training_figures["training_curves"])
            _page(pdf, "Policy-gradient entropy", "Entropy is the mean categorical policy entropy observed during each training rollout. Higher entropy indicates a broader action distribution; it should be read alongside reward and loss, not as a performance metric by itself.", figure=training_figures["policy_entropy"])
        interpretation = _interpret_results(rows, policies)
        _page(pdf, "Discussion and limitations", interpretation)

    _write_markdown(output / "hamse_jama_rl_summative_evaluation_report.md", rows, scenarios, policies, episodes, source)
    _write_docx(output / "hamse_jama_rl_summative_evaluation_report.docx", rows, scenarios, policies, episodes, output, bool(training_figures))
    plt.close("all")
    return report_path


def _write_docx(path: Path, rows: list[dict], scenarios: list[str], policies: list[str], episodes: int,
                output: Path, include_training: bool) -> None:
    """Write an editable Word version with the same result plots and tables."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10)
    normal.font.color.rgb = RGBColor(40, 55, 62)
    for style_name in ("Title", "Heading 1", "Heading 2"):
        document.styles[style_name].font.name = "Aptos Display"
        document.styles[style_name].font.color.rgb = RGBColor(26, 91, 82)

    title = document.add_heading("Hamse_Jama_rl_summative", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = document.add_paragraph("Emergency Maternal Referral Allocation")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].bold = True
    subtitle.runs[0].font.size = Pt(16)
    detail = document.add_paragraph(f"Evaluation and training analysis\n{episodes} episodes per policy and scenario")
    detail.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note = document.add_paragraph(
        "This report summarizes synthetic operational simulations. It does not estimate maternal mortality "
        "or clinical outcomes and is not a clinical decision-support system."
    )
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_page_break()

    document.add_heading("Study design", level=1)
    document.add_paragraph(
        "The simulation represents one district referral facility, three receiving hospitals, four active "
        "patient slots, two ambulances, and 15-minute steps over a 24-hour episode. Patients arrive with "
        "synthetic urgency and service requirements. Dispatches are permitted only when a compatible "
        "hospital has capacity and an ambulance is available."
    )
    document.add_paragraph(f"Policies evaluated: {', '.join(policies)}.")
    document.add_paragraph(f"Scenarios: {', '.join(s.replace('_', ' ') for s in scenarios)}.")
    document.add_paragraph(
        f"Episodes per policy/scenario: {episodes}. Scenario seeds are shared across policies, and "
        "patient-demand randomness is separated from travel and stay-time randomness."
    )

    document.add_heading("Reward summary", level=1)
    document.add_paragraph("Mean episode reward ± standard deviation across evaluation episodes.")
    table = document.add_table(rows=1, cols=4)
    table.style = "Light Shading Accent 1"
    for cell, value in zip(table.rows[0].cells, ("Scenario", "Policy", "Mean reward", "SD")):
        cell.text = value
    for row in rows:
        cells = table.add_row().cells
        values = (row["scenario"].replace("_", " ").title(), row["policy"].replace("_", " "),
                  f"{float(row['episode_reward_mean']):.2f}", f"{float(row['episode_reward_std']):.2f}")
        for cell, value in zip(cells, values):
            cell.text = value
    document.add_paragraph(
        "Reward combines dispatch and delivery incentives with waiting, travel, invalid-action, and "
        "unresolved-referral penalties. These weights are experimental design choices, not clinical utilities."
    )

    plot_specs = [
        ("episode_reward.png", "Mean episode reward", "Reward varies with operational conditions and the configured reward function."),
        ("successful_referral_rate.png", "Referral completion", "Completion rate is completed transfers divided by generated referrals."),
        ("average_waiting_time_steps.png", "Waiting time", "Each waiting-time step represents 15 minutes. Error bars show one standard deviation."),
    ]
    if include_training:
        plot_specs.extend([
            ("hyperparameter_validation.png", "Hyperparameter validation", "All forty configurations are shown using mean reward over validation episodes. The selected model is not an independent test result."),
            ("training_convergence_and_loss.png", "Training curves and DQN objective", "Curves describe this run and do not guarantee convergence."),
            ("policy_gradient_entropy.png", "Policy-gradient entropy", "Higher entropy indicates a broader action distribution; it is not a performance metric by itself."),
        ])
    for filename, heading, caption in plot_specs:
        image_path = output / filename
        if not image_path.is_file():
            continue
        document.add_page_break()
        document.add_heading(heading, level=1)
        document.add_paragraph(caption)
        document.add_picture(str(image_path), width=Inches(6.5))

    document.add_page_break()
    document.add_heading("Discussion and limitations", level=1)
    document.add_paragraph(_interpret_results(rows, policies))
    document.add_paragraph(
        "All arrivals, travel times, service capabilities, capacities, and lengths of stay are synthetic "
        "assumptions. The model is not clinically validated and results must not be generalized to real "
        "facilities. Reward weights do not represent patient outcomes or mortality reduction. Larger "
        "independent seed sets and domain validation are required before stronger conclusions."
    )
    document.save(path)


def _read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _training_figures(results: list[dict], experiment_dir: Path, output: Path) -> dict:
    best = {}
    for algorithm in ("dqn", "reinforce", "ppo", "a2c"):
        candidates = [row for row in results if row["algorithm"] == algorithm]
        if candidates:
            best[algorithm] = max(candidates, key=lambda row: float(row["mean_reward"]))

    validation, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    colors = {"dqn": "#3366a8", "reinforce": "#e28b35", "ppo": "#378a66", "a2c": "#8557a8"}
    for algorithm, group in ((name, [r for r in results if r["algorithm"] == name]) for name in best):
        xs = np.arange(len(group))
        ys = [float(row["mean_reward"]) for row in group]
        errors = [float(row.get("std_reward", 0)) for row in group]
        ax.errorbar(xs, ys, yerr=errors, fmt="o", label=algorithm.upper(), color=colors[algorithm], capsize=2)
        for x, row in zip(xs, group):
            if row["config_id"] == best[algorithm]["config_id"]:
                ax.scatter([x], [float(row["mean_reward"])], s=90, marker="*", color=colors[algorithm], zorder=5)
    ax.set_title("Validation reward by hyperparameter configuration")
    ax.set_xlabel("Configuration index within algorithm (star marks selected config)")
    ax.set_ylabel("Mean reward over validation episodes")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    validation.savefig(output / "hyperparameter_validation.png", dpi=180)

    curves, (reward_ax, loss_ax) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    entropy_fig, entropy_ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    for algorithm, row in best.items():
        log_path = experiment_dir / "logs" / f"{row['config_id']}.csv"
        log = _read_rows(log_path)
        if not log:
            continue
        x = [float(item["step"]) for item in log]
        reward_col = "episode_reward" if algorithm == "dqn" else "rollout_reward"
        if reward_col in log[0]:
            reward_ax.plot(x, [float(item[reward_col]) for item in log], label=algorithm.upper(), color=colors[algorithm])
        if "mean_loss" in log[0]:
            loss_ax.plot(x, [float(item["mean_loss"]) for item in log], label=algorithm.upper(), color=colors[algorithm])
        if algorithm != "dqn" and "mean_policy_entropy" in log[0]:
            entropy_ax.plot(x, [float(item["mean_policy_entropy"]) for item in log], label=algorithm.upper(), color=colors[algorithm])
    reward_ax.set_title("Training episodic / rollout reward")
    reward_ax.set_ylabel("Reward")
    reward_ax.grid(alpha=.2)
    reward_ax.legend(frameon=False)
    loss_ax.set_title("Optimization objective / loss")
    loss_ax.set_xlabel("Environment steps")
    loss_ax.set_ylabel("Mean loss")
    loss_ax.grid(alpha=.2)
    loss_ax.legend(frameon=False)
    curves.savefig(output / "training_convergence_and_loss.png", dpi=180)
    entropy_ax.set_title("Policy-gradient action entropy during training")
    entropy_ax.set_xlabel("Environment steps")
    entropy_ax.set_ylabel("Mean categorical entropy (nats)")
    entropy_ax.grid(alpha=.2)
    if entropy_ax.lines:
        entropy_ax.legend(frameon=False)
    entropy_fig.savefig(output / "policy_gradient_entropy.png", dpi=180)
    return {"hyperparameter_validation": validation, "training_curves": curves, "policy_entropy": entropy_fig}


def _interpret_results(rows: list[dict], policies: list[str]) -> str:
    learned = {"dqn", "reinforce", "ppo", "a2c"} & set(policies)
    baselines = set(policies) - learned
    lines = ["This comparison is descriptive. Scenario averages use the supplied evaluation episodes, and no significance test is claimed.", ""]
    if learned and baselines:
        by_key = {(row["scenario"], row["policy"]): row for row in rows}
        for scenario in dict.fromkeys(row["scenario"] for row in rows):
            best_rl = max(learned, key=lambda policy: float(by_key[(scenario, policy)]["episode_reward_mean"]))
            best_base = max(baselines, key=lambda policy: float(by_key[(scenario, policy)]["episode_reward_mean"]))
            rl_score = float(by_key[(scenario, best_rl)]["episode_reward_mean"])
            base_score = float(by_key[(scenario, best_base)]["episode_reward_mean"])
            lines.append(f"{scenario.replace('_', ' ').title()}: best learned policy {best_rl} ({rl_score:.2f}); best baseline {best_base} ({base_score:.2f}).")
        lines.append("")
    lines.append("The 40-run tuning results select configurations on validation reward; scenario evaluation is separate but remains small-sample. Training reward, loss, and policy entropy show learning dynamics, while scenario metrics test transfer to changed demand and resource assumptions. None is a clinical outcome.")
    lines.append("")
    lines.append("All arrivals, travel times, service capabilities, capacities, and lengths of stay are synthetic assumptions. The model is not clinically validated and results must not be generalized to real facilities. Reward weights do not represent patient outcomes or mortality reduction. Larger independent seed sets and domain validation are required before stronger conclusions.")
    return "\n".join(lines)


def _page(pdf: PdfPages, title: str, text: str, figure=None) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.09, 0.93, title, fontsize=21, fontweight="bold", va="top", linespacing=1.25)
    if figure is None:
        fig.text(0.09, 0.78, text, fontsize=12, va="top", linespacing=1.65, wrap=True)
    else:
        fig.text(0.09, 0.80, text, fontsize=11, va="top", linespacing=1.5, wrap=True)
        copied = figure
        copied.canvas.draw()
        # Embed the completed plot image so the PDF is self-contained.
        from io import BytesIO
        buffer = BytesIO()
        copied.savefig(buffer, format="png", dpi=140)
        buffer.seek(0)
        chart = plt.imread(buffer)
        axes = fig.add_axes([0.09, 0.25, 0.82, 0.48])
        axes.imshow(chart)
        axes.axis("off")
    fig.text(0.09, 0.06, "Hamse_Jama_rl_summative · synthetic referral logistics research", fontsize=8, color="#65727c")
    pdf.savefig(fig)
    plt.close(fig)


def _reward_table(rows: list[dict], scenarios: list[str], policies: list[str]) -> str:
    lookup = {(row["scenario"], row["policy"]): row for row in rows}
    lines = ["Scenario and mean reward (± standard deviation):", ""]
    for scenario in scenarios:
        lines.append(scenario.replace("_", " ").title())
        for policy in policies:
            row = lookup[(scenario, policy)]
            lines.append(f"  {policy.replace('_', ' ')}: {float(row['episode_reward_mean']):.2f} ± {float(row['episode_reward_std']):.2f}")
        lines.append("")
    return "\n".join(lines)


def _write_markdown(path: Path, rows: list[dict], scenarios: list[str], policies: list[str], episodes: int, source: Path) -> None:
    lines = ["# Hamse_Jama_rl_summative evaluation report", "", f"Input: `{source}`", "",
             f"Episodes per policy and scenario: {episodes}.", "",
             "Synthetic logistics simulation only; not a clinical decision-support system.", "",
             "| Scenario | Policy | Mean reward | SD | Completion rate | Mean wait (steps) |",
             "|---|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['scenario']} | {row['policy']} | {float(row['episode_reward_mean']):.2f} | "
            f"{float(row['episode_reward_std']):.2f} | {float(row['successful_referral_rate_mean']):.1%} | "
            f"{float(row['average_waiting_time_steps_mean']):.2f} |"
        )
    lines.extend(["", "These results are descriptive summaries of simulated episodes. They do not support clinical or mortality claims."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build plots and PDF/DOCX reports from scenario evaluation CSV")
    parser.add_argument("--summary", default="outputs/full_baseline_evaluation/scenario_summary.csv")
    parser.add_argument("--output-dir", default="outputs/reports")
    args = parser.parse_args()
    report = create_report(args.summary, args.output_dir)
    print(f"Created report and plots in {report.parent}")


if __name__ == "__main__":
    main()
