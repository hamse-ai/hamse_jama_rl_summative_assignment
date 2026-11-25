"""Create publication-ready summary plots and a PDF from scenario CSV results."""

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

    report_path = output / "maternroute_evaluation_report.pdf"
    with PdfPages(report_path, metadata={"Title": "MaternRoute Baseline Evaluation", "Author": "MaternRoute research project"}) as pdf:
        _page(pdf, "MaternRoute\nEmergency Maternal Referral Allocation",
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
        _page(pdf, "Interpretation and limitations",
              "The heuristic baselines provide operational reference points for later RL comparisons. This report contains only the policies present in the supplied evaluation summary. No learned-agent conclusions should be drawn unless trained checkpoints were evaluated on the same scenarios and seeds.\n\n"
              "All arrivals, travel times, service capabilities, capacities, and lengths of stay are synthetic assumptions. The model is not clinically validated and results must not be generalized to real facilities. Reward values do not represent patient outcomes or mortality reduction. Further work should include full hyperparameter experiments, multiple independent evaluation seeds, uncertainty analysis, and domain validation before any real-world interpretation.")

    _write_markdown(output / "maternroute_evaluation_report.md", rows, scenarios, policies, episodes, source)
    plt.close("all")
    return report_path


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
    fig.text(0.09, 0.06, "MaternRoute · synthetic referral logistics research", fontsize=8, color="#65727c")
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
    lines = ["# MaternRoute evaluation report", "", f"Input: `{source}`", "",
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
    parser = argparse.ArgumentParser(description="Build plots and a PDF from scenario evaluation CSV")
    parser.add_argument("--summary", default="outputs/full_baseline_evaluation/scenario_summary.csv")
    parser.add_argument("--output-dir", default="outputs/reports")
    args = parser.parse_args()
    report = create_report(args.summary, args.output_dir)
    print(f"Created report and plots in {report.parent}")


if __name__ == "__main__":
    main()
