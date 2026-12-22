"""Performance metrics and chart generation.

Owner: Seif

Metrics definitions (agreed with the team):
    avg_waiting_time  = sum of total queue lengths over all steps
                        / total cars cleared
                        (average vehicle-steps waited per cleared car)
    avg_queue_length  = mean total queue length per step (all four queues)
    total_cars_cleared = sum of cars cleared over the run

Input data:
    The experiment runner (traffic/simulation/experiments.py) writes CSV files
    into ``results/data/``:
        baseline_results.csv
        game_theory_results.csv
        learning_results.csv

    Each file must contain at least these columns:
        scenario, controller, seed,
        avg_waiting_time, avg_queue_length, total_cars_cleared

Output charts (in ``results/figures/``):
    average_waiting_time.png
    queue_length.png
    throughput.png
    performance_comparison.png
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULT_FILES = (
    "baseline_results.csv",
    "game_theory_results.csv",
    "learning_results.csv",
)

REQUIRED_COLUMNS = (
    "scenario",
    "controller",
    "seed",
    "avg_waiting_time",
    "avg_queue_length",
    "total_cars_cleared",
)

NUMERIC_COLUMNS = (
    "seed",
    "avg_waiting_time",
    "avg_queue_length",
    "total_cars_cleared",
    "steps",
    "avg_cars_cleared_per_step",
)

SUMMARY_METRICS = (
    "avg_waiting_time",
    "avg_queue_length",
    "total_cars_cleared",
)

CHART_FILES = (
    "average_waiting_time.png",
    "queue_length.png",
    "throughput.png",
    "performance_comparison.png",
)

SCENARIO_ORDER = ("Light", "Heavy", "Uneven")

CONTROLLER_COLORS = (
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
)


def compute_run_metrics(total_queues, total_cleared):
    """Compute summary metrics for a single simulation run.

    Args:
        total_queues: Sequence of total queue lengths (all four queues) for
            each time step.
        total_cleared: Sequence of total cars cleared for each time step.
            Must have the same length as ``total_queues``.

    Returns:
        dict with keys ``steps``, ``avg_waiting_time``, ``avg_queue_length``,
        ``total_cars_cleared`` and ``avg_cars_cleared_per_step``.

    Notes:
        ``avg_waiting_time`` is total vehicle-steps waited divided by total
        cars cleared. If a run clears no cars, the value is 0 when every queue
        is empty and otherwise the total vehicle-steps (a large penalty that
        stays finite).
    """
    queues = [float(value) for value in total_queues]
    cleared = [float(value) for value in total_cleared]

    if not queues:
        raise ValueError("total_queues must not be empty.")
    if len(queues) != len(cleared):
        raise ValueError("total_queues and total_cleared must have the same length.")

    for value in queues + cleared:
        if not math.isfinite(value) or value < 0:
            raise ValueError("Queue lengths and cleared counts must be finite and non-negative.")

    steps = len(queues)
    total_queue_steps = sum(queues)
    total_cleared_sum = sum(cleared)

    avg_queue_length = total_queue_steps / steps
    if total_cleared_sum > 0:
        avg_waiting_time = total_queue_steps / total_cleared_sum
    else:
        avg_waiting_time = 0.0 if total_queue_steps == 0 else total_queue_steps

    return {
        "steps": steps,
        "avg_waiting_time": avg_waiting_time,
        "avg_queue_length": avg_queue_length,
        "total_cars_cleared": total_cleared_sum,
        "avg_cars_cleared_per_step": total_cleared_sum / steps,
    }


def _ordered_values(values, preferred):
    """Order *values* using *preferred* (case-insensitive), then extras."""
    present = {}
    for value in values:
        present.setdefault(str(value).lower(), value)

    ordered = []
    used = set()
    for candidate in preferred:
        key = candidate.lower()
        if key in present:
            ordered.append(present[key])
            used.add(key)
    for key in sorted(present):
        if key not in used:
            ordered.append(present[key])
    return ordered


def _to_float(value, column):
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Column {column!r} must be numeric.") from exc


def load_results(data_dir, require_all=False):
    """Load and combine experiment CSV files from *data_dir*.

    Args:
        data_dir: Directory containing the results CSV files.
        require_all: If True, every file in ``RESULT_FILES`` must exist.

    Returns:
        list[dict]: One row per simulation run, with numeric columns converted
        to floats and a ``source`` key naming the CSV file.
    """
    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Results directory not found: {data_path}")

    files = [data_path / name for name in RESULT_FILES]
    existing = [path for path in files if path.is_file()]
    if require_all:
        missing = [path.name for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing results CSV file(s) in {data_path}: {', '.join(missing)}"
            )
    if not existing:
        raise FileNotFoundError(
            f"No result CSV files found in {data_path} "
            f"(expected one of: {', '.join(RESULT_FILES)})."
        )

    rows = []
    for path in existing:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"{path.name} is empty or has no header row.")
            missing_columns = [
                column for column in REQUIRED_COLUMNS if column not in reader.fieldnames
            ]
            if missing_columns:
                raise ValueError(
                    f"{path.name} is missing required column(s): "
                    f"{', '.join(missing_columns)}"
                )
            for raw_row in reader:
                row = dict(raw_row)
                row["source"] = path.name
                for column in NUMERIC_COLUMNS:
                    if column in row and row[column] not in (None, ""):
                        row[column] = _to_float(row[column], column)
                rows.append(row)

    if not rows:
        raise ValueError(f"No data rows found in result CSV files in {data_path}.")
    return rows


def summarize_results(rows, group_columns=("scenario", "controller")):
    """Aggregate run rows by scenario and controller across seeds.

    Returns a list of dicts containing the group keys, ``n_seeds`` and, for
    each metric, ``<metric>_mean`` and ``<metric>_std``.
    """
    groups = {}
    for row in rows:
        key = tuple(str(row[column]) for column in group_columns)
        groups.setdefault(key, []).append(row)

    summary = []
    for key, group_rows in groups.items():
        entry = {column: value for column, value in zip(group_columns, key)}
        entry["n_seeds"] = len(group_rows)
        for metric in SUMMARY_METRICS:
            values = [_to_float(row[metric], metric) for row in group_rows]
            entry[f"{metric}_mean"] = mean(values)
            entry[f"{metric}_std"] = stdev(values) if len(values) > 1 else 0.0
        summary.append(entry)

    scenario_order = _ordered_values(
        [entry["scenario"] for entry in summary], SCENARIO_ORDER
    )
    scenario_rank = {value: index for index, value in enumerate(scenario_order)}
    summary.sort(
        key=lambda entry: (
            scenario_rank.get(entry.get("scenario"), len(scenario_rank)),
            entry.get("controller", ""),
        )
    )
    return summary


def format_summary_table(summary):
    """Return a compact plain-text table of aggregated metrics."""
    header = (
        f"{'Scenario':<10} {'Controller':<14} {'Seeds':>5} "
        f"{'AvgWait':>10} {'AvgQueue':>10} {'Cleared':>10}"
    )
    lines = [header, "-" * len(header)]
    for entry in summary:
        lines.append(
            f"{str(entry.get('scenario', '')):<10} "
            f"{str(entry.get('controller', '')):<14} "
            f"{int(entry['n_seeds']):>5d} "
            f"{entry['avg_waiting_time_mean']:>10.3f} "
            f"{entry['avg_queue_length_mean']:>10.3f} "
            f"{entry['total_cars_cleared_mean']:>10.1f}"
        )
    return "\n".join(lines)


def _grouped_bar_chart(
    summary,
    scenarios,
    controllers,
    metric,
    title,
    ylabel,
    output_path,
):
    """Draw a grouped bar chart with mean +/- standard deviation error bars."""
    colors = _controller_colors(controllers)
    x = np.arange(len(scenarios), dtype=float)
    n_controllers = max(len(controllers), 1)
    width = 0.8 / n_controllers

    lookup = {
        (entry["scenario"], entry["controller"]): entry for entry in summary
    }

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for index, controller in enumerate(controllers):
        means = []
        errors = []
        for scenario in scenarios:
            entry = lookup.get((scenario, controller))
            means.append(entry[f"{metric}_mean"] if entry else 0.0)
            errors.append(entry[f"{metric}_std"] if entry else 0.0)

        offset = (index - (n_controllers - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            means,
            width=width,
            label=controller,
            color=colors[index],
            yerr=errors,
            capsize=3,
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, value in zip(bars, means):
            ax.annotate(
                f"{value:.2f}" if abs(value) < 100 else f"{value:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_xlabel("Scenario")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(title="Controller", frameon=False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _controller_colors(controllers):
    return [
        CONTROLLER_COLORS[index % len(CONTROLLER_COLORS)]
        for index in range(len(controllers))
    ]


def _composite_scores(summary, scenarios, controllers):
    """Compute a 0-100 composite score per (scenario, controller).

    Within each scenario, waiting time and queue length are min-max normalized
    with lower values scoring higher, while cars cleared scores higher for
    larger values. The composite is the mean of the three normalized scores.
    """
    lookup = {
        (entry["scenario"], entry["controller"]): entry for entry in summary
    }
    scores = {}

    for scenario in scenarios:
        present = [c for c in controllers if (scenario, c) in lookup]
        if not present:
            continue

        normalized = {controller: {} for controller in present}
        for metric, higher_is_better in (
            ("avg_waiting_time", False),
            ("avg_queue_length", False),
            ("total_cars_cleared", True),
        ):
            values = {
                controller: lookup[(scenario, controller)][f"{metric}_mean"]
                for controller in present
            }
            minimum = min(values.values())
            maximum = max(values.values())
            span = maximum - minimum

            for controller, value in values.items():
                if span <= 0:
                    score = 1.0
                elif higher_is_better:
                    score = (value - minimum) / span
                else:
                    score = 1.0 - (value - minimum) / span
                normalized[controller][metric] = score

        for controller in present:
            composite = (
                sum(normalized[controller].values())
                / len(normalized[controller])
                * 100.0
            )
            scores[(scenario, controller)] = composite

    return scores


def _performance_comparison_chart(
    summary, scenarios, controllers, output_path
):
    """Draw grouped bars of the composite performance score."""
    colors = _controller_colors(controllers)
    scores = _composite_scores(summary, scenarios, controllers)
    x = np.arange(len(scenarios), dtype=float)
    n_controllers = max(len(controllers), 1)
    width = 0.8 / n_controllers

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for index, controller in enumerate(controllers):
        values = [scores.get((scenario, controller), 0.0) for scenario in scenarios]
        offset = (index - (n_controllers - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            label=controller,
            color=colors[index],
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Composite performance score (0-100, higher is better)")
    ax.set_title("Overall Performance Comparison")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(title="Controller", frameon=False)
    fig.text(
        0.5,
        -0.02,
        "Mean of min-max normalized waiting time (reversed), queue length "
        "(reversed) and cars cleared, computed within each scenario.",
        ha="center",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_charts(data_dir, figures_dir):
    """Generate all four result charts from the experiment CSV files.

    Args:
        data_dir: Directory containing the experiment result CSV files.
        figures_dir: Directory where the four PNG files are written.

    Returns:
        dict[str, Path]: Mapping from chart name (without extension) to the
        written PNG path.
    """
    rows = load_results(data_dir)
    summary = summarize_results(rows)

    scenarios = _ordered_values(
        [entry["scenario"] for entry in summary], SCENARIO_ORDER
    )
    controllers = sorted({entry["controller"] for entry in summary})

    figures_path = Path(figures_dir)
    figures_path.mkdir(parents=True, exist_ok=True)

    outputs = {}
    outputs["average_waiting_time"] = _grouped_bar_chart(
        summary,
        scenarios,
        controllers,
        "avg_waiting_time",
        "Average Waiting Time by Scenario and Controller",
        "Average waiting time (vehicle-steps per cleared car)",
        figures_path / "average_waiting_time.png",
    )
    outputs["queue_length"] = _grouped_bar_chart(
        summary,
        scenarios,
        controllers,
        "avg_queue_length",
        "Average Queue Length by Scenario and Controller",
        "Average total queue length (cars)",
        figures_path / "queue_length.png",
    )
    outputs["throughput"] = _grouped_bar_chart(
        summary,
        scenarios,
        controllers,
        "total_cars_cleared",
        "Throughput (Cars Cleared) by Scenario and Controller",
        "Cars cleared (total per run)",
        figures_path / "throughput.png",
    )
    outputs["performance_comparison"] = _performance_comparison_chart(
        summary,
        scenarios,
        controllers,
        figures_path / "performance_comparison.png",
    )
    return outputs
