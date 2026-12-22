"""Performance metrics and chart generation for the two-action model.

Owner: Seif

Updated metric definitions (issue #3):
    total_network_exits
        Vehicles that actually leave the network: A.EW local service,
        B.EW local service and B.NS local service. A->road transfers and
        road->B receipts are NOT exits and must not be counted here.
    avg_queue_length
        Mean total queue length per step across the four intersection queues
        (A.NS + A.EW + B.NS + B.EW); connecting-road occupancy is separate.
    avg_waiting_time
        Average individual vehicle waiting time when tracked by the
        environment. If individual waiting times are not tracked, this is
        reported as unavailable (``None`` / blank CSV value) rather than
        fabricating a value.
    total_transfers
        Successful A->road transfers of NS vehicles.
    total_blocked
        A.NS vehicles requested for transfer but blocked by road capacity
        (spillback). Blocked vehicles stay in A.NS.
    spillback_events
        Number of steps with blocked vehicles > 0 (distinct from total_blocked).
    coordination_events
        Number of steps where actual successful NS progression earned the
        coordination reward (never EW/EW action matching).
    coordination_reward
        Total coordination bonus awarded (``COORDINATION_BONUS`` per event).

Environment step info contract (returned by ``env.step(actions)`` as
``(next_state, arrivals, info)``):
    ``info`` is a dict containing at least:
        network_exits: int or breakdown dict (exits only, not transfers)
        transfers: int
        received: int
        blocked: int
        spillback_events: int (0 or 1 per step; derived from blocked if omitted)
        coordination_events: int (0 or 1 per step; derived if omitted)
        coordination_reward: int (optional; defaults to 4 * events)
        overflow: int (optional unaccepted arrivals)
    The environment may alternatively provide ``local_service`` as a dict of
    exit counts if ``network_exits`` is omitted.

Input CSV files (written by experiments.py into results/data/):
    baseline_results.csv, nash_equilibrium_results.csv, beliefs_results.csv
Each row is one run with required columns:
    scenario, controller, seed, total_network_exits, avg_queue_length,
    total_transfers, total_blocked, spillback_events, coordination_events
Optional numeric columns:
    avg_waiting_time (blank if not tracked), coordination_reward,
    total_received, total_overflow, steps, avg_network_exits_per_step

Output charts (results/figures/):
    average_waiting_time.png  (placeholder "not tracked" chart if unavailable)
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

from traffic.game_theory.normal_form import COORDINATION_BONUS

RESULT_FILES = (
    "baseline_results.csv",
    "nash_equilibrium_results.csv",
    "beliefs_results.csv",
)

REQUIRED_COLUMNS = (
    "scenario",
    "controller",
    "seed",
    "total_network_exits",
    "avg_queue_length",
    "total_transfers",
    "total_blocked",
    "spillback_events",
    "coordination_events",
)

OPTIONAL_NUMERIC_COLUMNS = (
    "avg_waiting_time",
    "coordination_reward",
    "total_received",
    "total_overflow",
    "steps",
    "avg_network_exits_per_step",
)

NUMERIC_COLUMNS = (
    "seed",
    "total_network_exits",
    "avg_queue_length",
    "total_transfers",
    "total_blocked",
    "spillback_events",
    "coordination_events",
) + OPTIONAL_NUMERIC_COLUMNS

SUMMARY_METRICS = (
    "total_network_exits",
    "avg_queue_length",
    "total_transfers",
    "total_blocked",
    "spillback_events",
    "coordination_events",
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


def total_queue_length(state):
    """Return the total queued vehicles at A and B (excluding road occupancy)."""
    return (
        int(state["A"]["NS"])
        + int(state["A"]["EW"])
        + int(state["B"]["NS"])
        + int(state["B"]["EW"])
    )


def _non_negative_number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return number


def _extract_network_exits(info):
    """Return network exits for one step (transfers/receipts excluded)."""
    if "network_exits" in info and info["network_exits"] is not None:
        value = info["network_exits"]
        if isinstance(value, dict):
            return sum(
                _non_negative_number(count, "network_exits")
                for count in value.values()
            )
        return _non_negative_number(value, "network_exits")
    if "local_service" in info and info["local_service"] is not None:
        value = info["local_service"]
        if isinstance(value, dict):
            return sum(
                _non_negative_number(count, "local_service")
                for count in value.values()
            )
        return _non_negative_number(value, "local_service")
    raise ValueError(
        "Each step info dict must contain 'network_exits' (or 'local_service')."
    )


def compute_run_metrics(total_queues, step_infos, waiting_times=None):
    """Compute metrics for one simulation run.

    Args:
        total_queues: Sequence of total queue lengths (four intersection
            queues) per step.
        step_infos: Sequence of per-step environment ``info`` dicts (see
            module docstring for keys). Must match ``total_queues`` length.
        waiting_times: Optional sequence of individual vehicle waiting times.
            If omitted/None, ``avg_waiting_time`` is returned as ``None``
            (unavailable) rather than estimated.

    Returns:
        dict: ``steps``, ``total_network_exits``, ``avg_queue_length``,
        ``avg_waiting_time``, ``total_transfers``, ``total_received``,
        ``total_blocked``, ``spillback_events``, ``coordination_events``,
        ``coordination_reward``, ``total_overflow`` and
        ``avg_network_exits_per_step``.
    """
    queues = [_non_negative_number(value, "total_queues") for value in total_queues]
    infos = list(step_infos)
    if not queues:
        raise ValueError("total_queues must not be empty.")
    if len(queues) != len(infos):
        raise ValueError("total_queues and step_infos must have the same length.")

    totals = {
        "total_network_exits": 0.0,
        "total_transfers": 0.0,
        "total_received": 0.0,
        "total_blocked": 0.0,
        "spillback_events": 0.0,
        "coordination_events": 0.0,
        "coordination_reward": 0.0,
        "total_overflow": 0.0,
    }

    for info in infos:
        if not isinstance(info, dict):
            raise ValueError("Each step info must be a dict.")

        totals["total_network_exits"] += _extract_network_exits(info)
        totals["total_transfers"] += _non_negative_number(
            info.get("transfers", 0), "transfers"
        )
        totals["total_received"] += _non_negative_number(
            info.get("received", 0), "received"
        )
        blocked = _non_negative_number(info.get("blocked", 0), "blocked")
        totals["total_blocked"] += blocked

        if info.get("spillback_events") is not None:
            totals["spillback_events"] += _non_negative_number(
                info["spillback_events"], "spillback_events"
            )
        else:
            totals["spillback_events"] += 1.0 if blocked > 0 else 0.0

        if info.get("coordination_events") is not None:
            coordination_events = _non_negative_number(
                info["coordination_events"], "coordination_events"
            )
        else:
            coordination_source = info.get(
                "coordination_reward", info.get("coordination", 0)
            )
            coordination_events = (
                1.0
                if _non_negative_number(
                    coordination_source, "coordination_reward"
                )
                > 0
                else 0.0
            )
        totals["coordination_events"] += coordination_events

        if info.get("coordination_reward") is not None:
            totals["coordination_reward"] += _non_negative_number(
                info["coordination_reward"], "coordination_reward"
            )
        else:
            totals["coordination_reward"] += (
                coordination_events * COORDINATION_BONUS
            )

        totals["total_overflow"] += _non_negative_number(
            info.get("overflow", 0), "overflow"
        )

    steps = len(queues)
    if waiting_times is None:
        avg_waiting_time = None
    else:
        waits = [
            _non_negative_number(value, "waiting_times")
            for value in waiting_times
        ]
        avg_waiting_time = mean(waits) if waits else None

    result = {
        "steps": steps,
        "avg_queue_length": sum(queues) / steps,
        "avg_waiting_time": avg_waiting_time,
        **totals,
        "avg_network_exits_per_step": totals["total_network_exits"] / steps,
    }
    return result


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


def _parse_optional_waiting_time(value):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in (
        "",
        "nan",
        "none",
        "n/a",
        "unavailable",
    ):
        return None
    number = _to_float(value, "avg_waiting_time")
    if not math.isfinite(number) or number < 0:
        raise ValueError("avg_waiting_time must be finite and non-negative.")
    return number


def load_results(data_dir, require_all=False):
    """Load and combine experiment CSV files from *data_dir*.

    Args:
        data_dir: Directory containing the results CSV files.
        require_all: If True, every file in ``RESULT_FILES`` must exist.

    Returns:
        list[dict]: One row per simulation run, with numeric columns converted
        to floats, ``avg_waiting_time`` as float or None, and a ``source`` key.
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
                column
                for column in REQUIRED_COLUMNS
                if column not in reader.fieldnames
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
                    if column == "avg_waiting_time":
                        row[column] = _parse_optional_waiting_time(
                            row.get(column)
                        )
                    elif column in row and row[column] not in (None, ""):
                        number = _to_float(row[column], column)
                        if not math.isfinite(number) or number < 0:
                            raise ValueError(
                                f"Column {column!r} must be finite and non-negative."
                            )
                        row[column] = number
                if "avg_waiting_time" not in row:
                    row["avg_waiting_time"] = None
                rows.append(row)

    if not rows:
        raise ValueError(f"No data rows found in result CSV files in {data_path}.")
    return rows


def summarize_results(rows, group_columns=("scenario", "controller")):
    """Aggregate run rows by scenario and controller across seeds.

    Returns a list of dicts containing group keys, ``n_seeds``, and for each
    required metric ``<metric>_mean`` / ``<metric>_std``. For the optional
    waiting time, means are computed only when values are available; otherwise
    they are ``None`` and ``n_waiting_time_values`` is 0.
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
            entry[f"{metric}_std"] = (
                stdev(values) if len(values) > 1 else 0.0
            )

        waiting_values = []
        for row in group_rows:
            value = row.get("avg_waiting_time")
            if value is None or value == "":
                continue
            parsed = _parse_optional_waiting_time(value)
            if parsed is not None:
                waiting_values.append(parsed)
        entry["n_waiting_time_values"] = len(waiting_values)
        if waiting_values:
            entry["avg_waiting_time_mean"] = mean(waiting_values)
            entry["avg_waiting_time_std"] = (
                stdev(waiting_values) if len(waiting_values) > 1 else 0.0
            )
        else:
            entry["avg_waiting_time_mean"] = None
            entry["avg_waiting_time_std"] = None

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
        f"{'Scenario':<8} {'Controller':<12} {'Seeds':>5} "
        f"{'Exits':>8} {'AvgQueue':>9} {'Wait':>8} "
        f"{'Transfers':>9} {'Blocked':>8} {'Spill':>6} {'Coord':>6}"
    )
    lines = [header, "-" * len(header)]
    for entry in summary:
        wait_mean = entry.get("avg_waiting_time_mean")
        wait_text = "n/a" if wait_mean is None else f"{wait_mean:.2f}"
        lines.append(
            f"{str(entry.get('scenario', '')):<8} "
            f"{str(entry.get('controller', '')):<12} "
            f"{int(entry['n_seeds']):>5d} "
            f"{entry['total_network_exits_mean']:>8.1f} "
            f"{entry['avg_queue_length_mean']:>9.2f} "
            f"{wait_text:>8} "
            f"{entry['total_transfers_mean']:>9.1f} "
            f"{entry['total_blocked_mean']:>8.1f} "
            f"{entry['spillback_events_mean']:>6.1f} "
            f"{entry['coordination_events_mean']:>6.1f}"
        )
    return "\n".join(lines)


def _controller_colors(controllers):
    return [
        CONTROLLER_COLORS[index % len(CONTROLLER_COLORS)]
        for index in range(len(controllers))
    ]


def _grouped_bar_chart(
    summary,
    scenarios,
    controllers,
    metric,
    title,
    ylabel,
    output_path,
):
    """Draw a grouped bar chart with mean +/- standard deviation error bars.

    Missing values (e.g. unavailable waiting time) are annotated ``n/a`` and
    no bar is drawn for them.
    """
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
        missing = []
        for scenario in scenarios:
            entry = lookup.get((scenario, controller))
            value = None if entry is None else entry.get(f"{metric}_mean")
            if value is None:
                means.append(0.0)
                errors.append(0.0)
                missing.append(True)
            else:
                means.append(value)
                errors.append(entry.get(f"{metric}_std") or 0.0)
                missing.append(False)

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
        for bar, value, is_missing in zip(bars, means, missing):
            if is_missing:
                label = "n/a"
                y_position = 0
            else:
                label = f"{value:.2f}" if abs(value) < 100 else f"{value:.0f}"
                y_position = bar.get_height()
            ax.annotate(
                label,
                xy=(bar.get_x() + bar.get_width() / 2, y_position),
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


def _unavailable_chart(output_path, title, message):
    """Write a clearly labelled placeholder chart when data is unavailable."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axis("off")
    ax.set_title(title)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=12,
        color="#444444",
        transform=ax.transAxes,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _normalize_metric(values, higher_is_better):
    minimum = min(values.values())
    maximum = max(values.values())
    span = maximum - minimum
    normalized = {}
    for controller, value in values.items():
        if span <= 0:
            score = 1.0
        elif higher_is_better:
            score = (value - minimum) / span
        else:
            score = 1.0 - (value - minimum) / span
        normalized[controller] = score
    return normalized


def _composite_scores(summary, scenarios, controllers):
    """Compute a 0-100 composite score per (scenario, controller).

    Within each scenario, min-max normalize:
      higher is better: network exits, successful transfers, coordination events
      lower is better: average queue length, blocked vehicles, spillback events
      optional lower is better: average waiting time when available for all
      controllers in that scenario.
    The composite is the mean of the normalized component scores.
    """
    lookup = {
        (entry["scenario"], entry["controller"]): entry for entry in summary
    }
    scores = {}
    required_specs = (
        ("total_network_exits", True),
        ("avg_queue_length", False),
        ("total_transfers", True),
        ("total_blocked", False),
        ("spillback_events", False),
        ("coordination_events", True),
    )

    for scenario in scenarios:
        present = [c for c in controllers if (scenario, c) in lookup]
        if not present:
            continue

        normalized = {controller: {} for controller in present}
        for metric, higher_is_better in required_specs:
            values = {
                controller: lookup[(scenario, controller)][f"{metric}_mean"]
                for controller in present
            }
            component = _normalize_metric(values, higher_is_better)
            for controller in present:
                normalized[controller][metric] = component[controller]

        waiting_values = {
            controller: lookup[(scenario, controller)].get(
                "avg_waiting_time_mean"
            )
            for controller in present
        }
        if all(value is not None for value in waiting_values.values()):
            component = _normalize_metric(waiting_values, False)
            for controller in present:
                normalized[controller]["avg_waiting_time"] = component[controller]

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
        values = [
            scores.get((scenario, controller), 0.0) for scenario in scenarios
        ]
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
        -0.03,
        "Mean of min-max normalized metrics within each scenario: network "
        "exits, transfers and coordination events (higher better); queue "
        "length, blocked vehicles and spillback events (lower better); "
        "waiting time only when tracked/available.",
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
    waiting_available = any(
        entry.get("avg_waiting_time_mean") is not None for entry in summary
    )
    if waiting_available:
        outputs["average_waiting_time"] = _grouped_bar_chart(
            summary,
            scenarios,
            controllers,
            "avg_waiting_time",
            "Average Waiting Time by Scenario and Controller",
            "Average waiting time (steps per vehicle)",
            figures_path / "average_waiting_time.png",
        )
    else:
        outputs["average_waiting_time"] = _unavailable_chart(
            figures_path / "average_waiting_time.png",
            "Average Waiting Time",
            "Not tracked by the current simulation environment.\n"
            "No value is reported rather than fabricating one.",
        )

    outputs["queue_length"] = _grouped_bar_chart(
        summary,
        scenarios,
        controllers,
        "avg_queue_length",
        "Average Queue Length by Scenario and Controller",
        "Average total queue length (vehicles, four queues)",
        figures_path / "queue_length.png",
    )
    outputs["throughput"] = _grouped_bar_chart(
        summary,
        scenarios,
        controllers,
        "total_network_exits",
        "Network Exits (Throughput) by Scenario and Controller",
        "Total vehicles exiting network per run",
        figures_path / "throughput.png",
    )
    outputs["performance_comparison"] = _performance_comparison_chart(
        summary,
        scenarios,
        controllers,
        figures_path / "performance_comparison.png",
    )
    return outputs
