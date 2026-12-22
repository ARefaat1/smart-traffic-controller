"""Smart Traffic Control — entry point.

Owner: Seif (technical lead)

One command runs the simulation and produces every metric and chart::

    python main.py
    python main.py --steps 500 --seeds 20 --output results

Agreed interfaces used by this pipeline (see README.md and issues #1-#5):
    * ``traffic.game_theory.normal_form.build_payoffs(state)`` returns two
      2x2 payoff arrays over actions ``("NS", "EW")`` for the updated shared
      example state.
    * ``traffic.game_theory.pure_nash.pure_nash(payoff_A, payoff_B, actions)``
      returns the pure Nash equilibria.
    * ``traffic.simulation.experiments.run_experiments(steps=..., seeds=...,
      output_dir=...)`` writes ``baseline_results.csv``,
      ``nash_equilibrium_results.csv`` and ``beliefs_results.csv`` into
      ``output_dir`` with the updated two-action metric columns.
    * ``traffic.simulation.metrics.generate_charts(data_dir, figures_dir)``
      writes the four result charts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from traffic.game_theory.normal_form import ACTIONS, build_payoffs
from traffic.game_theory.plots import GAME_THEORY_CHART_FILES, generate_game_theory_plots
from traffic.game_theory.pure_nash import pure_nash
from traffic.simulation import metrics

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"

SHARED_EXAMPLE_STATE = {
    "A": {"NS": 6, "EW": 4},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 2,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}


def analyze_shared_example():
    """Return the shared example payoffs and pure Nash equilibria."""
    payoff_A, payoff_B = build_payoffs(SHARED_EXAMPLE_STATE)
    equilibria = pure_nash(payoff_A, payoff_B, actions=ACTIONS)
    return payoff_A, payoff_B, equilibria


def _get_run_experiments():
    """Return the experiment runner, with a clear error while it is a placeholder."""
    from traffic.simulation import experiments

    runner = getattr(experiments, "run_experiments", None)
    if not callable(runner):
        raise NotImplementedError(
            "traffic.simulation.experiments.run_experiments is not implemented "
            "yet (owner: Mazen). Expected signature: "
            "run_experiments(steps=..., seeds=..., output_dir=...)."
        )
    return runner


def _resolve_output_dir(output_dir):
    if output_dir is None:
        return DEFAULT_OUTPUT_DIR
    path = Path(output_dir)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def run_pipeline(steps=500, seeds=20, output_dir=None):
    """Run the complete simulation pipeline and write all results and charts.

    Args:
        steps: Number of time steps per simulation run.
        seeds: Number of random seeds per scenario and controller.
        output_dir: Base output directory. Defaults to ``results/`` in the
            project root. ``data/`` and ``figures/`` are created inside it.

    Returns:
        dict: Paths to the output directories, CSV files and charts, plus the
        shared example pure Nash equilibria.
    """
    if steps <= 0:
        raise ValueError("steps must be a positive integer.")
    if seeds <= 0:
        raise ValueError("seeds must be a positive integer.")

    base_dir = _resolve_output_dir(output_dir)
    data_dir = base_dir / "data"
    figures_dir = base_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    payoff_A, payoff_B, equilibria = analyze_shared_example()
    print("Shared example payoff matrix for A:")
    print(payoff_A)
    print("Shared example payoff matrix for B:")
    print(payoff_B)
    print("Shared example pure Nash equilibria:", equilibria)

    run_experiments = _get_run_experiments()
    run_experiments(steps=steps, seeds=seeds, output_dir=str(data_dir))

    data_files = {name: data_dir / name for name in metrics.RESULT_FILES}
    missing = [name for name, path in data_files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "experiments.run_experiments did not create required CSV file(s): "
            + ", ".join(missing)
        )

    rows = metrics.load_results(data_dir, require_all=True)
    summary = metrics.summarize_results(rows)
    charts = metrics.generate_charts(data_dir, figures_dir)
    gt_charts = generate_game_theory_plots(figures_dir)

    missing_charts = [
        name
        for name in (*metrics.CHART_FILES, *GAME_THEORY_CHART_FILES)
        if not (figures_dir / name).is_file()
    ]
    if missing_charts:
        raise FileNotFoundError(
            "Plot generation did not create required chart(s): "
            + ", ".join(missing_charts)
        )

    print(
        f"Simulated {len(rows)} runs across {len(summary)} "
        "scenario/controller groups."
    )
    print(metrics.format_summary_table(summary))
    print(f"Results CSV files written to {data_dir}")
    print(f"Charts written to {figures_dir}")
    for name in (*metrics.CHART_FILES, *GAME_THEORY_CHART_FILES):
        print(f"  - {figures_dir / name}")

    all_charts = {name: figures_dir / name for name in metrics.CHART_FILES}
    all_charts.update(gt_charts)
    return {
        "output_dir": base_dir,
        "data_dir": data_dir,
        "figures_dir": figures_dir,
        "data_files": data_files,
        "charts": all_charts,
        "nash_equilibrium": {
            "payoff_A": payoff_A,
            "payoff_B": payoff_B,
            "pure_nash": equilibria,
        },
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run the smart traffic simulation and produce every metric and chart."
        )
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="Time steps per simulation run (default: 500).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=20,
        help="Random seeds per scenario and controller (default: 20).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Base output directory (default: results/ in the project root).",
    )
    return parser


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        result = run_pipeline(
            steps=args.steps,
            seeds=args.seeds,
            output_dir=args.output,
        )
    except NotImplementedError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Done. Outputs are in {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
