"""Tests for performance metrics and chart generation.

Owner: Seif
"""

import csv

import pytest

from traffic.simulation import metrics


def _write_csv(path, rows):
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sample_rows():
    return [
        {
            "scenario": "Light",
            "controller": "fixed_time",
            "seed": 1,
            "avg_waiting_time": 1.0,
            "avg_queue_length": 2.0,
            "total_cars_cleared": 100.0,
        },
        {
            "scenario": "Light",
            "controller": "fixed_time",
            "seed": 2,
            "avg_waiting_time": 1.4,
            "avg_queue_length": 2.4,
            "total_cars_cleared": 96.0,
        },
        {
            "scenario": "Light",
            "controller": "random",
            "seed": 1,
            "avg_waiting_time": 1.8,
            "avg_queue_length": 3.1,
            "total_cars_cleared": 80.0,
        },
        {
            "scenario": "Heavy",
            "controller": "fixed_time",
            "seed": 1,
            "avg_waiting_time": 3.0,
            "avg_queue_length": 8.0,
            "total_cars_cleared": 150.0,
        },
        {
            "scenario": "Heavy",
            "controller": "random",
            "seed": 1,
            "avg_waiting_time": 4.0,
            "avg_queue_length": 9.0,
            "total_cars_cleared": 140.0,
        },
        {
            "scenario": "Uneven",
            "controller": "fixed_time",
            "seed": 1,
            "avg_waiting_time": 2.5,
            "avg_queue_length": 5.0,
            "total_cars_cleared": 120.0,
        },
        {
            "scenario": "Uneven",
            "controller": "random",
            "seed": 1,
            "avg_waiting_time": 3.5,
            "avg_queue_length": 6.0,
            "total_cars_cleared": 110.0,
        },
    ]


def test_compute_run_metrics_formulas():
    result = metrics.compute_run_metrics(
        total_queues=[10, 6, 2],
        total_cleared=[0, 4, 4],
    )

    assert result["steps"] == 3
    assert result["avg_queue_length"] == pytest.approx(6.0)
    assert result["avg_waiting_time"] == pytest.approx(18.0 / 8.0)
    assert result["total_cars_cleared"] == pytest.approx(8.0)
    assert result["avg_cars_cleared_per_step"] == pytest.approx(8.0 / 3.0)


def test_compute_run_metrics_handles_zero_cleared():
    assert metrics.compute_run_metrics([0, 0], [0, 0])["avg_waiting_time"] == 0.0
    result = metrics.compute_run_metrics([5, 7], [0, 0])
    assert result["avg_waiting_time"] == pytest.approx(12.0)
    assert result["total_cars_cleared"] == 0.0


@pytest.mark.parametrize(
    "queues, cleared",
    [
        ([], []),
        ([1, 2], [1]),
        ([-1], [1]),
        ([1], [-1]),
        ([float("nan")], [1]),
    ],
)
def test_compute_run_metrics_rejects_invalid_input(queues, cleared):
    with pytest.raises(ValueError):
        metrics.compute_run_metrics(queues, cleared)


def test_summarize_results_aggregates_and_orders():
    summary = metrics.summarize_results(_sample_rows())

    assert [entry["scenario"] for entry in summary[:2]] == ["Light", "Light"]
    light_fixed = next(
        entry
        for entry in summary
        if entry["scenario"] == "Light" and entry["controller"] == "fixed_time"
    )
    assert light_fixed["n_seeds"] == 2
    assert light_fixed["avg_waiting_time_mean"] == pytest.approx(1.2)
    assert light_fixed["avg_waiting_time_std"] == pytest.approx(0.2828427, rel=1e-5)
    assert light_fixed["total_cars_cleared_mean"] == pytest.approx(98.0)

    scenario_order = [entry["scenario"] for entry in summary]
    assert scenario_order == sorted(
        scenario_order, key=lambda name: ("Light", "Heavy", "Uneven").index(name)
    )


def test_load_results_reads_all_files_and_converts_numbers(tmp_path):
    _write_csv(tmp_path / "baseline_results.csv", _sample_rows()[:2])
    _write_csv(tmp_path / "game_theory_results.csv", _sample_rows()[2:3])
    _write_csv(tmp_path / "learning_results.csv", _sample_rows()[3:4])

    rows = metrics.load_results(tmp_path, require_all=True)

    assert len(rows) == 4
    assert {row["source"] for row in rows} == set(metrics.RESULT_FILES)
    assert all(isinstance(row["avg_waiting_time"], float) for row in rows)


def test_load_results_requires_all_files_when_requested(tmp_path):
    _write_csv(tmp_path / "baseline_results.csv", _sample_rows())

    with pytest.raises(FileNotFoundError):
        metrics.load_results(tmp_path, require_all=True)


def test_load_results_rejects_missing_columns(tmp_path):
    rows = [{"scenario": "Light", "controller": "fixed_time", "seed": 1}]
    _write_csv(tmp_path / "baseline_results.csv", rows)

    with pytest.raises(ValueError):
        metrics.load_results(tmp_path)


def test_generate_charts_creates_all_figures(tmp_path):
    data_dir = tmp_path / "data"
    figures_dir = tmp_path / "figures"
    data_dir.mkdir()
    rows = _sample_rows()
    _write_csv(data_dir / "baseline_results.csv", rows[:3])
    _write_csv(data_dir / "game_theory_results.csv", rows[3:5])
    _write_csv(data_dir / "learning_results.csv", rows[5:])

    outputs = metrics.generate_charts(data_dir, figures_dir)

    assert set(outputs) == {
        "average_waiting_time",
        "queue_length",
        "throughput",
        "performance_comparison",
    }
    for name in metrics.CHART_FILES:
        path = figures_dir / name
        assert path.is_file()
        assert path.stat().st_size > 0
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_generate_charts_without_data_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        metrics.generate_charts(tmp_path, tmp_path / "figures")


def test_format_summary_table():
    summary = metrics.summarize_results(_sample_rows())
    table = metrics.format_summary_table(summary)

    assert "Scenario" in table and "Controller" in table
    assert "fixed_time" in table and "random" in table
    assert "Light" in table and "Heavy" in table and "Uneven" in table


def test_composite_scores_rank_better_metrics_higher():
    summary = metrics.summarize_results(_sample_rows())
    scores = metrics._composite_scores(
        summary, ["Light", "Heavy", "Uneven"], ["fixed_time", "random"]
    )

    # fixed_time is better on every metric in every scenario in the sample.
    assert scores[("Light", "fixed_time")] > scores[("Light", "random")]
    assert scores[("Heavy", "fixed_time")] > scores[("Heavy", "random")]
    assert scores[("Uneven", "fixed_time")] > scores[("Uneven", "random")]
