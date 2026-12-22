"""Tests for performance metrics and chart generation (two-action model).

Owner: Seif
"""

import csv

import pytest

from traffic.simulation import metrics


def _make_row(
    scenario,
    controller,
    seed,
    exits,
    queue,
    transfers,
    blocked,
    spillback,
    coordination,
    waiting=None,
):
    row = {
        "scenario": scenario,
        "controller": controller,
        "seed": seed,
        "total_network_exits": exits,
        "avg_queue_length": queue,
        "total_transfers": transfers,
        "total_blocked": blocked,
        "spillback_events": spillback,
        "coordination_events": coordination,
    }
    if waiting is not None:
        row["avg_waiting_time"] = waiting
    return row


def _write_csv(path, rows):
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sample_rows(include_waiting=False):
    rows = [
        _make_row("Light", "fixed_time", 1, 100, 2.0, 20, 5, 3, 2,
                  waiting=1.5 if include_waiting else None),
        _make_row("Light", "fixed_time", 2, 96, 2.4, 18, 6, 4, 2,
                  waiting=1.7 if include_waiting else None),
        _make_row("Light", "random", 1, 80, 3.1, 12, 12, 8, 1,
                  waiting=2.5 if include_waiting else None),
        _make_row("Heavy", "fixed_time", 1, 150, 8.0, 30, 20, 10, 4,
                  waiting=4.0 if include_waiting else None),
        _make_row("Heavy", "random", 1, 140, 9.0, 25, 25, 12, 3,
                  waiting=5.0 if include_waiting else None),
        _make_row("Uneven", "fixed_time", 1, 120, 5.0, 22, 10, 6, 3,
                  waiting=3.0 if include_waiting else None),
        _make_row("Uneven", "random", 1, 110, 6.0, 16, 18, 9, 2,
                  waiting=3.8 if include_waiting else None),
    ]
    return rows


def test_total_queue_length_excludes_road_occupancy():
    state = {
        "A": {"NS": 6, "EW": 4},
        "B": {"NS": 2, "EW": 5},
        "road_occupancy": 2,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    assert metrics.total_queue_length(state) == 17


def test_compute_run_metrics_accounting():
    step_infos = [
        {
            "network_exits": 3,
            "transfers": 4,
            "received": 2,
            "blocked": 1,
            "spillback_events": 1,
            "coordination_events": 0,
            "coordination_reward": 0,
        },
        {
            "network_exits": 5,
            "transfers": 0,
            "received": 0,
            "blocked": 0,
            "spillback_events": 0,
            "coordination_events": 1,
            "coordination_reward": 4,
        },
    ]
    result = metrics.compute_run_metrics([10, 8], step_infos)

    assert result["steps"] == 2
    assert result["avg_queue_length"] == pytest.approx(9.0)
    assert result["avg_waiting_time"] is None  # not tracked -> unavailable
    assert result["total_network_exits"] == pytest.approx(8.0)
    assert result["total_transfers"] == pytest.approx(4.0)
    assert result["total_received"] == pytest.approx(2.0)
    assert result["total_blocked"] == pytest.approx(1.0)
    assert result["spillback_events"] == pytest.approx(1.0)
    assert result["coordination_events"] == pytest.approx(1.0)
    assert result["coordination_reward"] == pytest.approx(4.0)
    assert result["avg_network_exits_per_step"] == pytest.approx(4.0)


def test_network_exits_exclude_transfers_and_receipts():
    info = {
        "network_exits": 5,
        "transfers": 10,
        "received": 10,
        "blocked": 0,
        "spillback_events": 0,
        "coordination_events": 1,
    }
    result = metrics.compute_run_metrics([3], [info])
    assert result["total_network_exits"] == 5.0
    assert result["total_transfers"] == 10.0
    assert result["total_received"] == 10.0


def test_compute_run_metrics_supports_local_service_breakdown():
    info = {
        "local_service": {"A_EW": 4, "B_NS": 2, "B_EW": 5},
        "transfers": 6,
        "received": 2,
    }
    result = metrics.compute_run_metrics([3], [info])
    assert result["total_network_exits"] == 11.0
    assert result["total_transfers"] == 6.0


def test_compute_run_metrics_derives_spillback_and_coordination():
    info = {
        "network_exits": 0,
        "transfers": 0,
        "received": 0,
        "blocked": 2,
        "coordination_reward": 4,
    }
    result = metrics.compute_run_metrics([5], [info])
    assert result["total_blocked"] == 2.0
    assert result["spillback_events"] == 1.0
    assert result["coordination_events"] == 1.0
    assert result["coordination_reward"] == 4.0


def test_compute_run_metrics_with_tracked_waiting_times():
    info = {
        "network_exits": 5,
        "transfers": 0,
        "received": 0,
        "blocked": 0,
        "spillback_events": 0,
        "coordination_events": 0,
    }
    result = metrics.compute_run_metrics([1], [info], waiting_times=[1, 2, 3])
    assert result["avg_waiting_time"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    "queues, infos, waiting",
    [
        ([], [], None),
        ([1, 2], [{"network_exits": 1}], None),
        ([-1], [{"network_exits": 1}], None),
        ([1], [{}], None),
        ([1], [{"network_exits": -1}], None),
        ([1], [{"network_exits": 1, "blocked": -1}], None),
        ([1], [{"network_exits": 1}], [-1]),
    ],
)
def test_compute_run_metrics_rejects_invalid_input(queues, infos, waiting):
    with pytest.raises(ValueError):
        metrics.compute_run_metrics(queues, infos, waiting_times=waiting)


def test_summarize_results_aggregates_and_orders():
    summary = metrics.summarize_results(_sample_rows())

    assert [entry["scenario"] for entry in summary[:2]] == ["Light", "Light"]
    light_fixed = next(
        entry
        for entry in summary
        if entry["scenario"] == "Light" and entry["controller"] == "fixed_time"
    )
    assert light_fixed["n_seeds"] == 2
    assert light_fixed["total_network_exits_mean"] == pytest.approx(98.0)
    assert light_fixed["total_network_exits_std"] == pytest.approx(
        2.828427, rel=1e-5
    )
    assert light_fixed["avg_waiting_time_mean"] is None
    assert light_fixed["n_waiting_time_values"] == 0

    scenario_order = [entry["scenario"] for entry in summary]
    assert scenario_order == sorted(
        scenario_order, key=lambda name: ("Light", "Heavy", "Uneven").index(name)
    )


def test_summarize_results_includes_waiting_time_when_available():
    summary = metrics.summarize_results(_sample_rows(include_waiting=True))
    light_fixed = next(
        entry
        for entry in summary
        if entry["scenario"] == "Light" and entry["controller"] == "fixed_time"
    )
    assert light_fixed["avg_waiting_time_mean"] == pytest.approx(1.6)
    assert light_fixed["n_waiting_time_values"] == 2


def test_load_results_reads_new_schema_and_blank_waiting_time(tmp_path):
    rows = _sample_rows()
    rows[0]["avg_waiting_time"] = ""
    rows[1]["avg_waiting_time"] = "1.25"
    _write_csv(tmp_path / "baseline_results.csv", rows[:3])
    _write_csv(tmp_path / "nash_equilibrium_results.csv", rows[3:4])
    _write_csv(tmp_path / "beliefs_results.csv", rows[4:5])

    loaded = metrics.load_results(tmp_path, require_all=True)

    assert len(loaded) == 5
    assert {row["source"] for row in loaded} == set(metrics.RESULT_FILES)
    assert loaded[0]["avg_waiting_time"] is None
    assert loaded[1]["avg_waiting_time"] == pytest.approx(1.25)
    assert loaded[2]["avg_waiting_time"] is None  # column absent in that file
    assert all(isinstance(row["total_network_exits"], float) for row in loaded)


def test_load_results_requires_all_files_when_requested(tmp_path):
    _write_csv(tmp_path / "baseline_results.csv", _sample_rows())
    with pytest.raises(FileNotFoundError):
        metrics.load_results(tmp_path, require_all=True)


def test_load_results_rejects_missing_columns(tmp_path):
    rows = [{"scenario": "Light", "controller": "fixed_time", "seed": 1}]
    _write_csv(tmp_path / "baseline_results.csv", rows)
    with pytest.raises(ValueError):
        metrics.load_results(tmp_path)


def test_format_summary_table_shows_unavailable_waiting_time():
    summary = metrics.summarize_results(_sample_rows())
    table = metrics.format_summary_table(summary)
    assert "n/a" in table
    assert "fixed_time" in table and "random" in table
    assert "Exits" in table and "Transfers" in table and "Blocked" in table


def test_generate_charts_without_waiting_time_creates_placeholder(tmp_path):
    data_dir = tmp_path / "data"
    figures_dir = tmp_path / "figures"
    data_dir.mkdir()
    rows = _sample_rows()
    _write_csv(data_dir / "baseline_results.csv", rows[:3])
    _write_csv(data_dir / "nash_equilibrium_results.csv", rows[3:5])
    _write_csv(data_dir / "beliefs_results.csv", rows[5:])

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


def test_generate_charts_with_waiting_time(tmp_path):
    data_dir = tmp_path / "data"
    figures_dir = tmp_path / "figures"
    data_dir.mkdir()
    rows = _sample_rows(include_waiting=True)
    _write_csv(data_dir / "baseline_results.csv", rows[:3])
    _write_csv(data_dir / "nash_equilibrium_results.csv", rows[3:5])
    _write_csv(data_dir / "beliefs_results.csv", rows[5:])

    outputs = metrics.generate_charts(data_dir, figures_dir)

    assert all(path.is_file() for path in outputs.values())


def test_generate_charts_without_data_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        metrics.generate_charts(tmp_path, tmp_path / "figures")


def test_composite_scores_reflect_transfers_blocked_spillback_coordination():
    rows = [
        _make_row("Light", "good", 1, 100, 2.0, 30, 0, 0, 5),
        _make_row("Light", "bad", 1, 100, 2.0, 5, 10, 8, 0),
    ]
    summary = metrics.summarize_results(rows)
    scores = metrics._composite_scores(summary, ["Light"], ["bad", "good"])

    assert scores[("Light", "good")] > scores[("Light", "bad")]
    assert scores[("Light", "good")] == pytest.approx(100.0)


def test_composite_scores_ignore_waiting_when_unavailable():
    rows = [
        _make_row("Light", "fixed_time", 1, 100, 2.0, 20, 5, 3, 2),
        _make_row("Light", "random", 1, 80, 3.0, 10, 10, 6, 1),
    ]
    summary = metrics.summarize_results(rows)
    scores = metrics._composite_scores(
        summary, ["Light"], ["fixed_time", "random"]
    )
    assert scores[("Light", "fixed_time")] > scores[("Light", "random")]
