"""End-to-end integration tests.

Owner: Seif

The experiment runner (owned by Mazen) is still a placeholder while the team
works in parallel, so these tests inject a fake ``run_experiments`` that follows
the agreed contract: it writes the three CSV files into ``output_dir``. This
verifies the one-command orchestration, CSV schema checks, metrics aggregation
and all four chart outputs without depending on unfinished teammate modules.
"""

import csv

import pytest

import main
from traffic.simulation import experiments


def _fake_rows(seeds):
    scenario_base = {"Light": 1.0, "Heavy": 3.0, "Uneven": 2.0}
    controllers = {
        "fixed_time": ("baseline_results.csv", 1.0),
        "random": ("baseline_results.csv", 1.3),
        "game_theory": ("game_theory_results.csv", 0.9),
        "learning": ("learning_results.csv", 0.8),
    }
    rows_by_file = {name: [] for name in main.metrics.RESULT_FILES}

    for scenario, base in scenario_base.items():
        for controller, (filename, factor) in controllers.items():
            for seed in range(1, seeds + 1):
                offset = (seed % 3) * 0.05
                waiting = base * factor + offset
                rows_by_file[filename].append(
                    {
                        "scenario": scenario,
                        "controller": controller,
                        "seed": seed,
                        "avg_waiting_time": f"{waiting:.6f}",
                        "avg_queue_length": f"{waiting * 2.5:.6f}",
                        "total_cars_cleared": f"{1000.0 / (1.0 + waiting):.6f}",
                    }
                )
    return rows_by_file


def _make_fake_runner(calls):
    def fake_run_experiments(steps, seeds, output_dir):
        calls.append({"steps": steps, "seeds": seeds, "output_dir": output_dir})
        rows_by_file = _fake_rows(seeds)
        for filename, rows in rows_by_file.items():
            with (main.Path(output_dir) / filename).open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

    return fake_run_experiments


def test_shared_example_analysis_matches_plan():
    payoff_A, payoff_B, equilibria = main.analyze_shared_example()

    assert payoff_A.shape == (3, 3)
    assert payoff_B.shape == (3, 3)
    assert equilibria == [("NS", "NS"), ("EW", "EW")]


def test_run_pipeline_produces_all_data_and_charts_with_mocked_experiments(
    tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        experiments,
        "run_experiments",
        _make_fake_runner(calls),
        raising=False,
    )

    result = main.run_pipeline(
        steps=10, seeds=3, output_dir=str(tmp_path / "results")
    )

    data_dir = tmp_path / "results" / "data"
    figures_dir = tmp_path / "results" / "figures"

    assert calls == [
        {"steps": 10, "seeds": 3, "output_dir": str(data_dir)}
    ]
    assert result["output_dir"] == tmp_path / "results"
    assert result["game_theory"]["pure_nash"] == [("NS", "NS"), ("EW", "EW")]

    expected_rows = {
        "baseline_results.csv": 2 * 3 * 3,
        "game_theory_results.csv": 1 * 3 * 3,
        "learning_results.csv": 1 * 3 * 3,
    }
    for filename, expected_count in expected_rows.items():
        path = data_dir / filename
        assert path.is_file()
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == expected_count
        assert set(main.metrics.REQUIRED_COLUMNS).issubset(rows[0].keys())

    for filename in main.metrics.CHART_FILES:
        chart = figures_dir / filename
        assert chart.is_file()
        assert chart.stat().st_size > 0
        assert chart.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_main_cli_one_command(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        experiments,
        "run_experiments",
        _make_fake_runner(calls),
        raising=False,
    )

    output_dir = tmp_path / "cli-results"
    exit_code = main.main(
        ["--steps", "5", "--seeds", "2", "--output", str(output_dir)]
    )

    assert exit_code == 0
    assert len(calls) == 1
    assert calls[0]["steps"] == 5
    assert calls[0]["seeds"] == 2
    for filename in main.metrics.RESULT_FILES:
        assert (output_dir / "data" / filename).is_file()
    for filename in main.metrics.CHART_FILES:
        assert (output_dir / "figures" / filename).is_file()


def test_parse_args_defaults():
    args = main.parse_args([])
    assert args.steps == 500
    assert args.seeds == 20
    assert args.output is None


def test_pipeline_rejects_non_positive_steps_or_seeds(tmp_path):
    with pytest.raises(ValueError):
        main.run_pipeline(steps=0, seeds=1, output_dir=str(tmp_path))
    with pytest.raises(ValueError):
        main.run_pipeline(steps=1, seeds=0, output_dir=str(tmp_path))
