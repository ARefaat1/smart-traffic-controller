"""End-to-end integration tests for the updated two-action design.

Owner: Seif

These integration tests use the real two-action environment and controllers
and also inject a fake ``run_experiments`` into the pipeline to verify the
one-command orchestration. They check metric accounting, conservation/capacity
invariants, seeded reproducibility, absence of ``RED``, controller comparison
and generation of every required CSV and chart.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

import main
from traffic.environment.environment import TrafficEnvironment
from traffic.game_theory.normal_form import (
    ACTIONS,
    COORDINATION_BONUS,
    GREEN_CAPACITY,
    build_payoffs,
)
from traffic.game_theory.pure_nash import pure_nash
from traffic.simulation import experiments, metrics

SCENARIOS = {
    "Light": {"NS": 1.0, "EW": 1.0},
    "Heavy": {"NS": 2.5, "EW": 2.5},
    "Uneven": {"NS": 4.0, "EW": 1.0},
}

INITIAL_STATE = {
    "A": {"NS": 0, "EW": 0},
    "B": {"NS": 0, "EW": 0},
    "road_occupancy": 0,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

SHARED_STATE = {
    "A": {"NS": 6, "EW": 4},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 2,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

EXPECTED_A = np.array([[10.0, 0.0], [4.0, 4.0]])
EXPECTED_B = np.array([[8.0, 5.0], [4.0, 5.0]])


# Integration tests exercise the real environment implementation.
TrafficEnvironment = TrafficEnvironment


def _state_total(state):
    return (
        metrics.total_queue_length(state) + state["road_occupancy"]
    )


def _choose_fixed_time(step_index):
    action = "NS" if (step_index // 5) % 2 == 0 else "EW"
    return {"A": action, "B": action}


def _choose_random(rng):
    return {
        "A": ACTIONS[int(rng.integers(0, 2))],
        "B": ACTIONS[int(rng.integers(0, 2))],
    }


def _choose_nash_equilibrium(state):
    payoff_A, payoff_B = build_payoffs(state)
    equilibria = pure_nash(payoff_A, payoff_B)
    if equilibria:
        action_A, action_B = equilibria[0]
        return {"A": action_A, "B": action_B}
    return {
        "A": "NS" if state["A"]["NS"] >= state["A"]["EW"] else "EW",
        "B": "NS" if state["B"]["NS"] >= state["B"]["EW"] else "EW",
    }


def _choose_learning(state):
    return {
        "A": "NS" if state["A"]["NS"] >= state["A"]["EW"] else "EW",
        "B": "NS" if state["B"]["NS"] + state["road_occupancy"] >= state["B"]["EW"] else "EW",
    }


def _run_controller(scenario, controller, seed, steps):
    env = TrafficEnvironment(
        INITIAL_STATE, arrival_rates=SCENARIOS[scenario], seed=seed
    )
    rng = np.random.default_rng(seed + 1000)
    total_queues = []
    step_infos = []
    state = {**INITIAL_STATE, "A": dict(INITIAL_STATE["A"]), "B": dict(INITIAL_STATE["B"])}
    for step_index in range(steps):
        if controller == "fixed_time":
            actions = _choose_fixed_time(step_index)
        elif controller == "random":
            actions = _choose_random(rng)
        elif controller == "nash_equilibrium":
            actions = _choose_nash_equilibrium(state)
        elif controller == "beliefs":
            actions = _choose_learning(state)
        else:
            raise ValueError(controller)
        assert set(actions.values()).issubset(ACTIONS)
        state, arrivals, info = env.step(actions)
        total_queues.append(metrics.total_queue_length(state))
        step_infos.append(info)
    run_metrics = metrics.compute_run_metrics(total_queues, step_infos)
    row = {
        "scenario": scenario,
        "controller": controller,
        "seed": seed,
        **{
            key: run_metrics[key]
            for key in (
                "total_network_exits",
                "avg_queue_length",
                "total_transfers",
                "total_blocked",
                "spillback_events",
                "coordination_events",
                "coordination_reward",
            )
        },
        "avg_waiting_time": "",
    }
    return row


def _make_fake_runner(calls):
    controllers = {
        "fixed_time": "baseline_results.csv",
        "random": "baseline_results.csv",
        "nash_equilibrium": "nash_equilibrium_results.csv",
        "beliefs": "beliefs_results.csv",
    }

    def fake_run_experiments(steps, seeds, output_dir):
        calls.append({"steps": steps, "seeds": seeds, "output_dir": output_dir})
        rows_by_file = {name: [] for name in metrics.RESULT_FILES}
        for scenario in SCENARIOS:
            for controller, filename in controllers.items():
                for seed in range(1, seeds + 1):
                    rows_by_file[filename].append(
                        _run_controller(scenario, controller, seed, steps)
                    )
        for filename, rows in rows_by_file.items():
            fieldnames = [
                "scenario",
                "controller",
                "seed",
                "total_network_exits",
                "avg_queue_length",
                "total_transfers",
                "total_blocked",
                "spillback_events",
                "coordination_events",
                "coordination_reward",
                "avg_waiting_time",
            ]
            with (Path(output_dir) / filename).open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

    return fake_run_experiments


def test_shared_example_analysis_matches_updated_issue():
    payoff_A, payoff_B, equilibria = main.analyze_shared_example()

    np.testing.assert_allclose(payoff_A, EXPECTED_A)
    np.testing.assert_allclose(payoff_B, EXPECTED_B)
    assert equilibria == [("NS", "NS"), ("EW", "EW")]


def test_no_red_action_anywhere():
    assert ACTIONS == ("NS", "EW")
    assert "RED" not in ACTIONS
    with pytest.raises(ValueError):
        pure_nash([[1, 2], [3, 4]], [[1, 2], [3, 4]], actions=("NS", "RED"))
    with pytest.raises(ValueError):
        pure_nash(np.zeros((3, 3)), np.zeros((3, 3)))
    env = TrafficEnvironment(INITIAL_STATE)
    with pytest.raises(ValueError):
        env.step({"A": "RED", "B": "NS"})
    with pytest.raises(ValueError):
        env.step({"A": "NS", "B": "RED"})


def test_reference_environment_conservation_and_capacity_limits():
    env = TrafficEnvironment(
        INITIAL_STATE, arrival_rates={"NS": 4.0, "EW": 1.0}, seed=7
    )
    rng = np.random.default_rng(123)
    state = INITIAL_STATE
    for _ in range(100):
        before = _state_total(state)
        actions = _choose_random(rng)
        next_state, arrivals, info = env.step(actions)
        total_arrivals = sum(arrivals["A"].values()) + sum(
            arrivals["B"].values()
        )
        after = _state_total(next_state)
        assert before + total_arrivals == (
            after + info["network_exits"] + info["overflow"]
        )
        assert 0 <= next_state["road_occupancy"] <= next_state["road_capacity"]
        assert 0 <= next_state["B"]["NS"] <= next_state["B_queue_capacity"]
        for intersection in ("A", "B"):
            for direction in ("NS", "EW"):
                assert next_state[intersection][direction] >= 0
        state = next_state


def test_reference_environment_spillback_backpressure_and_accounting():
    # Road full spillback with B choosing EW.
    state = {
        "A": {"NS": 6, "EW": 0},
        "B": {"NS": 0, "EW": 0},
        "road_occupancy": 6,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    env = TrafficEnvironment(state)
    next_state, arrivals, info = env.step({"A": "NS", "B": "EW"})
    assert info["blocked"] == 6
    assert info["transfers"] == 0
    assert info["received"] == 0
    assert info["spillback_events"] == 1
    assert info["network_exits"] == 0
    assert info["coordination_events"] == 0
    assert next_state["A"]["NS"] == 6  # blocked vehicles stay in A.NS
    assert next_state["road_occupancy"] == 6

    # B queue full backpressure: B EW cannot receive from road.
    state2 = {
        "A": {"NS": 6, "EW": 0},
        "B": {"NS": 6, "EW": 0},
        "road_occupancy": 6,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    env2 = TrafficEnvironment(state2)
    next_state2, _, info2 = env2.step({"A": "NS", "B": "EW"})
    assert info2["received"] == 0
    assert info2["blocked"] == 6
    assert next_state2["road_occupancy"] == 6

    # B NS serves its queue, frees space and receives from the road; A transfers.
    env3 = TrafficEnvironment(state2)
    next_state3, _, info3 = env3.step({"A": "NS", "B": "NS"})
    assert info3["served_B_NS"] == 6
    assert info3["received"] == 6
    assert info3["transfers"] == 6
    assert info3["blocked"] == 0
    assert info3["coordination_events"] == 1
    assert info3["coordination_reward"] == COORDINATION_BONUS
    assert next_state3["road_occupancy"] == 6


def test_metrics_mutually_exclusive_accounting_and_coordination():
    # Shared example state with actions (NS, EW) and no arrivals:
    # B.EW serves 5 exits, A transfers 4, blocks 2; transfers are not exits.
    env = TrafficEnvironment(SHARED_STATE)
    next_state, _, info = env.step({"A": "NS", "B": "EW"})
    assert info["network_exits"] == 5
    assert info["transfers"] == 4
    assert info["blocked"] == 2
    assert info["spillback_events"] == 1
    assert info["coordination_events"] == 0
    assert next_state["A"]["NS"] == 2  # 6 - 4 transferred; 2 blocked stay

    run = metrics.compute_run_metrics(
        [metrics.total_queue_length(next_state)], [info]
    )
    assert run["total_network_exits"] == 5.0  # excludes 4 transfers
    assert run["total_transfers"] == 4.0
    assert run["total_blocked"] == 2.0
    assert run["spillback_events"] == 1.0
    assert run["coordination_events"] == 0.0

    # Actual NS progression earns coordination only when both choose NS.
    ns_state = {
        "A": {"NS": 6, "EW": 0},
        "B": {"NS": 0, "EW": 0},
        "road_occupancy": 0,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    env2 = TrafficEnvironment(ns_state)
    next_state2, _, info2 = env2.step({"A": "NS", "B": "NS"})
    assert info2["transfers"] == 6
    assert info2["coordination_events"] == 1
    assert info2["coordination_reward"] == 4
    assert info2["network_exits"] == 0  # transfer is not an exit
    run2 = metrics.compute_run_metrics(
        [metrics.total_queue_length(next_state2)], [info2]
    )
    assert run2["total_network_exits"] == 0.0
    assert run2["coordination_events"] == 1.0
    assert run2["coordination_reward"] == 4.0

    # EW/EW never earns coordination even with road traffic present.
    ew_state = {**SHARED_STATE, "road_occupancy": 4}
    env3 = TrafficEnvironment(ew_state)
    _, _, info3 = env3.step({"A": "EW", "B": "EW"})
    assert info3["coordination_events"] == 0
    assert info3["coordination_reward"] == 0
    assert info3["transfers"] == 0
    assert info3["received"] == 0
    assert info3["network_exits"] == 9  # A.EW 4 + B.EW 5


def test_seeded_reproducibility_500_step_run():
    def run(seed):
        env = TrafficEnvironment(
            INITIAL_STATE, arrival_rates=SCENARIOS["Heavy"], seed=seed
        )
        state = INITIAL_STATE
        trace = []
        for step_index in range(500):
            actions = (
                _choose_fixed_time(step_index)
                if step_index % 2 == 0
                else _choose_nash_equilibrium(state)
            )
            state, arrivals, info = env.step(actions)
            trace.append((state["A"]["NS"], state["A"]["EW"], state["B"]["NS"],
                          state["B"]["EW"], state["road_occupancy"],
                          info["network_exits"], info["transfers"],
                          info["blocked"], info["coordination_events"]))
        return trace

    assert run(seed=42) == run(seed=42)
    assert run(seed=42) != run(seed=43)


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
        steps=10, seeds=2, output_dir=str(tmp_path / "results")
    )

    data_dir = tmp_path / "results" / "data"
    figures_dir = tmp_path / "results" / "figures"

    assert calls == [{"steps": 10, "seeds": 2, "output_dir": str(data_dir)}]
    assert result["output_dir"] == tmp_path / "results"
    assert result["nash_equilibrium"]["pure_nash"] == [("NS", "NS"), ("EW", "EW")]

    expected_rows = {
        "baseline_results.csv": 2 * 3 * 2,
        "nash_equilibrium_results.csv": 1 * 3 * 2,
        "beliefs_results.csv": 1 * 3 * 2,
    }
    all_controllers = set()
    all_scenarios = set()
    for filename, expected_count in expected_rows.items():
        path = data_dir / filename
        assert path.is_file()
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == expected_count
        assert set(metrics.REQUIRED_COLUMNS).issubset(rows[0].keys())
        for row in rows:
            all_controllers.add(row["controller"])
            all_scenarios.add(row["scenario"])
            assert float(row["total_network_exits"]) >= 0
            assert float(row["total_blocked"]) >= 0
            assert float(row["spillback_events"]) >= 0
            assert float(row["coordination_events"]) >= 0
            assert float(row["coordination_reward"]) == pytest.approx(
                4.0 * float(row["coordination_events"])
            )
    assert {"fixed_time", "random", "nash_equilibrium", "beliefs"}.issubset(
        all_controllers
    )
    assert set(SCENARIOS).issubset(all_scenarios)

    for filename in metrics.CHART_FILES:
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
        ["--steps", "5", "--seeds", "1", "--output", str(output_dir)]
    )

    assert exit_code == 0
    assert len(calls) == 1
    assert calls[0]["steps"] == 5
    assert calls[0]["seeds"] == 1
    for filename in metrics.RESULT_FILES:
        assert (output_dir / "data" / filename).is_file()
    for filename in metrics.CHART_FILES:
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
