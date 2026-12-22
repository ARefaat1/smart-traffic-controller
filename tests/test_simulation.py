"""Tests for mixed Nash, controllers, experiments and simulation outputs.

Owner: Mazen
"""

from __future__ import annotations

import csv

import numpy as np
import pytest

import main
from traffic.environment.environment import TrafficEnvironment
from traffic.game_theory.mixed_nash import (
    expected_payoff,
    interior_mixed_nash,
    is_mixed_nash,
    mixed_nash,
    mixed_nash_equilibrium,
    mixed_strategy,
    solve_mixed_nash,
    validate_mixed_strategy,
    validate_probability,
)
from traffic.game_theory.normal_form import ACTIONS, build_payoffs
from traffic.simulation import experiments, metrics
from traffic.simulation.controllers import (
    CONTROLLER_NAMES,
    FixedTimeController,
    GameTheoryController,
    LearningController,
    RandomController,
    create_controller,
)

SHARED_STATE = {
    "A": {"NS": 6, "EW": 4},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 2,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

DOMINANCE_STATE = {
    "A": {"NS": 0, "EW": 5},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 0,
    "road_capacity": 4,
    "B_queue_capacity": 4,
}

EW_ONLY_STATE = {
    "A": {"NS": 0, "EW": 6},
    "B": {"NS": 0, "EW": 6},
    "road_occupancy": 0,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

NS_ONLY_STATE = {
    "A": {"NS": 6, "EW": 0},
    "B": {"NS": 6, "EW": 0},
    "road_occupancy": 0,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

EXPECTED_SHARED_A = np.array([[10.0, 0.0], [4.0, 4.0]])
EXPECTED_SHARED_B = np.array([[8.0, 5.0], [4.0, 5.0]])


# ---------------------------------------------------------------------------
# Mixed strategies and mixed Nash equilibrium
# ---------------------------------------------------------------------------


def test_shared_example_mixed_nash_probabilities():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    result = mixed_nash(payoff_A, payoff_B)

    assert result["type"] == "interior"
    assert result["interior"] is True
    assert result["p_A_NS"] == pytest.approx(0.25)
    assert result["p_B_NS"] == pytest.approx(0.4)
    assert result["A"]["NS"] == pytest.approx(0.25)
    assert result["A"]["EW"] == pytest.approx(0.75)
    assert result["B"]["NS"] == pytest.approx(0.4)
    assert result["B"]["EW"] == pytest.approx(0.6)
    assert result["A"]["NS"] + result["A"]["EW"] == pytest.approx(1.0)
    assert result["B"]["NS"] + result["B"]["EW"] == pytest.approx(1.0)
    assert result["support_A"] == ["NS", "EW"]
    assert result["support_B"] == ["NS", "EW"]
    assert result["pure_equilibria"] == [("NS", "NS"), ("EW", "EW")]
    assert is_mixed_nash(payoff_A, payoff_B, result["A"], result["B"])
    assert mixed_nash_equilibrium(payoff_A, payoff_B)["p_A_NS"] == pytest.approx(
        0.25
    )
    assert solve_mixed_nash(payoff_A, payoff_B)["p_B_NS"] == pytest.approx(0.4)
    assert interior_mixed_nash(payoff_A, payoff_B)["p_A_NS"] == pytest.approx(
        0.25
    )


def test_shared_example_mixed_strategies_are_valid_distributions():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    result = mixed_nash(payoff_A, payoff_B)
    strategy_A = validate_mixed_strategy(result["A"])
    strategy_B = validate_mixed_strategy(result["B"])

    assert set(strategy_A) == {"NS", "EW"}
    assert set(strategy_B) == {"NS", "EW"}
    assert sum(strategy_A.values()) == pytest.approx(1.0)
    assert sum(strategy_B.values()) == pytest.approx(1.0)
    assert strategy_A == mixed_strategy(0.25)
    assert strategy_B == mixed_strategy(0.4)


def test_expected_payoff_and_is_mixed_nash():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    pure_ns = {"NS": 1.0, "EW": 0.0}
    pure_ew = {"NS": 0.0, "EW": 1.0}

    assert expected_payoff(payoff_A, "A", pure_ns, pure_ns) == pytest.approx(10)
    assert expected_payoff(payoff_B, "B", pure_ns, pure_ns) == pytest.approx(8)
    assert expected_payoff(payoff_A, "A", pure_ew, pure_ns) == pytest.approx(4)
    assert expected_payoff(payoff_B, "B", pure_ew, pure_ns) == pytest.approx(5)
    assert expected_payoff(payoff_B, "B", pure_ew, pure_ew) == pytest.approx(5)

    # Both pure equilibria are also valid mixed profiles.
    assert is_mixed_nash(payoff_A, payoff_B, pure_ns, pure_ns)
    assert is_mixed_nash(payoff_A, payoff_B, pure_ew, pure_ew)
    assert not is_mixed_nash(payoff_A, payoff_B, pure_ns, pure_ew)
    assert not is_mixed_nash(payoff_A, payoff_B, pure_ew, pure_ns)


def test_dominance_state_zero_denominators_returns_pure_without_error():
    payoff_A, payoff_B = build_payoffs(DOMINANCE_STATE)
    result = mixed_nash(payoff_A, payoff_B)

    assert result["type"] == "pure"
    assert result["interior"] is False
    assert result["denominators"]["A"] == pytest.approx(0.0)
    assert result["denominators"]["B"] == pytest.approx(0.0)
    assert result["A"] == {"NS": 0.0, "EW": 1.0}
    assert result["B"] == {"NS": 0.0, "EW": 1.0}
    assert result["p_A_NS"] == pytest.approx(0.0)
    assert result["p_B_NS"] == pytest.approx(0.0)
    assert result["support_A"] == ["EW"]
    assert result["support_B"] == ["EW"]
    assert result["payoff_A"] == pytest.approx(5.0)
    assert result["payoff_B"] == pytest.approx(5.0)
    assert result["pure_equilibria"] == [("EW", "EW")]
    assert "zero" in result["note"].lower()
    assert interior_mixed_nash(payoff_A, payoff_B) is None


def test_strictly_dominant_actions_return_pure_without_division_by_zero():
    payoff_A = np.array([[3.0, 4.0], [0.0, 1.0]])  # NS dominates EW for A
    payoff_B = np.array([[2.0, 1.0], [2.0, 1.0]])  # NS dominates EW for B
    result = mixed_nash(payoff_A, payoff_B)

    assert result["type"] == "pure"
    assert result["interior"] is False
    assert result["A"] == {"NS": 1.0, "EW": 0.0}
    assert result["B"] == {"NS": 1.0, "EW": 0.0}
    assert result["support_A"] == ["NS"]
    assert result["support_B"] == ["NS"]
    assert result["pure_equilibria"] == [("NS", "NS")]
    assert is_mixed_nash(payoff_A, payoff_B, result["A"], result["B"])


def test_boundary_probability_case_reports_pure_support():
    # B's indifference formula gives p = -0.5 (outside [0, 1]); pure (NS, NS)
    # is the equilibrium and must be reported without error.
    payoff_A = EXPECTED_SHARED_A
    payoff_B = np.array([[8.0, 5.0], [6.0, 5.0]])
    result = mixed_nash(payoff_A, payoff_B)

    assert result["type"] == "pure"
    assert result["interior"] is False
    assert result["pure_equilibria"] == [("NS", "NS")]
    assert result["A"] == {"NS": 1.0, "EW": 0.0}
    assert result["B"] == {"NS": 1.0, "EW": 0.0}
    assert "boundary" in result["note"].lower()


def test_matching_pennies_interior_mixed_nash():
    payoff_A = np.array([[1.0, -1.0], [-1.0, 1.0]])
    payoff_B = np.array([[-1.0, 1.0], [1.0, -1.0]])
    result = mixed_nash(payoff_A, payoff_B)

    assert result["type"] == "interior"
    assert result["p_A_NS"] == pytest.approx(0.5)
    assert result["p_B_NS"] == pytest.approx(0.5)
    assert result["pure_equilibria"] == []
    assert is_mixed_nash(payoff_A, payoff_B, result["A"], result["B"])


def test_validate_probability_and_mixed_strategy():
    assert validate_probability(0) == 0.0
    assert validate_probability(1) == 1.0
    assert validate_probability(0.25) == pytest.approx(0.25)
    assert mixed_strategy(0.4) == {"NS": 0.4, "EW": pytest.approx(0.6)}
    assert validate_mixed_strategy({"NS": 0.25, "EW": 0.75}) == {
        "NS": 0.25,
        "EW": 0.75,
    }
    assert validate_mixed_strategy(0.25) == {
        "NS": 0.25,
        "EW": pytest.approx(0.75),
    }

    for bad in (-0.1, 1.1, float("nan"), float("inf"), True, "0.5", None):
        with pytest.raises(ValueError):
            validate_probability(bad)
        with pytest.raises(ValueError):
            mixed_strategy(bad)


def test_mixed_strategy_rejects_red_and_invalid_distributions():
    with pytest.raises(ValueError):
        mixed_strategy(0.5, actions=("NS", "RED"))
    with pytest.raises(ValueError):
        validate_mixed_strategy({"NS": 0.5, "RED": 0.5})
    with pytest.raises(ValueError):
        validate_mixed_strategy({"NS": 0.5})
    with pytest.raises(ValueError):
        validate_mixed_strategy({"NS": 0.5, "EW": 0.4})
    with pytest.raises(ValueError):
        validate_mixed_strategy({"NS": -0.2, "EW": 1.2})
    with pytest.raises(ValueError):
        validate_mixed_strategy({"NS": 0.5, "EW": 0.5}, actions=("NS", "RED"))
    with pytest.raises(ValueError):
        validate_mixed_strategy({"NS": 0.5, "EW": 0.5, "RED": 0.0})


def test_mixed_nash_rejects_red_and_3x3_and_invalid_inputs():
    payoff_2x2 = EXPECTED_SHARED_A
    payoff_3x3 = np.zeros((3, 3))

    with pytest.raises(ValueError):
        mixed_nash(payoff_2x2, payoff_2x2, actions=("NS", "RED"))
    with pytest.raises(ValueError):
        mixed_nash(payoff_2x2, payoff_2x2, actions=("NS", "EW", "RED"))
    with pytest.raises(ValueError):
        mixed_nash(payoff_3x3, payoff_3x3)
    with pytest.raises(ValueError):
        mixed_nash([[1.0, 2.0]], payoff_2x2)
    with pytest.raises(ValueError):
        mixed_nash(
            [[1.0, float("nan")], [2.0, 3.0]], payoff_2x2
        )
    with pytest.raises(ValueError):
        mixed_nash(payoff_2x2, payoff_2x2, tol=-1.0)
    with pytest.raises(ValueError):
        expected_payoff(payoff_2x2, "C", 0.5, 0.5)
    with pytest.raises(ValueError):
        expected_payoff(payoff_3x3, "A", 0.5, 0.5)
    with pytest.raises(ValueError):
        is_mixed_nash(payoff_2x2, payoff_2x2, {"NS": 0.5, "RED": 0.5}, 0.5)


# ---------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------


def test_fixed_time_controller_is_deterministic_and_only_ns_ew():
    controller = FixedTimeController()  # 5 steps NS, 5 steps EW, repeat
    first_sequence = [controller.choose(SHARED_STATE) for _ in range(22)]

    assert all(set(actions) == {"A", "B"} for actions in first_sequence)
    assert all(
        action in ACTIONS
        for actions in first_sequence
        for action in actions.values()
    )
    assert first_sequence[:5] == [{"A": "NS", "B": "NS"}] * 5
    assert first_sequence[5:10] == [{"A": "EW", "B": "EW"}] * 5
    assert first_sequence[10:15] == [{"A": "NS", "B": "NS"}] * 5
    assert first_sequence[20:22] == [{"A": "NS", "B": "NS"}] * 2

    controller.reset()
    second_sequence = [controller.choose() for _ in range(22)]
    assert second_sequence == first_sequence


def test_fixed_time_controller_custom_schedule_and_validation():
    controller = FixedTimeController(
        schedule=("EW", "NS"), phase_length=2, start_step=2
    )
    actions = [controller.choose() for _ in range(5)]
    assert actions == [
        {"A": "NS", "B": "NS"},
        {"A": "NS", "B": "NS"},
        {"A": "EW", "B": "EW"},
        {"A": "EW", "B": "EW"},
        {"A": "NS", "B": "NS"},
    ]

    with pytest.raises(ValueError):
        FixedTimeController(schedule=())
    with pytest.raises(ValueError):
        FixedTimeController(schedule=("NS", "RED"))
    with pytest.raises(ValueError):
        FixedTimeController(schedule="NS")
    with pytest.raises(ValueError):
        FixedTimeController(phase_length=0)
    with pytest.raises(ValueError):
        FixedTimeController(start_step=-1)


def test_random_controller_seeded_reproducibility_and_two_actions():
    first = RandomController(seed=42)
    second = RandomController(seed=42)
    sequence_first = [first.choose(SHARED_STATE) for _ in range(60)]
    sequence_second = [second.choose(SHARED_STATE) for _ in range(60)]

    assert sequence_first == sequence_second
    assert all(
        action in ACTIONS
        for actions in sequence_first
        for action in actions.values()
    )
    assert any(
        actions["A"] != actions["B"] for actions in sequence_first
    )  # independent draws

    different = RandomController(seed=43)
    assert [different.choose() for _ in range(60)] != sequence_first

    first.reset()
    assert [first.choose() for _ in range(60)] == sequence_first


def test_random_controller_samples_uniformly_over_two_actions():
    controller = RandomController(seed=123)
    draws = [controller.choose() for _ in range(4000)]

    for intersection in ("A", "B"):
        counts = {
            action: sum(1 for actions in draws if actions[intersection] == action)
            for action in ACTIONS
        }
        assert set(counts) == {"NS", "EW"}
        # Expected 2000 each; allow generous sampling tolerance.
        assert 1800 <= counts["NS"] <= 2200
        assert 1800 <= counts["EW"] <= 2200


def test_game_theory_controller_returns_two_actions_and_state_dependent_choice():
    controller = GameTheoryController()

    assert controller.choose(SHARED_STATE) == {"A": "NS", "B": "NS"}
    assert controller.choose(DOMINANCE_STATE) == {"A": "EW", "B": "EW"}
    assert controller.choose(EW_ONLY_STATE) == {"A": "EW", "B": "EW"}
    assert controller.choose(NS_ONLY_STATE) == {"A": "NS", "B": "NS"}

    for state in (
        SHARED_STATE,
        DOMINANCE_STATE,
        EW_ONLY_STATE,
        NS_ONLY_STATE,
    ):
        actions = controller.choose(state)
        assert set(actions) == {"A", "B"}
        assert set(actions.values()).issubset(ACTIONS)


def test_learning_controller_returns_two_actions_and_updates_beliefs():
    controller = LearningController(alpha=0.25, initial_prob_ns=0.5)
    state = SHARED_STATE

    actions = controller.choose(state)
    assert set(actions) == {"A", "B"}
    assert set(actions.values()).issubset(ACTIONS)
    # choose() must not update beliefs before the simultaneous step.
    assert controller.belief_A_about_B == {"NS": 0.5, "EW": 0.5}
    assert controller.belief_B_about_A == {"NS": 0.5, "EW": 0.5}

    beliefs = controller.observe({"A": "NS", "B": "EW"})
    assert beliefs["A"] == {
        "NS": pytest.approx(0.375),
        "EW": pytest.approx(0.625),
    }
    assert beliefs["B"] == {
        "NS": pytest.approx(0.625),
        "EW": pytest.approx(0.375),
    }
    assert controller.belief_A_about_B["NS"] == pytest.approx(0.375)
    assert controller.belief_B_about_A["NS"] == pytest.approx(0.625)
    assert sum(controller.belief_A_about_B.values()) == pytest.approx(1.0)
    assert sum(controller.belief_B_about_A.values()) == pytest.approx(1.0)

    controller.update({"A": "NS", "B": "NS"})
    assert controller.belief_A_about_B["NS"] == pytest.approx(0.53125)
    assert controller.belief_B_about_A["NS"] == pytest.approx(0.71875)
    assert sum(controller.belief_A_about_B.values()) == pytest.approx(1.0)
    assert sum(controller.belief_B_about_A.values()) == pytest.approx(1.0)

    controller.reset()
    assert controller.belief_A_about_B == {"NS": 0.5, "EW": 0.5}
    assert controller.belief_B_about_A == {"NS": 0.5, "EW": 0.5}


def test_learning_controller_validation():
    with pytest.raises(ValueError):
        LearningController(alpha=0.0)
    with pytest.raises(ValueError):
        LearningController(alpha=1.5)
    with pytest.raises(ValueError):
        LearningController(initial_prob_ns=-0.1)
    with pytest.raises(ValueError):
        LearningController(initial_prob_ns=1.1)

    controller = LearningController()
    with pytest.raises(ValueError):
        controller.observe({"A": "RED", "B": "NS"})
    with pytest.raises(ValueError):
        controller.observe({"A": "NS"})
    with pytest.raises(ValueError):
        controller.observe(["NS", "EW"])


def test_create_controller_factory():
    assert isinstance(create_controller("fixed_time"), FixedTimeController)
    assert isinstance(create_controller("random", seed=1), RandomController)
    assert isinstance(create_controller("game_theory"), GameTheoryController)
    assert isinstance(create_controller("learning", seed=1), LearningController)
    assert set(CONTROLLER_NAMES) == {
        "fixed_time",
        "random",
        "game_theory",
        "learning",
    }
    with pytest.raises(ValueError):
        create_controller("unknown")
    with pytest.raises(ValueError):
        create_controller("RED")


# ---------------------------------------------------------------------------
# Reference environment / metric accounting
# ---------------------------------------------------------------------------


def test_reference_environment_transfers_are_not_network_exits():
    env = experiments.ReferenceEnvironment(SHARED_STATE)
    next_state, _arrivals, info = env.step({"A": "NS", "B": "EW"})

    assert info["network_exits"] == 5  # B.EW serves 5; transfers excluded
    assert info["transfers"] == 4
    assert info["blocked"] == 2
    assert info["spillback_events"] == 1
    assert info["coordination_events"] == 0
    assert info["coordination_reward"] == 0
    assert next_state["A"]["NS"] == 2  # blocked vehicles stay in A.NS
    assert next_state["road_occupancy"] == 6

    run = metrics.compute_run_metrics(
        [metrics.total_queue_length(next_state)], [info]
    )
    assert run["total_network_exits"] == 5.0
    assert run["total_transfers"] == 4.0
    assert run["total_blocked"] == 2.0


def test_reference_environment_ew_ew_has_zero_coordination():
    state = {**SHARED_STATE, "road_occupancy": 4}
    env = experiments.ReferenceEnvironment(state)
    _next_state, _arrivals, info = env.step({"A": "EW", "B": "EW"})

    assert info["coordination_events"] == 0
    assert info["coordination_reward"] == 0
    assert info["transfers"] == 0
    assert info["received"] == 0
    assert info["network_exits"] == 9  # A.EW 4 + B.EW 5


def test_reference_environment_ns_ns_coordination_on_actual_progression():
    state = {
        "A": {"NS": 6, "EW": 0},
        "B": {"NS": 0, "EW": 0},
        "road_occupancy": 0,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    env = experiments.ReferenceEnvironment(state)
    _next_state, _arrivals, info = env.step({"A": "NS", "B": "NS"})

    assert info["transfers"] == 6
    assert info["network_exits"] == 0
    assert info["coordination_events"] == 1
    assert info["coordination_reward"] == 4


def test_reference_environment_rejects_red():
    env = experiments.ReferenceEnvironment(SHARED_STATE)
    with pytest.raises(ValueError):
        env.step({"A": "RED", "B": "NS"})
    with pytest.raises(ValueError):
        env.step({"A": "NS", "B": "RED"})
    with pytest.raises(ValueError):
        env.step({"A": "NS"})


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def test_run_single_run_row_schema_and_determinism():
    row = experiments.run_single_run(
        "Light", "fixed_time", seed=3, steps=12
    )

    assert set(row) == set(experiments.CSV_COLUMNS)
    assert set(metrics.REQUIRED_COLUMNS).issubset(row)
    assert row["scenario"] == "Light"
    assert row["controller"] == "fixed_time"
    assert row["seed"] == 3
    assert row["steps"] == 12
    assert row["avg_waiting_time"] == ""  # waiting time not tracked
    for column in experiments.CSV_COLUMNS:
        if column in ("scenario", "controller", "avg_waiting_time"):
            continue
        assert float(row[column]) >= 0.0
    assert float(row["coordination_reward"]) == pytest.approx(
        4.0 * float(row["coordination_events"])
    )

    repeated = experiments.run_single_run(
        "Light", "fixed_time", seed=3, steps=12
    )
    assert repeated == row


def test_run_single_run_random_seed_reproducibility_and_difference():
    first = experiments.run_single_run(
        "Heavy", "random", seed=7, steps=30
    )
    same = experiments.run_single_run(
        "Heavy", "random", seed=7, steps=30
    )
    different = experiments.run_single_run(
        "Heavy", "random", seed=8, steps=30
    )

    assert first == same
    assert first != different


def test_run_single_run_validates_arguments():
    with pytest.raises(ValueError):
        experiments.run_single_run("Unknown", "fixed_time", 1, steps=2)
    with pytest.raises(ValueError):
        experiments.run_single_run("Light", "unknown", 1, steps=2)
    with pytest.raises(ValueError):
        experiments.run_single_run("Light", "fixed_time", -1, steps=2)
    with pytest.raises(ValueError):
        experiments.run_single_run("Light", "fixed_time", 1, steps=0)


def test_run_single_run_uses_real_environment_by_default_and_via_injection():
    default_row = experiments.run_single_run(
        "Heavy", "fixed_time", seed=5, steps=20
    )
    injected_row = experiments.run_single_run(
        "Heavy",
        "fixed_time",
        seed=5,
        steps=20,
        environment_factory=TrafficEnvironment,
    )
    assert injected_row == default_row
    assert experiments.ReferenceEnvironment is not TrafficEnvironment
    assert issubclass(experiments.ReferenceEnvironment, TrafficEnvironment)

    # Direct real-environment run matches the experiment runner row.
    env = TrafficEnvironment(
        experiments.INITIAL_STATE,
        arrival_rates=dict(experiments.SCENARIOS["Heavy"]),
        seed=5,
    )
    controller = create_controller("fixed_time", seed=5)
    state = {
        "A": {"NS": 0, "EW": 0},
        "B": {"NS": 0, "EW": 0},
        "road_occupancy": 0,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    total_queues, step_infos = [], []
    for _ in range(20):
        actions = controller.choose(state)
        state, _arrivals, info = env.step(actions)
        if hasattr(controller, "observe"):
            controller.observe(actions, info)
        total_queues.append(metrics.total_queue_length(state))
        step_infos.append(info)
    direct = metrics.compute_run_metrics(total_queues, step_infos)
    assert direct["total_network_exits"] == default_row["total_network_exits"]
    assert direct["avg_queue_length"] == pytest.approx(
        default_row["avg_queue_length"]
    )
    assert direct["total_blocked"] == default_row["total_blocked"]
    assert direct["coordination_events"] == default_row["coordination_events"]


def test_run_experiments_saves_three_csv_files_with_required_columns(tmp_path):
    output_dir = tmp_path / "data"
    result = experiments.run_experiments(
        steps=4, seeds=2, output_dir=output_dir
    )

    assert result["output_dir"] == output_dir
    assert result["n_runs"] == 4 * 3 * 2
    for filename in metrics.RESULT_FILES:
        path = output_dir / filename
        assert path.is_file()
        assert result["files"][filename] == path

    expected_controllers = {
        "baseline_results.csv": {"fixed_time", "random"},
        "game_theory_results.csv": {"game_theory"},
        "learning_results.csv": {"learning"},
    }
    expected_counts = {
        "baseline_results.csv": 2 * 3 * 2,
        "game_theory_results.csv": 1 * 3 * 2,
        "learning_results.csv": 1 * 3 * 2,
    }

    for filename, controllers in expected_controllers.items():
        path = output_dir / filename
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fieldnames = reader.fieldnames
        assert set(experiments.CSV_COLUMNS).issubset(fieldnames)
        assert set(metrics.REQUIRED_COLUMNS).issubset(fieldnames)
        assert len(rows) == expected_counts[filename]
        assert {row["controller"] for row in rows} == controllers
        assert {row["scenario"] for row in rows} == {
            "Light",
            "Heavy",
            "Uneven",
        }
        assert {int(row["seed"]) for row in rows} == {1, 2}
        for row in rows:
            assert row["avg_waiting_time"] == ""
            for column in (
                "total_network_exits",
                "avg_queue_length",
                "total_transfers",
                "total_blocked",
                "spillback_events",
                "coordination_events",
                "coordination_reward",
            ):
                assert float(row[column]) >= 0.0
            assert float(row["coordination_reward"]) == pytest.approx(
                4.0 * float(row["coordination_events"])
            )

    loaded = metrics.load_results(output_dir, require_all=True)
    assert len(loaded) == result["n_runs"]
    assert all(row["avg_waiting_time"] is None for row in loaded)
    summary = metrics.summarize_results(loaded)
    assert len(summary) == 3 * 4
    assert all(entry["n_seeds"] == 2 for entry in summary)


def test_run_experiments_default_20_seeds_row_counts(tmp_path):
    result = experiments.run_experiments(
        steps=1, seeds=20, output_dir=tmp_path / "data20"
    )

    assert result["n_runs"] == 4 * 3 * 20
    counts = {
        filename: len(rows)
        for filename, rows in result["rows"].items()
    }
    assert counts == {
        "baseline_results.csv": 2 * 3 * 20,
        "game_theory_results.csv": 1 * 3 * 20,
        "learning_results.csv": 1 * 3 * 20,
    }
    seeds = {
        row["seed"]
        for rows in result["rows"].values()
        for row in rows
    }
    assert seeds == set(range(1, 21))


def test_run_experiments_is_deterministic_for_fixed_seeds(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    experiments.run_experiments(
        steps=5, seeds=[3, 5], output_dir=first_dir
    )
    experiments.run_experiments(
        steps=5, seeds=[3, 5], output_dir=second_dir
    )

    for filename in metrics.RESULT_FILES:
        assert (first_dir / filename).read_text() == (
            second_dir / filename
        ).read_text()


def test_run_experiments_validates_arguments(tmp_path):
    with pytest.raises(ValueError):
        experiments.run_experiments(steps=0, seeds=1, output_dir=tmp_path)
    with pytest.raises(ValueError):
        experiments.run_experiments(steps=2, seeds=0, output_dir=tmp_path)
    with pytest.raises(ValueError):
        experiments.run_experiments(steps=2, seeds=[], output_dir=tmp_path)
    with pytest.raises(ValueError):
        experiments.run_experiments(steps=2, seeds=[-1], output_dir=tmp_path)
    with pytest.raises(ValueError):
        experiments.run_experiments(steps=2, seeds="20", output_dir=tmp_path)


def test_main_pipeline_runs_end_to_end_with_real_experiments(tmp_path):
    output_dir = tmp_path / "results"
    result = main.run_pipeline(
        steps=3, seeds=1, output_dir=str(output_dir)
    )

    assert result["output_dir"] == output_dir
    for filename in metrics.RESULT_FILES:
        assert (output_dir / "data" / filename).is_file()
    for filename in metrics.CHART_FILES:
        path = output_dir / "figures" / filename
        assert path.is_file()
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
