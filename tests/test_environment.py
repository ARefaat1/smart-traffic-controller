"""Tests for the queue environment, traffic generator and normal-form builder.

Owner: Refaat
"""

from __future__ import annotations

import numpy as np
import pytest

from traffic.environment.environment import TrafficEnvironment
from traffic.environment.traffic_generator import (
    DEFAULT_RATES,
    SCENARIO_MEANS,
    PoissonArrivalGenerator,
    sample_poisson_arrivals,
)
from traffic.game_theory.normal_form import (
    ACTIONS,
    COORDINATION_BONUS,
    build_payoffs,
    evaluate_profile,
)

ACTION_PAIRS = (
    {"A": "NS", "B": "NS"},
    {"A": "NS", "B": "EW"},
    {"A": "EW", "B": "NS"},
    {"A": "EW", "B": "EW"},
)
ZERO_ARRIVALS = {"A": {"NS": 0, "EW": 0}, "B": {"NS": 0, "EW": 0}}


def make_state(
    a_ns=0, a_ew=0, b_ns=0, b_ew=0, road=0, road_cap=6, b_cap=6
):
    return {
        "A": {"NS": a_ns, "EW": a_ew},
        "B": {"NS": b_ns, "EW": b_ew},
        "road_occupancy": road,
        "road_capacity": road_cap,
        "B_queue_capacity": b_cap,
    }


SHARED_STATE = make_state(6, 4, 2, 5, road=2)


def make_arrivals(a_ns=0, a_ew=0, b_ns=0, b_ew=0):
    return {
        "A": {"NS": a_ns, "EW": a_ew},
        "B": {"NS": b_ns, "EW": b_ew},
    }


def total_vehicles(state):
    return sum(
        state[name][direction]
        for name in ("A", "B")
        for direction in ("NS", "EW")
    ) + state["road_occupancy"]


def total_arrivals(arrivals):
    return sum(sum(queues.values()) for queues in arrivals.values())


class FixedArrivals:
    def __init__(self, **counts):
        self.counts = make_arrivals(**counts)

    def sample(self):
        return {name: dict(queues) for name, queues in self.counts.items()}


def run_step(state, actions, **kwargs):
    return TrafficEnvironment(state, **kwargs).step(actions)


def test_shared_example_payoffs_and_red_rejection():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)

    np.testing.assert_array_equal(payoff_A, [[10, 0], [4, 4]])
    np.testing.assert_array_equal(payoff_B, [[8, 5], [4, 5]])
    assert ACTIONS == ("NS", "EW")
    with pytest.raises(ValueError):
        evaluate_profile(SHARED_STATE, "RED", "NS")
    with pytest.raises(ValueError):
        evaluate_profile(SHARED_STATE, "NS", "RED")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda state: state.pop("road_capacity"),
        lambda state: state.update({"extra": 1}),
        lambda state: state["A"].update({"NS": -1}),
        lambda state: state["A"].update({"EW": 1.5}),
        lambda state: state["B"].update({"NS": True}),
        lambda state: state.update({"road_occupancy": 7}),
        lambda state: state["B"].update({"NS": 7}),
    ],
)
def test_invalid_states_are_rejected(mutate):
    state = make_state(6, 4, 2, 5, road=2)
    mutate(state)
    with pytest.raises(ValueError):
        build_payoffs(state)
    with pytest.raises(ValueError):
        TrafficEnvironment(state)


@pytest.mark.parametrize(
    "actions",
    [
        {"A": "RED", "B": "NS"},
        {"A": "NS", "B": "RED"},
        {"A": "ns", "B": "NS"},
        {"A": "NS"},
        {"A": "NS", "B": "EW", "C": "NS"},
    ],
)
def test_invalid_actions_leave_state_and_rng_untouched(actions):
    env = TrafficEnvironment(make_state(), scenario="Heavy", seed=123)
    state_before = env.state
    with pytest.raises(ValueError):
        env.step(actions)
    assert env.state == state_before

    control = TrafficEnvironment(make_state(), scenario="Heavy", seed=123)
    assert env.step(ACTION_PAIRS[1]) == control.step(ACTION_PAIRS[1])


def test_vehicle_conservation_and_bounds_over_many_steps():
    env = TrafficEnvironment(make_state(), scenario="Heavy", seed=42)
    rng = np.random.default_rng(999)
    saw_overflow = saw_spillback = False

    for _ in range(300):
        before = total_vehicles(env.state)
        actions = {
            "A": ACTIONS[rng.integers(2)],
            "B": ACTIONS[rng.integers(2)],
        }
        next_state, arrivals, info = env.step(actions)
        assert before + total_arrivals(arrivals) == (
            total_vehicles(next_state)
            + info["network_exits"]
            + info["overflow"]
        )
        assert info["arrivals_total"] == total_arrivals(arrivals)
        assert info["network_exits"] == sum(info["local_service"].values())
        assert 0 <= next_state["road_occupancy"] <= next_state["road_capacity"]
        assert 0 <= next_state["B"]["NS"] <= next_state["B_queue_capacity"]
        queues = [
            next_state[name][direction]
            for name in ("A", "B")
            for direction in ("NS", "EW")
        ]
        assert min(queues) >= 0
        assert info["spillback_events"] == int(info["blocked"] > 0)
        assert info["coordination_reward"] == (
            info["coordination_events"] * COORDINATION_BONUS
        )
        saw_overflow = saw_overflow or info["overflow"] > 0
        saw_spillback = saw_spillback or info["blocked"] > 0

    assert saw_overflow and saw_spillback


def test_road_full_spillback_keeps_vehicles_in_a_ns():
    next_state, arrivals, info = run_step(
        make_state(a_ns=6, road=6), {"A": "NS", "B": "EW"}
    )
    assert arrivals == ZERO_ARRIVALS
    assert info["blocked"] == 6
    assert info["transfers"] == info["received"] == info["network_exits"] == 0
    assert info["spillback_events"] == 1
    assert info["coordination_events"] == 0
    assert (next_state["A"]["NS"], next_state["road_occupancy"]) == (6, 6)


def test_full_b_queue_backpressure_then_release():
    env = TrafficEnvironment(make_state(a_ns=6, b_ns=6, road=6))

    next_state, _, info = env.step({"A": "NS", "B": "EW"})
    assert info["served_B_NS"] == info["received"] == 0
    assert info["blocked"] == 6
    assert (next_state["B"]["NS"], next_state["road_occupancy"]) == (6, 6)

    next_state, _, info = env.step({"A": "NS", "B": "NS"})
    assert info["served_B_NS"] == info["received"] == info["transfers"] == 6
    assert info["blocked"] == 0
    assert info["network_exits"] == 6
    assert info["coordination_reward"] == COORDINATION_BONUS
    state_values = (
        next_state["A"]["NS"],
        next_state["B"]["NS"],
        next_state["road_occupancy"],
    )
    assert state_values == (0, 6, 6)


def test_overflow_is_recorded_before_service_and_respects_hard_cap():
    next_state, arrivals, info = run_step(
        make_state(b_ns=5),
        {"A": "EW", "B": "NS"},
        arrival_generator=FixedArrivals(b_ns=3),
    )
    assert arrivals["B"]["NS"] == 3
    assert info["overflow"] == 2
    assert info["served_B_NS"] == info["network_exits"] == 6
    assert next_state["B"]["NS"] == 0

    next_state, _, info = run_step(
        make_state(b_ns=7, b_cap=10),
        {"A": "EW", "B": "EW"},
        arrival_generator=FixedArrivals(b_ns=5),
    )
    assert info["overflow"] == 2
    assert next_state["B"]["NS"] == next_state["B_queue_capacity"] == 10


def test_ew_actions_serve_only_local_queues():
    next_state, _, info = run_step(
        make_state(b_ns=2, b_ew=3, road=4), {"A": "EW", "B": "EW"}
    )
    assert info["served_B_EW"] == info["network_exits"] == 3
    assert info["received"] == info["transfers"] == 0
    assert info["coordination_events"] == 0
    b_state = (
        next_state["B"]["NS"],
        next_state["B"]["EW"],
        next_state["road_occupancy"],
    )
    assert b_state == (2, 0, 4)

    next_state, _, info = run_step(
        make_state(a_ns=5, a_ew=7, road=2), {"A": "EW", "B": "EW"}
    )
    assert info["served_A_EW"] == info["network_exits"] == 6
    assert info["transfers"] == info["blocked"] == 0
    a_state = (
        next_state["A"]["NS"],
        next_state["A"]["EW"],
        next_state["road_occupancy"],
    )
    assert a_state == (5, 1, 2)


def test_b_receiving_waits_and_respects_queue_and_green_limits():
    env = TrafficEnvironment(make_state(road=6))
    next_state, _, info = env.step({"A": "EW", "B": "NS"})
    assert info["served_B_NS"] == info["network_exits"] == 0
    assert info["received"] == 6
    assert info["coordination_events"] == 0
    assert (next_state["B"]["NS"], next_state["road_occupancy"]) == (6, 0)

    next_state, _, info = env.step({"A": "EW", "B": "NS"})
    assert info["served_B_NS"] == info["network_exits"] == 6
    assert info["received"] == 0
    assert next_state["B"]["NS"] == 0

    next_state, _, info = run_step(
        make_state(b_ns=4, road=8, road_cap=10, b_cap=5),
        {"A": "EW", "B": "NS"},
    )
    assert (info["served_B_NS"], info["received"]) == (4, 5)
    assert (next_state["B"]["NS"], next_state["road_occupancy"]) == (5, 3)

    next_state, _, info = run_step(
        make_state(b_ns=5, road=8, road_cap=8, b_cap=10),
        {"A": "EW", "B": "NS"},
    )
    assert (info["served_B_NS"], info["received"]) == (5, 6)
    assert (next_state["B"]["NS"], next_state["road_occupancy"]) == (6, 2)


def test_coordination_requires_both_ns_and_actual_progression():
    cases = [
        (make_state(a_ns=2, b_ns=6), {"A": "NS", "B": "NS"}, 1),
        (make_state(road=3), {"A": "NS", "B": "NS"}, 1),
        (make_state(b_ns=3), {"A": "NS", "B": "NS"}, 0),
        (make_state(road=4), {"A": "EW", "B": "EW"}, 0),
    ]
    for state, actions, expected in cases:
        _, _, info = run_step(state, actions)
        assert info["coordination_events"] == expected
        assert info["coordination_reward"] == expected * COORDINATION_BONUS


def test_shared_example_simultaneous_bookkeeping():
    next_state, _, info = run_step(SHARED_STATE, {"A": "NS", "B": "EW"})
    events = (
        info["served_B_EW"],
        info["received"],
        info["transfers"],
        info["blocked"],
    )
    assert events == (5, 0, 4, 2)
    assert info["network_exits"] == 5
    state_values = (
        next_state["A"]["NS"],
        next_state["B"]["EW"],
        next_state["road_occupancy"],
    )
    assert state_values == (2, 0, 6)

    next_state, _, info = run_step(SHARED_STATE, {"A": "NS", "B": "NS"})
    assert (info["served_B_NS"], info["received"], info["transfers"]) == (2, 2, 6)
    assert info["blocked"] == 0
    assert info["network_exits"] == 2
    assert info["coordination_events"] == 1
    state_values = (
        next_state["A"]["NS"],
        next_state["B"]["NS"],
        next_state["road_occupancy"],
    )
    assert state_values == (0, 2, 6)


def test_scenario_definitions_and_generator_validation():
    assert SCENARIO_MEANS == {
        "Light": {"NS": 1.0, "EW": 1.0},
        "Heavy": {"NS": 2.5, "EW": 2.5},
        "Uneven": {"NS": 4.0, "EW": 1.0},
    }
    invalid = [
        {"scenario": "Unknown"},
        {},
        {"scenario": "Light", "rates": DEFAULT_RATES},
        {"rates": {"NS": -1.0, "EW": 1.0}},
        {"rates": {"NS": float("nan"), "EW": 1.0}},
        {"rates": {"NS": True, "EW": 1.0}},
        {"rates": {"NS": 1.0}},
    ]
    for kwargs in invalid:
        with pytest.raises(ValueError):
            PoissonArrivalGenerator(**kwargs)
    with pytest.raises(ValueError):
        TrafficEnvironment(make_state(), scenario="Heavy", arrival_rates=DEFAULT_RATES)
    with pytest.raises(ValueError):
        TrafficEnvironment(make_state(), seed=1, arrival_generator=FixedArrivals())
    with pytest.raises(ValueError):
        sample_poisson_arrivals(np.random.default_rng(0), {"NS": -1.0, "EW": 1.0})


def run_500_step_trace(scenario, seed):
    env = TrafficEnvironment(make_state(), scenario=scenario, seed=seed)
    arrivals_trace, trace = [], []
    for index in range(500):
        state, arrivals, info = env.step(ACTION_PAIRS[index % 4])
        arrivals_trace.append(arrivals)
        trace.append((state, info))
    return arrivals_trace, trace


@pytest.mark.parametrize("scenario", list(SCENARIO_MEANS))
def test_same_seed_reproduces_500_step_run_for_each_scenario(scenario):
    arrivals_a, trace_a = run_500_step_trace(scenario, seed=42)
    arrivals_b, trace_b = run_500_step_trace(scenario, seed=42)
    arrivals_c, trace_c = run_500_step_trace(scenario, seed=43)

    assert len(trace_a) == 500
    assert arrivals_a == arrivals_b
    assert trace_a == trace_b
    assert arrivals_a != arrivals_c
    assert trace_a != trace_c


def test_generator_returns_four_integer_counts_in_fixed_order():
    generator_a = PoissonArrivalGenerator("Heavy", seed=123)
    generator_b = PoissonArrivalGenerator("Heavy", seed=123)
    samples_a = [generator_a.sample() for _ in range(5)]
    samples_b = [generator_b.sample() for _ in range(5)]

    assert samples_a == samples_b
    for sample in samples_a:
        assert set(sample) == {"A", "B"}
        for intersection in ("A", "B"):
            assert set(sample[intersection]) == {"NS", "EW"}
            for count in sample[intersection].values():
                assert isinstance(count, int)
                assert count >= 0

    direct = sample_poisson_arrivals(
        np.random.default_rng(123), SCENARIO_MEANS["Heavy"]
    )
    fresh = PoissonArrivalGenerator("Heavy", seed=123).sample()
    assert direct == fresh
    assert direct == samples_a[0]


@pytest.mark.parametrize(
    "bad_sample",
    [
        [],
        {"A": {"NS": 0, "EW": 0}},
        {"A": {"NS": 0, "EW": 0}, "B": {"NS": 0, "EW": 0}, "C": {}},
        {"A": {"NS": 0, "RED": 0}, "B": {"NS": 0, "EW": 0}},
        {"A": {"NS": -1, "EW": 0}, "B": {"NS": 0, "EW": 0}},
        {"A": {"NS": 1.5, "EW": 0}, "B": {"NS": 0, "EW": 0}},
        {"A": {"NS": True, "EW": 0}, "B": {"NS": 0, "EW": 0}},
    ],
)
def test_malformed_arrival_generator_sample_is_rejected_without_state_change(
    bad_sample,
):
    class BadArrivals:
        def sample(self):
            return bad_sample

    env = TrafficEnvironment(
        make_state(a_ns=2), arrival_generator=BadArrivals()
    )
    before = env.state
    with pytest.raises(ValueError):
        env.step({"A": "NS", "B": "NS"})
    assert env.state == before


def test_state_property_is_a_defensive_copy_and_overflow_alias_is_reported():
    env = TrafficEnvironment(make_state(b_ns=5))
    exposed = env.state
    exposed["A"]["NS"] = 999
    assert env.state["A"]["NS"] == 0

    next_state, _, info = TrafficEnvironment(
        make_state(b_ns=5),
        arrival_generator=FixedArrivals(b_ns=3),
    ).step({"A": "EW", "B": "NS"})
    assert info["overflow"] == info["unaccepted"] == 2
    assert next_state["B"]["NS"] == 0
