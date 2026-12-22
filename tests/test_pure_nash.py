"""Tests for the two-action normal-form payoff builder and pure Nash finder.

Owner: Seif (pure Nash equilibrium)
"""

import numpy as np
import pytest

from traffic.game_theory.normal_form import (
    ACTIONS,
    COORDINATION_BONUS,
    GREEN_CAPACITY,
    SPILLBACK_PENALTY,
    build_payoffs,
    evaluate_profile,
)
from traffic.game_theory.pure_nash import find_pure_nash, is_pure_nash, pure_nash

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

EXPECTED_A = np.array([[10.0, 0.0], [4.0, 4.0]])
EXPECTED_B = np.array([[8.0, 5.0], [4.0, 5.0]])


def test_constants_and_two_actions_only():
    assert ACTIONS == ("NS", "EW")
    assert GREEN_CAPACITY == 6
    assert COORDINATION_BONUS == 4
    assert SPILLBACK_PENALTY == 2
    assert "RED" not in ACTIONS


def test_shared_example_payoff_matrices():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)

    assert payoff_A.shape == (2, 2)
    assert payoff_B.shape == (2, 2)
    np.testing.assert_allclose(payoff_A, EXPECTED_A)
    np.testing.assert_allclose(payoff_B, EXPECTED_B)


def test_shared_example_profile_outcomes():
    ns_ns = evaluate_profile(SHARED_STATE, "NS", "NS")
    assert ns_ns["served_B_NS"] == 2
    assert ns_ns["received_B"] == 2
    assert ns_ns["transferred_A"] == 6
    assert ns_ns["blocked_A"] == 0
    assert ns_ns["coordination"] == 4
    assert ns_ns["payoff_A"] == 10
    assert ns_ns["payoff_B"] == 8

    ns_ew = evaluate_profile(SHARED_STATE, "NS", "EW")
    assert ns_ew["served_B_EW"] == 5
    assert ns_ew["received_B"] == 0
    assert ns_ew["transferred_A"] == 4
    assert ns_ew["blocked_A"] == 2
    assert ns_ew["coordination"] == 0
    assert ns_ew["payoff_A"] == 0
    assert ns_ew["payoff_B"] == 5

    ew_ns = evaluate_profile(SHARED_STATE, "EW", "NS")
    assert ew_ns["served_A_EW"] == 4
    assert ew_ns["transferred_A"] == 0
    assert ew_ns["blocked_A"] == 0
    assert ew_ns["coordination"] == 0
    assert ew_ns["payoff_A"] == 4
    assert ew_ns["payoff_B"] == 4

    ew_ew = evaluate_profile(SHARED_STATE, "EW", "EW")
    assert ew_ew["served_A_EW"] == 4
    assert ew_ew["served_B_EW"] == 5
    assert ew_ew["transferred_A"] == 0
    assert ew_ew["received_B"] == 0
    assert ew_ew["coordination"] == 0
    assert ew_ew["payoff_A"] == 4
    assert ew_ew["payoff_B"] == 5


def test_ew_ew_never_receives_coordination_even_with_road_traffic():
    state = dict(SHARED_STATE)
    state["road_occupancy"] = 4
    outcome = evaluate_profile(state, "EW", "EW")
    assert outcome["coordination"] == 0
    assert outcome["payoff_A"] == 4
    assert outcome["payoff_B"] == 5


def test_no_ns_progression_means_no_coordination_bonus():
    # Both choose NS but A has no NS cars and road is empty: no actual progression.
    state = {
        "A": {"NS": 0, "EW": 4},
        "B": {"NS": 0, "EW": 5},
        "road_occupancy": 0,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    outcome = evaluate_profile(state, "NS", "NS")
    assert outcome["transferred_A"] == 0
    assert outcome["received_B"] == 0
    assert outcome["coordination"] == 0
    assert outcome["payoff_A"] == 0
    assert outcome["payoff_B"] == 0


def test_road_full_spillback_and_penalty():
    state = {
        "A": {"NS": 6, "EW": 0},
        "B": {"NS": 0, "EW": 0},
        "road_occupancy": 6,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    outcome = evaluate_profile(state, "NS", "EW")
    assert outcome["transferred_A"] == 0
    assert outcome["blocked_A"] == 6
    assert outcome["payoff_A"] == -12
    assert outcome["payoff_B"] == 0


def test_b_queue_full_backpressure_limits_receipt():
    state = {
        "A": {"NS": 6, "EW": 0},
        "B": {"NS": 6, "EW": 0},
        "road_occupancy": 6,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    # B serves 6 NS, freeing space, so it can receive up to 6; if B queue were
    # not served (B EW), road stays full and A is blocked.
    ns_ns = evaluate_profile(state, "NS", "NS")
    assert ns_ns["served_B_NS"] == 6
    assert ns_ns["received_B"] == 6
    assert ns_ns["transferred_A"] == 6
    assert ns_ns["blocked_A"] == 0

    ns_ew = evaluate_profile(state, "NS", "EW")
    assert ns_ew["received_B"] == 0
    assert ns_ew["transferred_A"] == 0
    assert ns_ew["blocked_A"] == 6


def test_dominance_state_matrices_match_issue():
    payoff_A, payoff_B = build_payoffs(DOMINANCE_STATE)
    np.testing.assert_allclose(payoff_A, np.array([[0.0, 0.0], [5.0, 5.0]]))
    np.testing.assert_allclose(payoff_B, np.array([[2.0, 5.0], [2.0, 5.0]]))


@pytest.mark.parametrize(
    "bad_state",
    [
        {},
        {"A": {"NS": 1, "EW": 1}, "B": {"NS": 1, "EW": 1}},
        {**SHARED_STATE, "extra": 1},
        {**SHARED_STATE, "A": {"NS": 1}},
        {**SHARED_STATE, "A": {"NS": -1, "EW": 1}},
        {**SHARED_STATE, "A": {"NS": 1.5, "EW": 1}},
        {**SHARED_STATE, "A": {"NS": True, "EW": 1}},
        {**SHARED_STATE, "road_occupancy": 7},
        {**SHARED_STATE, "road_capacity": -1},
        {**SHARED_STATE, "B": {"NS": 7, "EW": 1}},
        {**SHARED_STATE, "B_queue_capacity": 1},
        {**SHARED_STATE, "road_occupancy": "2"},
    ],
)
def test_build_payoffs_rejects_invalid_states(bad_state):
    with pytest.raises(ValueError):
        build_payoffs(bad_state)


def test_evaluate_profile_rejects_red_and_unknown_actions():
    with pytest.raises(ValueError):
        evaluate_profile(SHARED_STATE, "RED", "NS")
    with pytest.raises(ValueError):
        evaluate_profile(SHARED_STATE, "NS", "RED")


def test_shared_example_pure_nash_equilibria():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)

    assert pure_nash(payoff_A, payoff_B) == [("NS", "NS"), ("EW", "EW")]
    assert find_pure_nash(payoff_A, payoff_B) == [("NS", "NS"), ("EW", "EW")]


def test_is_pure_nash_helper():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)

    assert is_pure_nash(payoff_A, payoff_B, ("NS", "NS"))
    assert is_pure_nash(payoff_A, payoff_B, ("EW", "EW"))
    assert not is_pure_nash(payoff_A, payoff_B, ("NS", "EW"))
    assert not is_pure_nash(payoff_A, payoff_B, ("EW", "NS"))


def test_different_queue_sizes_change_equilibria():
    state_ew_only = {
        "A": {"NS": 0, "EW": 6},
        "B": {"NS": 0, "EW": 6},
        "road_occupancy": 0,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    payoff_A, payoff_B = build_payoffs(state_ew_only)
    assert pure_nash(payoff_A, payoff_B) == [("EW", "EW")]

    state_ns_only = {
        "A": {"NS": 6, "EW": 0},
        "B": {"NS": 6, "EW": 0},
        "road_occupancy": 0,
        "road_capacity": 6,
        "B_queue_capacity": 6,
    }
    payoff_A, payoff_B = build_payoffs(state_ns_only)
    assert pure_nash(payoff_A, payoff_B) == [("NS", "NS")]


def test_game_with_no_pure_nash_equilibrium():
    payoff_A = [[1.0, 0.0], [0.0, 1.0]]
    payoff_B = [[0.0, 1.0], [1.0, 0.0]]

    assert pure_nash(payoff_A, payoff_B) == []


def test_pure_nash_tolerance():
    near_indifferent = [[1.0, 1.0], [1.0 + 1e-12, 0.0]]
    assert ("NS", "NS") in pure_nash(
        near_indifferent, near_indifferent, tol=1e-9
    )


def test_pure_nash_rejects_red_and_3x3_assumptions():
    payoff_2x2 = [[1.0, 2.0], [3.0, 4.0]]
    payoff_3x3 = np.zeros((3, 3))

    with pytest.raises(ValueError):
        pure_nash(payoff_2x2, payoff_2x2, actions=("NS", "RED"))
    with pytest.raises(ValueError):
        pure_nash(payoff_2x2, payoff_2x2, actions=("NS", "EW", "RED"))
    with pytest.raises(ValueError):
        pure_nash(payoff_3x3, payoff_3x3, actions=("NS", "EW", "RED"))
    with pytest.raises(ValueError):
        pure_nash(payoff_3x3, payoff_3x3)
    with pytest.raises(ValueError):
        is_pure_nash(payoff_2x2, payoff_2x2, ("NS", "RED"))


def test_pure_nash_validates_inputs():
    payoff_2x2 = [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(ValueError):
        pure_nash([[1.0, 2.0]], payoff_2x2)  # wrong shape
    with pytest.raises(ValueError):
        pure_nash(
            [[1.0, float("nan")], [3.0, 4.0]], payoff_2x2
        )
    with pytest.raises(ValueError):
        pure_nash(payoff_2x2, payoff_2x2, tol=-1.0)
