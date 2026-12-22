"""Tests for the normal-form payoff builder and pure Nash equilibrium finder.

Owner: Seif (pure Nash equilibrium)
"""

import numpy as np
import pytest

from traffic.game_theory.normal_form import ACTIONS, build_payoffs
from traffic.game_theory.pure_nash import find_pure_nash, is_pure_nash, pure_nash

SHARED_STATE = {"A": {"NS": 6, "EW": 4}, "B": {"NS": 3, "EW": 5}}

EXPECTED_A = np.array(
    [
        [10.0, 6.0, 6.0],
        [4.0, 8.0, 4.0],
        [-2.0, -2.0, -2.0],
    ]
)
EXPECTED_B = np.array(
    [
        [7.0, 5.0, -2.0],
        [3.0, 9.0, -2.0],
        [3.0, 5.0, -2.0],
    ]
)


def test_shared_example_payoff_matrices():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)

    assert ACTIONS == ("NS", "EW", "RED")
    assert payoff_A.shape == (3, 3)
    assert payoff_B.shape == (3, 3)
    np.testing.assert_allclose(payoff_A, EXPECTED_A)
    np.testing.assert_allclose(payoff_B, EXPECTED_B)


def test_all_red_is_strictly_dominated_for_both_players():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    # For every opponent action, a green action pays more than All red (-2).
    assert np.all(payoff_A[:2, :] > payoff_A[2:3, :])
    assert np.all(payoff_B[:, :2] > payoff_B[:, 2:3])


@pytest.mark.parametrize(
    "bad_state",
    [
        {},
        {"A": {"NS": 1, "EW": 1}},
        {"A": {"NS": 1, "EW": 1}, "B": {"NS": 1, "EW": 1}, "C": {}},
        {"A": {"NS": 1}, "B": {"NS": 1, "EW": 1}},
        {"A": {"NS": -1, "EW": 1}, "B": {"NS": 1, "EW": 1}},
        {"A": {"NS": "1", "EW": 1}, "B": {"NS": 1, "EW": 1}},
        {"A": {"NS": True, "EW": 1}, "B": {"NS": 1, "EW": 1}},
        {"A": {"NS": float("nan"), "EW": 1}, "B": {"NS": 1, "EW": 1}},
        {"A": {"NS": float("inf"), "EW": 1}, "B": {"NS": 1, "EW": 1}},
    ],
)
def test_build_payoffs_rejects_invalid_states(bad_state):
    with pytest.raises(ValueError):
        build_payoffs(bad_state)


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
    assert not is_pure_nash(payoff_A, payoff_B, ("NS", "RED"))


def test_different_queue_sizes_change_equilibria():
    # Only EW has queued cars at both intersections, so (EW, EW) is the unique
    # pure equilibrium.
    state_ew_only = {"A": {"NS": 0, "EW": 6}, "B": {"NS": 0, "EW": 6}}
    payoff_A, payoff_B = build_payoffs(state_ew_only)
    assert pure_nash(payoff_A, payoff_B) == [("EW", "EW")]

    # Only NS has queued cars at both intersections, so (NS, NS) is unique.
    state_ns_only = {"A": {"NS": 6, "EW": 0}, "B": {"NS": 6, "EW": 0}}
    payoff_A, payoff_B = build_payoffs(state_ns_only)
    assert pure_nash(payoff_A, payoff_B) == [("NS", "NS")]


def test_game_with_no_pure_nash_equilibrium():
    # Matching-pennies style payoffs have no pure equilibrium.
    payoff_A = [[1.0, 0.0], [0.0, 1.0]]
    payoff_B = [[0.0, 1.0], [1.0, 0.0]]

    assert pure_nash(payoff_A, payoff_B, actions=("NS", "EW")) == []


def test_custom_action_labels_and_tolerance():
    payoff_A = [[1.0, 2.0], [2.0, 1.0]]
    payoff_B = [[1.0, 2.0], [2.0, 1.0]]

    assert pure_nash(payoff_A, payoff_B, actions=("Up", "Down")) == [
        ("Up", "Down"),
        ("Down", "Up"),
    ]

    # A tiny payoff difference within tol is treated as no profitable deviation.
    near_indifferent = [[1.0, 1.0], [1.0 + 1e-12, 0.0]]
    assert ("Up", "Up") in pure_nash(
        near_indifferent, near_indifferent, actions=("Up", "Down"), tol=1e-9
    )


def test_pure_nash_validates_inputs():
    with pytest.raises(ValueError):
        pure_nash([[1.0, 2.0]], [[1.0, 2.0]], actions=("NS", "EW"))  # not 2D
    with pytest.raises(ValueError):
        pure_nash([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0]], actions=("NS", "EW"))
    with pytest.raises(ValueError):
        pure_nash(
            [[1.0, 2.0], [3.0, 4.0]],
            [[1.0, 2.0], [3.0, 4.0]],
            actions=("NS", "EW", "RED"),
        )
    with pytest.raises(ValueError):
        pure_nash(
            [[1.0, 2.0], [3.0, 4.0]],
            [[1.0, 2.0], [3.0, 4.0]],
            actions=("NS", "EW"),
            tol=-1.0,
        )
    with pytest.raises(ValueError):
        pure_nash(
            [[1.0, float("nan")], [3.0, 4.0]],
            [[1.0, 2.0], [3.0, 4.0]],
            actions=("NS", "EW"),
        )
