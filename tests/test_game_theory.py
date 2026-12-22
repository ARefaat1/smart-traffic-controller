"""Game theory tests (shared file: others add their cases here).

Owner: Motassem

Covers the two-action (``NS`` / ``EW``) normal-form game, strict dominance,
iterated elimination of strictly dominated strategies (IESDS), and best
responses, including the shared example and additional states.
"""

import numpy as np
import pytest

from traffic.game_theory.best_response import (
    best_response,
    best_responses,
    calculate_best_responses,
    find_best_responses,
)
from traffic.game_theory.dominance import (
    analyze_dominance,
    dominance_analysis,
    find_strict_dominator,
    is_strictly_dominated,
    strictly_dominated_actions,
    strictly_dominates,
)
from traffic.game_theory.iesds import iesds, iterated_elimination
from traffic.game_theory.normal_form import ACTIONS, build_payoffs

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


def test_actions_are_two_action_only():
    assert ACTIONS == ("NS", "EW")
    assert "RED" not in ACTIONS


def test_shared_example_payoff_matrices():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    np.testing.assert_allclose(payoff_A, EXPECTED_SHARED_A)
    np.testing.assert_allclose(payoff_B, EXPECTED_SHARED_B)


def test_shared_example_has_no_strictly_dominated_action():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)

    assert analyze_dominance(payoff_A, payoff_B) == {"A": {}, "B": {}}
    assert dominance_analysis(payoff_A, payoff_B) == {"A": {}, "B": {}}
    assert strictly_dominated_actions(payoff_A, "A") == {}
    assert strictly_dominated_actions(payoff_B, "B") == {}

    for player, matrix in (("A", payoff_A), ("B", payoff_B)):
        for action in ACTIONS:
            assert find_strict_dominator(matrix, player, action) is None
            assert not is_strictly_dominated(matrix, player, action)

    # Neither action strictly dominates the other for either player.
    assert not strictly_dominates(payoff_A, "A", "NS", "EW")
    assert not strictly_dominates(payoff_A, "A", "EW", "NS")
    assert not strictly_dominates(payoff_B, "B", "NS", "EW")
    assert not strictly_dominates(payoff_B, "B", "EW", "NS")


def test_shared_example_iesds_leaves_both_actions_for_both_players():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    result = iesds(payoff_A, payoff_B)

    assert result["surviving_actions"] == {
        "A": ["NS", "EW"],
        "B": ["NS", "EW"],
    }
    assert result["elimination_order"] == []
    assert result["eliminated_actions"] == {"A": [], "B": []}
    assert result["payoff_A"].shape == (2, 2)
    assert result["payoff_B"].shape == (2, 2)
    np.testing.assert_allclose(result["payoff_A"], payoff_A)
    np.testing.assert_allclose(result["payoff_B"], payoff_B)
    assert iterated_elimination(payoff_A, payoff_B)["surviving_actions"] == {
        "A": ["NS", "EW"],
        "B": ["NS", "EW"],
    }


def test_shared_example_best_responses():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    expected = {
        "A": {"NS": ["NS"], "EW": ["EW"]},
        "B": {"NS": ["NS"], "EW": ["EW"]},
    }

    assert best_responses(payoff_A, payoff_B) == expected
    assert find_best_responses(payoff_A, payoff_B) == expected
    assert calculate_best_responses(payoff_A, payoff_B) == expected

    assert best_response(payoff_A, "A", "NS") == ["NS"]
    assert best_response(payoff_A, "A", "EW") == ["EW"]
    assert best_response(payoff_B, "B", "NS") == ["NS"]
    assert best_response(payoff_B, "B", "EW") == ["EW"]


def test_dominance_state_payoff_matrices():
    payoff_A, payoff_B = build_payoffs(DOMINANCE_STATE)
    np.testing.assert_allclose(payoff_A, np.array([[0.0, 0.0], [5.0, 5.0]]))
    np.testing.assert_allclose(payoff_B, np.array([[2.0, 5.0], [2.0, 5.0]]))


def test_dominance_state_strict_dominance_reported_for_both_players():
    payoff_A, payoff_B = build_payoffs(DOMINANCE_STATE)

    expected = {"A": {"NS": "EW"}, "B": {"NS": "EW"}}
    assert analyze_dominance(payoff_A, payoff_B) == expected
    assert dominance_analysis(payoff_A, payoff_B) == expected
    assert strictly_dominated_actions(payoff_A, "A") == {"NS": "EW"}
    assert strictly_dominated_actions(payoff_B, "B") == {"NS": "EW"}

    assert strictly_dominates(payoff_A, "A", "EW", "NS")
    assert not strictly_dominates(payoff_A, "A", "NS", "EW")
    assert strictly_dominates(payoff_B, "B", "EW", "NS")
    assert not strictly_dominates(payoff_B, "B", "NS", "EW")

    assert find_strict_dominator(payoff_A, "A", "NS") == "EW"
    assert find_strict_dominator(payoff_A, "A", "EW") is None
    assert find_strict_dominator(payoff_B, "B", "NS") == "EW"
    assert find_strict_dominator(payoff_B, "B", "EW") is None

    assert is_strictly_dominated(payoff_A, "A", "NS")
    assert not is_strictly_dominated(payoff_A, "A", "EW")
    assert is_strictly_dominated(payoff_B, "B", "NS")
    assert not is_strictly_dominated(payoff_B, "B", "EW")


def test_dominance_state_iesds_leaves_ew_ew_as_1x1_game():
    payoff_A, payoff_B = build_payoffs(DOMINANCE_STATE)
    result = iesds(payoff_A, payoff_B)

    assert result["surviving_actions"] == {"A": ["EW"], "B": ["EW"]}
    assert result["eliminated_actions"] == {"A": ["NS"], "B": ["NS"]}
    assert result["elimination_order"] == [
        {"round": 1, "player": "A", "action": "NS", "dominated_by": "EW"},
        {"round": 1, "player": "B", "action": "NS", "dominated_by": "EW"},
    ]
    assert result["payoff_A"].shape == (1, 1)
    assert result["payoff_B"].shape == (1, 1)
    np.testing.assert_allclose(result["payoff_A"], np.array([[5.0]]))
    np.testing.assert_allclose(result["payoff_B"], np.array([[5.0]]))


def test_dominance_state_best_responses_are_ew():
    payoff_A, payoff_B = build_payoffs(DOMINANCE_STATE)
    assert best_responses(payoff_A, payoff_B) == {
        "A": {"NS": ["EW"], "EW": ["EW"]},
        "B": {"NS": ["EW"], "EW": ["EW"]},
    }


def test_state_dependence_ew_only_state_dominates_ns():
    payoff_A, payoff_B = build_payoffs(EW_ONLY_STATE)
    np.testing.assert_allclose(payoff_A, np.array([[0.0, 0.0], [6.0, 6.0]]))
    np.testing.assert_allclose(payoff_B, np.array([[0.0, 6.0], [0.0, 6.0]]))

    assert analyze_dominance(payoff_A, payoff_B) == {
        "A": {"NS": "EW"},
        "B": {"NS": "EW"},
    }
    result = iesds(payoff_A, payoff_B)
    assert result["surviving_actions"] == {"A": ["EW"], "B": ["EW"]}
    np.testing.assert_allclose(result["payoff_A"], np.array([[6.0]]))
    np.testing.assert_allclose(result["payoff_B"], np.array([[6.0]]))
    assert best_responses(payoff_A, payoff_B) == {
        "A": {"NS": ["EW"], "EW": ["EW"]},
        "B": {"NS": ["EW"], "EW": ["EW"]},
    }


def test_state_dependence_ns_only_state_dominates_ew():
    payoff_A, payoff_B = build_payoffs(NS_ONLY_STATE)
    np.testing.assert_allclose(
        payoff_A, np.array([[10.0, 6.0], [0.0, 0.0]])
    )
    np.testing.assert_allclose(
        payoff_B, np.array([[10.0, 0.0], [6.0, 0.0]])
    )

    # This state reverses which action is dominated compared with EW_ONLY_STATE.
    assert analyze_dominance(payoff_A, payoff_B) == {
        "A": {"EW": "NS"},
        "B": {"EW": "NS"},
    }
    result = iesds(payoff_A, payoff_B)
    assert result["surviving_actions"] == {"A": ["NS"], "B": ["NS"]}
    np.testing.assert_allclose(result["payoff_A"], np.array([[10.0]]))
    np.testing.assert_allclose(result["payoff_B"], np.array([[10.0]]))
    assert best_responses(payoff_A, payoff_B) == {
        "A": {"NS": ["NS"], "EW": ["NS"]},
        "B": {"NS": ["NS"], "EW": ["NS"]},
    }


def test_equal_payoffs_are_not_strict_dominance_and_best_response_returns_ties():
    payoff_A = np.array([[4.0, 4.0], [4.0, 4.0]])
    payoff_B = np.array([[2.0, 2.0], [2.0, 2.0]])

    assert analyze_dominance(payoff_A, payoff_B) == {"A": {}, "B": {}}
    assert best_responses(payoff_A, payoff_B) == {
        "A": {"NS": ["NS", "EW"], "EW": ["NS", "EW"]},
        "B": {"NS": ["NS", "EW"], "EW": ["NS", "EW"]},
    }
    result = iesds(payoff_A, payoff_B)
    assert result["surviving_actions"] == {
        "A": ["NS", "EW"],
        "B": ["NS", "EW"],
    }
    assert result["elimination_order"] == []


def test_best_response_tolerance_handles_near_ties():
    payoff_A = np.array([[1.0, 0.0], [1.0 + 1e-12, 0.0]])
    payoff_B = np.zeros((2, 2))

    assert best_response(payoff_A, "A", "NS", tol=1e-9) == ["NS", "EW"]
    assert best_response(payoff_A, "A", "NS", tol=0.0) == ["EW"]


def test_iesds_multiple_rounds_and_elimination_order():
    # Round 1: A's NS is strictly dominated by EW; B has no dominated action.
    # Round 2: after removing A's NS, B's NS becomes strictly dominated by EW.
    payoff_A = np.array([[0.0, 0.0], [5.0, 5.0]])
    payoff_B = np.array([[5.0, 0.0], [0.0, 5.0]])

    assert analyze_dominance(payoff_A, payoff_B) == {
        "A": {"NS": "EW"},
        "B": {},
    }
    result = iesds(payoff_A, payoff_B)

    assert result["surviving_actions"] == {"A": ["EW"], "B": ["EW"]}
    assert result["eliminated_actions"] == {"A": ["NS"], "B": ["NS"]}
    assert result["elimination_order"] == [
        {"round": 1, "player": "A", "action": "NS", "dominated_by": "EW"},
        {"round": 2, "player": "B", "action": "NS", "dominated_by": "EW"},
    ]
    assert result["payoff_A"].shape == (1, 1)
    assert result["payoff_B"].shape == (1, 1)
    np.testing.assert_allclose(result["payoff_A"], np.array([[5.0]]))
    np.testing.assert_allclose(result["payoff_B"], np.array([[5.0]]))


def test_iesds_with_no_pure_dominance_and_tradeoff_keeps_all():
    payoff = np.array([[5.0, 1.0], [3.0, 4.0]])
    assert analyze_dominance(payoff, payoff) == {"A": {}, "B": {}}
    result = iesds(payoff, payoff)
    assert result["surviving_actions"] == {
        "A": ["NS", "EW"],
        "B": ["NS", "EW"],
    }
    assert result["elimination_order"] == []


def test_strict_dominance_requires_strict_inequality_everywhere():
    # A's EW row equals NS on column NS and is worse on column EW: no dominance.
    payoff_A = np.array([[4.0, 5.0], [4.0, 4.0]])
    assert analyze_dominance(payoff_A, np.zeros((2, 2)))["A"] == {}
    assert not strictly_dominates(payoff_A, "A", "EW", "NS")
    assert not strictly_dominates(payoff_A, "A", "NS", "EW")


def test_modules_reject_red_and_3x3_assumptions():
    payoff_2x2 = np.array([[1.0, 2.0], [3.0, 4.0]])
    payoff_3x3 = np.zeros((3, 3))

    with pytest.raises(ValueError):
        strictly_dominated_actions(payoff_2x2, "A", actions=("NS", "RED"))
    with pytest.raises(ValueError):
        strictly_dominated_actions(
            payoff_2x2, "B", actions=("NS", "EW", "RED")
        )
    with pytest.raises(ValueError):
        strictly_dominated_actions(payoff_3x3, "A")
    with pytest.raises(ValueError):
        analyze_dominance(payoff_2x2, payoff_2x2, actions=("NS", "RED"))
    with pytest.raises(ValueError):
        analyze_dominance(payoff_3x3, payoff_3x3)

    with pytest.raises(ValueError):
        iesds(payoff_2x2, payoff_2x2, actions=("NS", "RED"))
    with pytest.raises(ValueError):
        iesds(payoff_2x2, payoff_2x2, actions=("NS", "EW", "RED"))
    with pytest.raises(ValueError):
        iesds(payoff_3x3, payoff_3x3)

    with pytest.raises(ValueError):
        best_response(payoff_2x2, "A", "RED")
    with pytest.raises(ValueError):
        best_response(payoff_2x2, "B", "RED")
    with pytest.raises(ValueError):
        best_response(payoff_2x2, "A", "NS", actions=("NS", "RED"))
    with pytest.raises(ValueError):
        best_response(np.zeros((3, 3)), "A", "NS")
    with pytest.raises(ValueError):
        best_responses(payoff_3x3, payoff_3x3)
    with pytest.raises(ValueError):
        best_responses(payoff_2x2, payoff_2x2, actions=("NS", "EW", "RED"))


@pytest.mark.parametrize(
    "bad_matrix",
    [
        [[1.0, 2.0]],
        [[1.0, 2.0], [3.0]],
        np.zeros((3, 3)),
        [[1.0, float("nan")], [3.0, 4.0]],
        [[1.0, float("inf")], [3.0, 4.0]],
        "not-a-matrix",
    ],
)
def test_dominance_and_iesds_validate_matrices(bad_matrix):
    good = [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(ValueError):
        strictly_dominated_actions(bad_matrix, "A")
    with pytest.raises(ValueError):
        analyze_dominance(bad_matrix, good)
    with pytest.raises(ValueError):
        iesds(bad_matrix, good)


def test_validation_errors_for_players_actions_and_tolerance():
    payoff = np.array([[1.0, 2.0], [3.0, 4.0]])

    with pytest.raises(ValueError):
        strictly_dominated_actions(payoff, "C")
    with pytest.raises(ValueError):
        strictly_dominated_actions(payoff, "A", tol=-1.0)
    with pytest.raises(ValueError):
        analyze_dominance(payoff, payoff, tol=-0.1)
    with pytest.raises(ValueError):
        strictly_dominates(payoff, "A", "RED", "NS")
    with pytest.raises(ValueError):
        find_strict_dominator(payoff, "A", "RED")
    with pytest.raises(ValueError):
        iesds(payoff, payoff, tol=-1.0)

    with pytest.raises(ValueError):
        best_response(payoff, "C", "NS")
    with pytest.raises(ValueError):
        best_response(payoff, "A", "RED")
    with pytest.raises(ValueError):
        best_response(payoff, "A", "NS", tol=-1.0)
    with pytest.raises(ValueError):
        best_response(np.zeros((3, 3)), "B", "NS")
    with pytest.raises(ValueError):
        best_responses(payoff, payoff, tol=-1.0)
