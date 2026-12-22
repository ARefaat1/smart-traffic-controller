"""Best-response calculation for the two-action traffic game.

Owner: Motassem

Actions are exactly ``("NS", "EW")``; there is no ``"RED"`` action and no 3x3
game. A best response is computed for each player against each pure action of
the opponent on the 2x2 payoff matrices. Ties are returned in full (all
actions within ``tol`` of the maximum), in ``ACTIONS`` order.
"""

from __future__ import annotations

import numpy as np

from traffic.game_theory.dominance import (
    _validate_actions,
    _validate_matrix,
    _validate_player,
    _validate_tol,
)
from traffic.game_theory.normal_form import ACTIONS


def best_response(
    payoff, player, opponent_action, actions=ACTIONS, tol=1e-9
):
    """Return every best response for *player* against *opponent_action*.

    Args:
        payoff: Player's 2x2 payoff matrix (rows = A actions, columns = B
            actions).
        player: ``"A"`` or ``"B"``.
        opponent_action: The opponent's fixed pure action.
        actions: Must be exactly ``("NS", "EW")``.
        tol: Non-negative tolerance for treating payoffs as tied.

    Returns:
        list[str]: All best-response actions in ``actions`` order.
    """
    action_labels = _validate_actions(actions)
    tol_value = _validate_tol(tol)
    player = _validate_player(player)
    matrix = _validate_matrix(payoff, f"payoff_{player}")

    if opponent_action not in action_labels:
        raise ValueError(
            f"opponent_action must be one of {action_labels}; "
            f"got {opponent_action!r}."
        )

    if player == "A":
        # B plays column j; A compares payoffs down that column.
        column = action_labels.index(opponent_action)
        values = matrix[:, column]
        best_value = float(np.max(values))
        return [
            action_labels[index]
            for index in range(len(action_labels))
            if values[index] >= best_value - tol_value
        ]

    # A plays row i; B compares payoffs across that row.
    row = action_labels.index(opponent_action)
    values = matrix[row, :]
    best_value = float(np.max(values))
    return [
        action_labels[index]
        for index in range(len(action_labels))
        if values[index] >= best_value - tol_value
    ]


def best_responses(payoff_A, payoff_B, actions=ACTIONS, tol=1e-9):
    """Compute best responses for both players against every opponent action.

    Returns:
        dict: ``{"A": {opponent_action: [best responses]}, "B": {...}}``.
        For example, on the shared example::

            {
                "A": {"NS": ["NS"], "EW": ["EW"]},
                "B": {"NS": ["NS"], "EW": ["EW"]},
            }
    """
    action_labels = _validate_actions(actions)
    tol_value = _validate_tol(tol)
    matrix_A = _validate_matrix(payoff_A, "payoff_A")
    matrix_B = _validate_matrix(payoff_B, "payoff_B")

    return {
        "A": {
            opponent: best_response(
                matrix_A,
                "A",
                opponent,
                actions=action_labels,
                tol=tol_value,
            )
            for opponent in action_labels
        },
        "B": {
            opponent: best_response(
                matrix_B,
                "B",
                opponent,
                actions=action_labels,
                tol=tol_value,
            )
            for opponent in action_labels
        },
    }


# Aliases for callers that prefer explicit verbs.
find_best_responses = best_responses
calculate_best_responses = best_responses
