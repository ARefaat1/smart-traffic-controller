"""Iterated elimination of strictly dominated strategies (IESDS).

Owner: Motassem

Works on the two-action 2x2 game over ``("NS", "EW")``; ``"RED"`` and 3x3
games are rejected. Each round finds every action strictly dominated by
another surviving pure action for both players on the current reduced game,
removes them simultaneously, and repeats until no strictly dominated action
remains. This handles:

* games with no elimination,
* games where one or both players have a strictly dominated action,
* termination at a 1x1 reduced game.

The result is computed dynamically from the supplied payoff matrices and is
never hard-coded to the shared example.
"""

from __future__ import annotations

import numpy as np

from traffic.game_theory.dominance import (
    _strictly_dominated_map,
    _validate_actions,
    _validate_matrix,
    _validate_tol,
)
from traffic.game_theory.normal_form import ACTIONS


def iesds(payoff_A, payoff_B, actions=ACTIONS, tol=1e-9):
    """Iteratively eliminate strictly dominated actions for both players.

    Args:
        payoff_A: 2x2 payoff matrix for A (rows = A actions, columns = B
            actions in ``actions`` order).
        payoff_B: 2x2 payoff matrix for B with the same indexing.
        actions: Must be exactly ``("NS", "EW")``.
        tol: Non-negative strict-comparison tolerance.

    Returns:
        dict:
            ``surviving_actions``: ``{"A": [...], "B": [...]}`` in original
            action order.
            ``payoff_A`` / ``payoff_B``: reduced NumPy arrays indexed by the
            surviving actions (shape ``(len(A), len(B))``).
            ``elimination_order``: list of dicts with keys ``round``,
            ``player``, ``action`` and ``dominated_by`` in elimination order
            (A before B within a round, in action order).
            ``eliminated_actions``: ``{"A": [...], "B": [...]}`` listing
            removed actions per player.
    """
    action_labels = _validate_actions(actions)
    tol_value = _validate_tol(tol)
    matrix_A = _validate_matrix(payoff_A, "payoff_A").copy()
    matrix_B = _validate_matrix(payoff_B, "payoff_B").copy()

    surviving = {"A": list(action_labels), "B": list(action_labels)}
    eliminated = {"A": [], "B": []}
    elimination_order = []
    round_number = 1

    while True:
        dominated_A = _strictly_dominated_map(
            matrix_A,
            surviving["A"],
            surviving["B"],
            "A",
            tol_value,
        )
        dominated_B = _strictly_dominated_map(
            matrix_B,
            surviving["A"],
            surviving["B"],
            "B",
            tol_value,
        )

        if not dominated_A and not dominated_B:
            break

        for player, dominated_map in (("A", dominated_A), ("B", dominated_B)):
            for action in list(surviving[player]):
                if action in dominated_map:
                    dominator = dominated_map[action]
                    eliminated[player].append(action)
                    elimination_order.append(
                        {
                            "round": round_number,
                            "player": player,
                            "action": action,
                            "dominated_by": dominator,
                        }
                    )

        keep_rows = [
            index
            for index, action in enumerate(surviving["A"])
            if action not in dominated_A
        ]
        keep_cols = [
            index
            for index, action in enumerate(surviving["B"])
            if action not in dominated_B
        ]

        surviving["A"] = [surviving["A"][index] for index in keep_rows]
        surviving["B"] = [surviving["B"][index] for index in keep_cols]
        matrix_A = matrix_A[np.ix_(keep_rows, keep_cols)]
        matrix_B = matrix_B[np.ix_(keep_rows, keep_cols)]
        round_number += 1

    return {
        "surviving_actions": {
            "A": list(surviving["A"]),
            "B": list(surviving["B"]),
        },
        "payoff_A": matrix_A,
        "payoff_B": matrix_B,
        "elimination_order": elimination_order,
        "eliminated_actions": eliminated,
    }


# Alias for callers that prefer an explicit verb.
iterated_elimination = iesds
