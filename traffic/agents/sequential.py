"""Extensive-form (sequential) game analysis for the two-action traffic game.

Owner: Kareem Balbaa

The live simulation remains simultaneous: both intersection agents choose
``"NS"`` or ``"EW"`` from the current state at the same time. This module
provides the separate game-theory analysis of the *sequential* version of the
same two-action 2x2 normal-form game, where one intersection moves first and
the other observes before choosing. There is no ``"RED"`` action and no 3x3
game.

Actions are exactly ``("NS", "EW")``. Payoff matrices follow the agreed
normal-form contract (see :mod:`traffic.game_theory.normal_form`): rows are
A's actions and columns are B's actions in ``ACTIONS`` order.

By default A moves first and B observes. The extensive-form tree is built
from the supplied payoff matrices (or from ``build_payoffs(state)`` via
:func:`backward_induction_from_state`) rather than hard-coding the shared
example. Backward induction solves each subgame from the leaves upward:

1. At every second-mover decision node, choose the action maximizing the
   second mover's payoff given the first mover's action (ties are reported in
   full and resolved deterministically in ``("NS", "EW")`` order).
2. At the first mover's root node, compare the resulting payoff for each first
   action and choose the maximizing action (same deterministic tie rule).

On the shared example with A moving first, B's best response is ``"NS"``
after A plays ``"NS"`` (8 vs 5) and ``"EW"`` after A plays ``"EW"`` (5 vs 4).
A compares 10 from ``"NS"`` with 4 from ``"EW"`` and chooses ``"NS"``, so
backward induction gives ``(NS, NS)`` with payoffs ``(10, 8)``.
"""

from __future__ import annotations

import numpy as np

from traffic.game_theory.normal_form import ACTIONS, build_payoffs


def _validate_actions(actions):
    labels = tuple(actions)
    if labels != ACTIONS:
        raise ValueError(
            "Only actions ('NS', 'EW') are supported; 'RED' and 3x3 games "
            "are not allowed."
        )
    return labels


def _validate_matrix(matrix, name):
    """Return *matrix* as a finite 2x2 float array."""
    try:
        array = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric 2x2 array.") from exc

    if array.shape != (2, 2):
        raise ValueError(
            f"{name} must be a 2x2 array over actions ('NS', 'EW'); "
            "3x3 matrices are not supported."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _validate_tol(tol):
    if isinstance(tol, bool) or not isinstance(
        tol, (int, float, np.integer, np.floating)
    ):
        raise ValueError("tol must be a non-negative finite number.")
    value = float(tol)
    if not np.isfinite(value) or value < 0:
        raise ValueError("tol must be a non-negative finite number.")
    return value


def _validate_first_mover(first_mover):
    if first_mover not in ("A", "B"):
        raise ValueError("first_mover must be 'A' or 'B'.")
    return first_mover


def _validate_inputs(payoff_A, payoff_B, actions=ACTIONS, first_mover="A"):
    action_labels = _validate_actions(actions)
    first = _validate_first_mover(first_mover)
    matrix_A = _validate_matrix(payoff_A, "payoff_A")
    matrix_B = _validate_matrix(payoff_B, "payoff_B")
    return action_labels, first, matrix_A, matrix_B


def _best_actions(values, actions, tol):
    """Return all actions within *tol* of the maximum value, in action order."""
    values = np.asarray(values, dtype=float)
    best_value = float(np.max(values))
    return [
        action
        for action, value in zip(actions, values)
        if best_value - float(value) <= tol
    ]


def _terminal_node(action_A, action_B, matrix_A, matrix_B):
    i = ACTIONS.index(action_A)
    j = ACTIONS.index(action_B)
    payoff_A = float(matrix_A[i, j])
    payoff_B = float(matrix_B[i, j])
    return {
        "type": "terminal",
        "player": None,
        "actions": (action_A, action_B),
        "profile": {"A": action_A, "B": action_B},
        "payoff_A": payoff_A,
        "payoff_B": payoff_B,
        "payoffs": {"A": payoff_A, "B": payoff_B},
    }


def build_extensive_form(
    payoff_A,
    payoff_B,
    actions=ACTIONS,
    first_mover="A",
):
    """Build the two-action extensive-form game tree.

    Args:
        payoff_A: 2x2 payoff matrix for A (rows = A actions, columns = B
            actions in ``actions`` order).
        payoff_B: 2x2 payoff matrix for B with the same indexing.
        actions: Must be exactly ``("NS", "EW")``; ``"RED"`` is rejected.
        first_mover: ``"A"`` (default) or ``"B"``.

    Returns:
        dict: Root decision node. Decision nodes have ``type == "decision"``,
        ``player`` (``"A"`` or ``"B"``) and ``children`` keyed by action.
        Terminal nodes have ``type == "terminal"``, ``actions`` as
        ``(action_A, action_B)``, ``profile`` as a dict, and both players'
        payoffs.
    """
    action_labels, first, matrix_A, matrix_B = _validate_inputs(
        payoff_A, payoff_B, actions=actions, first_mover=first_mover
    )
    second = "B" if first == "A" else "A"

    if first == "A":
        root_children = {}
        for action_A in action_labels:
            second_children = {}
            for action_B in action_labels:
                second_children[action_B] = _terminal_node(
                    action_A, action_B, matrix_A, matrix_B
                )
            root_children[action_A] = {
                "type": "decision",
                "player": second,
                "action_from_parent": action_A,
                "parent_player": first,
                "children": second_children,
            }
    else:
        root_children = {}
        for action_B in action_labels:
            second_children = {}
            for action_A in action_labels:
                second_children[action_A] = _terminal_node(
                    action_A, action_B, matrix_A, matrix_B
                )
            root_children[action_B] = {
                "type": "decision",
                "player": second,
                "action_from_parent": action_B,
                "parent_player": first,
                "children": second_children,
            }

    return {
        "type": "decision",
        "player": first,
        "children": root_children,
    }


def backward_induction(
    payoff_A,
    payoff_B,
    actions=ACTIONS,
    tol=1e-9,
    first_mover="A",
):
    """Solve the two-action sequential game by backward induction.

    Args:
        payoff_A: 2x2 payoff matrix for A (rows = A actions, columns = B
            actions in ``actions`` order).
        payoff_B: 2x2 payoff matrix for B with the same indexing.
        actions: Must be exactly ``("NS", "EW")``; ``"RED"`` is rejected.
        tol: Non-negative tolerance for payoff comparisons and ties.
        first_mover: ``"A"`` (default) or ``"B"``. The live simulation remains
            simultaneous; this only selects who moves first in the
            extensive-form analysis.

    Returns:
        dict with:
            ``first_mover`` / ``second_mover``: player labels.
            ``outcome``: ``(action_A, action_B)`` backward-induction outcome.
            ``actions`` / ``profile``: ``{"A": ..., "B": ...}`` outcome.
            ``path``: ``[(first_mover, action), (second_mover, action)]``.
            ``action_path``: actions in move order.
            ``payoff_A`` / ``payoff_B`` / ``payoffs``: outcome payoffs.
            ``best_responses``: second mover's full best-response list at
            each first-mover decision node.
            ``first_mover_best_actions``: all optimal first-mover actions.
            ``tree``: the extensive-form game tree.
            ``note``: human-readable explanation of the outcome and ties.

    The shared example with A first gives ``outcome == ("NS", "NS")`` and
    payoffs ``payoff_A == 10``, ``payoff_B == 8``.
    """
    tol_value = _validate_tol(tol)
    action_labels, first, matrix_A, matrix_B = _validate_inputs(
        payoff_A, payoff_B, actions=actions, first_mover=first_mover
    )
    second = "B" if first == "A" else "A"
    tree = build_extensive_form(
        matrix_A, matrix_B, actions=action_labels, first_mover=first
    )

    if first == "A":
        # B observes A's action and chooses a best response at each node.
        b_best_responses = {}
        b_chosen = {}
        branch_payoffs_A = []
        for i, action_A in enumerate(action_labels):
            values_B = [matrix_B[i, j] for j in range(len(action_labels))]
            best_B = _best_actions(values_B, action_labels, tol_value)
            b_best_responses[action_A] = best_B
            chosen_B = best_B[0]
            b_chosen[action_A] = chosen_B
            j = action_labels.index(chosen_B)
            branch_payoffs_A.append(float(matrix_A[i, j]))

        a_best_actions = _best_actions(
            branch_payoffs_A, action_labels, tol_value
        )
        chosen_A = a_best_actions[0]
        chosen_B = b_chosen[chosen_A]
        i = action_labels.index(chosen_A)
        j = action_labels.index(chosen_B)
        best_responses = {"B": b_best_responses}
        first_mover_best_actions = a_best_actions
        action_path = (chosen_A, chosen_B)
        path = [("A", chosen_A), ("B", chosen_B)]
        payoff_A = float(matrix_A[i, j])
        payoff_B = float(matrix_B[i, j])
        tie_note = ""
        if len(a_best_actions) > 1:
            tie_note = (
                " A is indifferent between "
                + ", ".join(a_best_actions)
                + f"; {chosen_A} is reported first in action order."
            )
    else:
        # A observes B's action and chooses a best response at each node.
        a_best_responses = {}
        a_chosen = {}
        branch_payoffs_B = []
        for j, action_B in enumerate(action_labels):
            values_A = [matrix_A[i, j] for i in range(len(action_labels))]
            best_A = _best_actions(values_A, action_labels, tol_value)
            a_best_responses[action_B] = best_A
            chosen_A = best_A[0]
            a_chosen[action_B] = chosen_A
            i = action_labels.index(chosen_A)
            branch_payoffs_B.append(float(matrix_B[i, j]))

        b_best_actions = _best_actions(
            branch_payoffs_B, action_labels, tol_value
        )
        chosen_B = b_best_actions[0]
        chosen_A = a_chosen[chosen_B]
        i = action_labels.index(chosen_A)
        j = action_labels.index(chosen_B)
        best_responses = {"A": a_best_responses}
        first_mover_best_actions = b_best_actions
        action_path = (chosen_B, chosen_A)
        path = [("B", chosen_B), ("A", chosen_A)]
        payoff_A = float(matrix_A[i, j])
        payoff_B = float(matrix_B[i, j])
        tie_note = ""
        if len(b_best_actions) > 1:
            tie_note = (
                " B is indifferent between "
                + ", ".join(b_best_actions)
                + f"; {chosen_B} is reported first in action order."
            )

    outcome = (chosen_A, chosen_B)
    return {
        "first_mover": first,
        "second_mover": second,
        "outcome": outcome,
        "actions": {"A": chosen_A, "B": chosen_B},
        "profile": {"A": chosen_A, "B": chosen_B},
        "path": path,
        "action_path": action_path,
        "payoff_A": payoff_A,
        "payoff_B": payoff_B,
        "payoffs": {"A": payoff_A, "B": payoff_B},
        "best_responses": best_responses,
        "first_mover_best_actions": first_mover_best_actions,
        "tree": tree,
        "note": (
            f"Backward induction with {first} moving first gives "
            f"({chosen_A}, {chosen_B}) with payoffs "
            f"({payoff_A:g}, {payoff_B:g}).{tie_note}"
        ),
    }


def backward_induction_from_state(
    state,
    actions=ACTIONS,
    tol=1e-9,
    first_mover="A",
):
    """Build payoffs with ``build_payoffs(state)`` and solve sequentially."""
    payoff_A, payoff_B = build_payoffs(state)
    return backward_induction(
        payoff_A,
        payoff_B,
        actions=actions,
        tol=tol,
        first_mover=first_mover,
    )


# Convenient aliases for callers that prefer explicit names.
solve_sequential_game = backward_induction
sequential_nash = backward_induction
extensive_form = build_extensive_form
extensive_form_game = build_extensive_form
game_tree = build_extensive_form
solve_extensive_form = backward_induction
sequential_from_state = backward_induction_from_state
