"""Strict dominance analysis for the two-action traffic game.

Owner: Motassem

The game has exactly two actions, ``("NS", "EW")``. There is no ``"RED"``
action and no 3x3 game. Payoff matrices are 2x2 NumPy-compatible arrays with
rows = A's action and columns = B's action in ``ACTIONS`` order.

Definitions
-----------
For player A, pure action ``a`` is strictly dominated by pure action ``b`` if

    payoff_A[b, j] > payoff_A[a, j]   for every pure action j of B.

For player B, pure action ``a`` is strictly dominated by pure action ``b`` if

    payoff_B[i, b] > payoff_B[i, a]   for every pure action i of A.

The comparison is strict for every opponent action and uses a small numerical
tolerance (``tol``) to avoid floating-point noise. Weak dominance is not
reported. The analysis is state-dependent: no action is assumed to be always
dominated, and ``"RED"`` is never special-cased.
"""

from __future__ import annotations

import numpy as np

from traffic.game_theory.normal_form import ACTIONS


def _validate_actions(actions):
    labels = tuple(actions)
    if labels != ACTIONS:
        raise ValueError(
            "Only actions ('NS', 'EW') are supported; 'RED' and 3x3 games "
            "are not allowed."
        )
    return labels


def _validate_tol(tol):
    if isinstance(tol, bool) or not isinstance(
        tol, (int, float, np.integer, np.floating)
    ):
        raise ValueError("tol must be a non-negative number.")
    value = float(tol)
    if not np.isfinite(value) or value < 0:
        raise ValueError("tol must be a non-negative finite number.")
    return value


def _validate_matrix(matrix, name="payoff"):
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


def _validate_player(player):
    if player not in ("A", "B"):
        raise ValueError("player must be 'A' or 'B'.")
    return player


def _strictly_dominated_map(
    matrix, row_actions, col_actions, player, tol
):
    """Map each strictly dominated action of *player* to a dominator.

    ``matrix`` has shape ``(len(row_actions), len(col_actions))`` and uses
    rows for A's actions and columns for B's actions. This helper also works
    on reduced matrices during IESDS, where each player may have fewer than
    two surviving actions.
    """
    array = np.asarray(matrix, dtype=float)
    dominated = {}

    if player == "A":
        for own_index, action in enumerate(row_actions):
            for other_index, other in enumerate(row_actions):
                if other_index == own_index:
                    continue
                if np.all(
                    array[other_index, :] > array[own_index, :] + tol
                ):
                    dominated[action] = other
                    break
    else:
        for own_index, action in enumerate(col_actions):
            for other_index, other in enumerate(col_actions):
                if other_index == own_index:
                    continue
                if np.all(
                    array[:, other_index] > array[:, own_index] + tol
                ):
                    dominated[action] = other
                    break

    return dominated


def strictly_dominated_actions(
    payoff, player, actions=ACTIONS, tol=1e-9
):
    """Return ``{dominated_action: dominator}`` for *player*.

    Args:
        payoff: Player's 2x2 payoff matrix (rows = A actions, columns = B
            actions). For player ``"A"`` rows are compared; for player ``"B"``
            columns are compared.
        player: ``"A"`` or ``"B"``.
        actions: Must be exactly ``("NS", "EW")``.
        tol: Non-negative strict-comparison tolerance.

    Returns:
        dict[str, str]: Mapping from each strictly dominated pure action to
        the pure action that strictly dominates it. Empty if none exist.
    """
    action_labels = _validate_actions(actions)
    tol_value = _validate_tol(tol)
    player = _validate_player(player)
    matrix = _validate_matrix(payoff, f"payoff_{player}")

    return _strictly_dominated_map(
        matrix, action_labels, action_labels, player, tol_value
    )


def analyze_dominance(payoff_A, payoff_B, actions=ACTIONS, tol=1e-9):
    """Report strict dominance for both players.

    Returns:
        dict: ``{"A": {dominated: dominator, ...}, "B": {...}}``.
    """
    action_labels = _validate_actions(actions)
    tol_value = _validate_tol(tol)
    matrix_A = _validate_matrix(payoff_A, "payoff_A")
    matrix_B = _validate_matrix(payoff_B, "payoff_B")

    return {
        "A": _strictly_dominated_map(
            matrix_A, action_labels, action_labels, "A", tol_value
        ),
        "B": _strictly_dominated_map(
            matrix_B, action_labels, action_labels, "B", tol_value
        ),
    }


# Alias matching the naming style of pure_nash.find_pure_nash.
dominance_analysis = analyze_dominance


def strictly_dominates(
    payoff,
    player,
    dominator,
    dominated,
    actions=ACTIONS,
    tol=1e-9,
):
    """Return True if *dominator* strictly dominates *dominated*.

    Both actions must belong to ``actions``. Equal payoffs on any opponent
    action mean the dominance is not strict, so False is returned.
    """
    action_labels = _validate_actions(actions)
    tol_value = _validate_tol(tol)
    player = _validate_player(player)
    matrix = _validate_matrix(payoff, f"payoff_{player}")

    for action in (dominator, dominated):
        if action not in action_labels:
            raise ValueError(
                f"Action must be one of {action_labels}; got {action!r}."
            )

    dominator_index = action_labels.index(dominator)
    dominated_index = action_labels.index(dominated)

    if player == "A":
        return bool(
            np.all(
                matrix[dominator_index, :]
                > matrix[dominated_index, :] + tol_value
            )
        )
    return bool(
        np.all(
            matrix[:, dominator_index]
            > matrix[:, dominated_index] + tol_value
        )
    )


def find_strict_dominator(
    payoff, player, action, actions=ACTIONS, tol=1e-9
):
    """Return the pure action strictly dominating *action*, or None."""
    action_labels = _validate_actions(actions)
    if action not in action_labels:
        raise ValueError(
            f"Action must be one of {action_labels}; got {action!r}."
        )
    dominated = strictly_dominated_actions(
        payoff, player, actions=action_labels, tol=tol
    )
    return dominated.get(action)


def is_strictly_dominated(
    payoff, player, action, actions=ACTIONS, tol=1e-9
):
    """Return True if *action* is strictly dominated by another pure action."""
    return (
        find_strict_dominator(
            payoff, player, action, actions=actions, tol=tol
        )
        is not None
    )
