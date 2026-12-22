"""Pure Nash equilibrium computation.

Owner: Seif

A pure strategy profile (a, b) is a pure Nash equilibrium if neither player
can obtain a strictly higher payoff by unilaterally switching to another
action, holding the opponent's action fixed.

The shared example in docs/project_plan.md has two pure Nash equilibria:
(NS, NS) and (EW, EW). Other queue sizes can give different equilibria, so
they are calculated from the payoff matrices for each state.
"""

from __future__ import annotations

import numpy as np

from traffic.game_theory.normal_form import ACTIONS


def _validate_matrix(matrix, name):
    """Return *matrix* as a finite 2D float array."""
    try:
        array = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric 2D array.") from exc

    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array.")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def pure_nash(payoff_A, payoff_B, actions=ACTIONS, tol=1e-9):
    """Find every pure-strategy Nash equilibrium of a symmetric two-player game.

    Args:
        payoff_A: 2D array where ``payoff_A[i, j]`` is player A's payoff when
            A plays ``actions[i]`` and B plays ``actions[j]``.
        payoff_B: 2D array with B's payoffs using the same indexing.
        actions: Sequence of action labels used by both players. Its length
            must equal the matrix dimension.
        tol: Non-negative tolerance used for floating-point comparisons.

    Returns:
        list[tuple[str, str]]: All pure Nash equilibria as ``(action_A,
        action_B)`` tuples, in row-major action order. Empty if none exist.
    """
    if tol < 0:
        raise ValueError("tol must be non-negative.")

    matrix_A = _validate_matrix(payoff_A, "payoff_A")
    matrix_B = _validate_matrix(payoff_B, "payoff_B")

    if matrix_A.shape != matrix_B.shape:
        raise ValueError("payoff_A and payoff_B must have the same shape.")

    n_rows, n_cols = matrix_A.shape
    action_labels = tuple(actions)
    if len(action_labels) != n_rows:
        raise ValueError(
            "actions must contain one label per row/column of the payoff matrices."
        )
    if n_rows != n_cols:
        raise ValueError("Payoff matrices must be square for a shared action set.")
    if len(set(action_labels)) != len(action_labels):
        raise ValueError("Action labels must be unique.")

    equilibria = []
    for i in range(n_rows):
        for j in range(n_cols):
            # A deviates by changing row i while B stays at column j.
            best_A = np.max(matrix_A[:, j])
            # B deviates by changing column j while A stays at row i.
            best_B = np.max(matrix_B[i, :])
            if (
                matrix_A[i, j] >= best_A - tol
                and matrix_B[i, j] >= best_B - tol
            ):
                equilibria.append((action_labels[i], action_labels[j]))

    return equilibria


def is_pure_nash(payoff_A, payoff_B, profile, actions=ACTIONS, tol=1e-9):
    """Return True if *profile* is a pure Nash equilibrium of the game."""
    action_labels = tuple(actions)
    try:
        profile_A, profile_B = profile
        i = action_labels.index(profile_A)
        j = action_labels.index(profile_B)
    except (TypeError, ValueError) as exc:
        raise ValueError("profile must contain two valid action labels.") from exc

    matrix_A = _validate_matrix(payoff_A, "payoff_A")
    matrix_B = _validate_matrix(payoff_B, "payoff_B")
    if matrix_A.shape != matrix_B.shape or matrix_A.shape != (
        len(action_labels),
        len(action_labels),
    ):
        raise ValueError("Payoff matrices must be square and match actions.")

    return bool(
        matrix_A[i, j] >= np.max(matrix_A[:, j]) - tol
        and matrix_B[i, j] >= np.max(matrix_B[i, :]) - tol
    )


# Convenient alias for callers that prefer an explicit verb.
find_pure_nash = pure_nash
