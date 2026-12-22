"""Pure Nash equilibrium computation for the two-action traffic game.

Owner: Seif

Updated two-action design (issue #3):
    Actions are only ``("NS", "EW")`` and the normal-form game is two 2x2
    payoff matrices from ``build_payoffs(state)``. Both agents choose
    simultaneously. A pure profile ``(a, b)`` is a Nash equilibrium when A's
    action is a best response to B's action and B's action is a best response
    to A's action.

The shared example in the updated issue has two pure Nash equilibria:
``(NS, NS)`` and ``(EW, EW)``. Other queue states can produce different
equilibria, so they are computed dynamically for each state.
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


def pure_nash(payoff_A, payoff_B, actions=ACTIONS, tol=1e-9):
    """Find every pure-strategy Nash equilibrium of the 2x2 traffic game.

    Args:
        payoff_A: 2x2 array where ``payoff_A[i, j]`` is A's payoff when A
            plays ``actions[i]`` and B plays ``actions[j]``.
        payoff_B: 2x2 array with B's payoffs using the same indexing.
        actions: Must be exactly ``("NS", "EW")``; ``"RED"`` is rejected.
        tol: Non-negative tolerance used for floating-point comparisons.

    Returns:
        list[tuple[str, str]]: All pure Nash equilibria as ``(action_A,
        action_B)`` tuples in row-major order; empty if none exist.
    """
    if tol < 0:
        raise ValueError("tol must be non-negative.")

    action_labels = _validate_actions(actions)
    matrix_A = _validate_matrix(payoff_A, "payoff_A")
    matrix_B = _validate_matrix(payoff_B, "payoff_B")

    equilibria = []
    for i in range(2):
        for j in range(2):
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
    """Return True if *profile* is a pure Nash equilibrium of the 2x2 game."""
    if tol < 0:
        raise ValueError("tol must be non-negative.")
    action_labels = _validate_actions(actions)
    matrix_A = _validate_matrix(payoff_A, "payoff_A")
    matrix_B = _validate_matrix(payoff_B, "payoff_B")

    if not isinstance(profile, (tuple, list)) or len(profile) != 2:
        raise ValueError("profile must contain two action labels.")
    profile_A, profile_B = profile
    if profile_A not in action_labels or profile_B not in action_labels:
        raise ValueError(
            "profile actions must be 'NS' or 'EW'; 'RED' is not allowed."
        )

    i = action_labels.index(profile_A)
    j = action_labels.index(profile_B)
    return bool(
        matrix_A[i, j] >= np.max(matrix_A[:, j]) - tol
        and matrix_B[i, j] >= np.max(matrix_B[i, :]) - tol
    )


# Convenient alias for callers that prefer an explicit verb.
find_pure_nash = pure_nash
