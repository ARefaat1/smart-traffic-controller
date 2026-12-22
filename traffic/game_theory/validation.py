"""Shared validators for two-action traffic game matrices and inputs."""

from __future__ import annotations

import numpy as np

from traffic.game_theory.normal_form import ACTIONS


def validate_actions(actions):
    """Validate that *actions* is exactly ``("NS", "EW")``."""
    labels = tuple(actions)
    if labels != ACTIONS:
        raise ValueError(
            "Only actions ('NS', 'EW') are supported; 'RED' and 3x3 games "
            "are not allowed."
        )
    return labels


def validate_tol(tol):
    """Validate that *tol* is a non-negative finite number."""
    if isinstance(tol, bool) or not isinstance(
        tol, (int, float, np.integer, np.floating)
    ):
        raise ValueError("tol must be a non-negative number.")
    value = float(tol)
    if not np.isfinite(value) or value < 0:
        raise ValueError("tol must be a non-negative finite number.")
    return value


def validate_matrix(matrix, name="payoff"):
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


def validate_player(player):
    """Validate that *player* is ``"A"`` or ``"B"``."""
    if player not in ("A", "B"):
        raise ValueError("player must be 'A' or 'B'.")
    return player

