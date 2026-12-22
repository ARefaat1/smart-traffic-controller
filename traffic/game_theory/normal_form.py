"""Normal-form payoff builder for the two-intersection traffic game.

Owner: Refaat (interface aligned to docs/project_plan.md during Seif's review)

Agreed interface (docs/project_plan.md):
    build_payoffs(state) returns two 3x3 NumPy arrays, one for A and one for B.

State format:
    {"A": {"NS": 6, "EW": 4}, "B": {"NS": 3, "EW": 5}}

Actions:
    "NS", "EW", "RED" (All red)

Payoffs:
    A green action clears min(queue, 6) cars. If both agents choose the same
    green direction they each receive a coordination bonus of 4 ("green wave").
    All red always pays -2, so it is strictly dominated.
"""

from __future__ import annotations

import numpy as np

ACTIONS = ("NS", "EW", "RED")

GREEN_CAPACITY = 6
COORDINATION_BONUS = 4
ALL_RED_PAYOFF = -2


def _validate_state(state):
    """Validate the agreed state dictionary and return queue values."""
    if not isinstance(state, dict) or set(state) != {"A", "B"}:
        raise ValueError("State must contain exactly A and B.")

    for intersection in ("A", "B"):
        queues = state[intersection]
        if not isinstance(queues, dict) or set(queues) != {"NS", "EW"}:
            raise ValueError(f"{intersection} must contain NS and EW queues.")

        for direction in ("NS", "EW"):
            value = queues[direction]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Queue lengths must be numeric.")
            if not np.isfinite(value) or value < 0:
                raise ValueError("Queue lengths must be non-negative.")


def _green_payoff(queue_length, own_action, other_action):
    """Payoff for a green action: cars cleared plus coordination bonus."""
    cleared = min(queue_length, GREEN_CAPACITY)
    coordination = (
        COORDINATION_BONUS
        if own_action == other_action and own_action != "RED"
        else 0
    )
    return cleared + coordination


def build_payoffs(state):
    """Build the 3x3 normal-form payoff matrices for intersections A and B.

    Args:
        state: Current queues for intersections A and B, for example
            ``{"A": {"NS": 6, "EW": 4}, "B": {"NS": 3, "EW": 5}}``.

    Returns:
        tuple: ``(payoff_A, payoff_B)``, both 3x3 NumPy arrays whose rows
        correspond to A's action and columns to B's action, in ``ACTIONS``
        order ``("NS", "EW", "RED")``.
    """
    _validate_state(state)

    payoff_A = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=float)
    payoff_B = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=float)

    for i, action_A in enumerate(ACTIONS):
        for j, action_B in enumerate(ACTIONS):
            if action_A == "RED":
                payoff_A[i, j] = ALL_RED_PAYOFF
            else:
                payoff_A[i, j] = _green_payoff(
                    state["A"][action_A], action_A, action_B
                )

            if action_B == "RED":
                payoff_B[i, j] = ALL_RED_PAYOFF
            else:
                payoff_B[i, j] = _green_payoff(
                    state["B"][action_B], action_B, action_A
                )

    return payoff_A, payoff_B
