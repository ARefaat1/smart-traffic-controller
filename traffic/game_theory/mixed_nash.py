"""Mixed strategies and mixed Nash equilibrium for the two-action traffic game.

Owner: Mazen

Actions are exactly ``("NS", "EW")``; ``"RED"`` and 3x3 games are rejected.
A mixed strategy is a probability distribution over ``{"NS", "EW"}``,
represented as a dict ``{"NS": p_NS, "EW": 1 - p_NS}`` or a single
probability ``p_NS``.

For the 2x2 payoff matrices

    payoff_A = [[a, b], [c, d]]   (rows = A action, cols = B action)
    payoff_B = [[e, f], [g, h]]

where rows/columns are ordered ``("NS", "EW")``, let ``p`` be
``P(A plays NS)`` and ``q`` be ``P(B plays NS)``. Indifference conditions give

    q = (d - b) / (a - b - c + d)     (makes A indifferent)
    p = (h - g) / (e - g - f + h)     (makes B indifferent)

When both denominators are non-zero and both probabilities lie strictly
inside ``(0, 1)``, this is the interior mixed Nash equilibrium. On the shared
example it gives ``p = 0.25`` and ``q = 0.4``.

When no interior equilibrium exists (for example zero denominators or
strictly dominant actions), the function does not divide by zero: it reports
the pure equilibrium/equilibria or an edge-support status clearly.
"""

from __future__ import annotations

import numpy as np

from traffic.game_theory.dominance import (
    _validate_actions,
    _validate_matrix,
    _validate_tol,
)
from traffic.game_theory.normal_form import ACTIONS
from traffic.game_theory.pure_nash import pure_nash


def _validate_player(player):
    if player not in ("A", "B"):
        raise ValueError("player must be 'A' or 'B'.")
    return player


def validate_probability(value, name="probability"):
    """Validate that *value* is a finite probability in ``[0, 1]``."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a number between 0 and 1.")
    probability = float(value)
    if not np.isfinite(probability) or probability < 0.0 or probability > 1.0:
        raise ValueError(f"{name} must be a finite probability in [0, 1].")
    return probability


def mixed_strategy(p_ns, actions=ACTIONS):
    """Return the mixed strategy ``{"NS": p_NS, "EW": 1 - p_NS}``.

    Raises:
        ValueError: If actions are not ``("NS", "EW")`` or ``p_ns`` is not a
            valid probability.
    """
    action_labels = _validate_actions(actions)
    probability_ns = validate_probability(p_ns, "p_NS")
    return {
        action_labels[0]: probability_ns,
        action_labels[1]: 1.0 - probability_ns,
    }


make_mixed_strategy = mixed_strategy


def validate_mixed_strategy(strategy, actions=ACTIONS, tol=1e-9):
    """Validate and return a mixed strategy over ``{"NS", "EW"}``.

    Accepts either a dict with exactly ``"NS"`` and ``"EW"`` probabilities
    summing to 1 (within ``tol``) or a single numeric ``p_NS``. ``"RED"``
    keys/actions and invalid probabilities are rejected.
    """
    action_labels = _validate_actions(actions)
    tol_value = _validate_tol(tol)

    if isinstance(strategy, dict):
        if set(strategy) != set(action_labels):
            raise ValueError(
                "Mixed strategy must contain exactly 'NS' and 'EW' "
                "probabilities; 'RED' is not allowed."
            )
        probability_ns = validate_probability(
            strategy[action_labels[0]], f"{action_labels[0]} probability"
        )
        probability_ew = validate_probability(
            strategy[action_labels[1]], f"{action_labels[1]} probability"
        )
        if abs(probability_ns + probability_ew - 1.0) > tol_value:
            raise ValueError(
                "Mixed strategy probabilities must sum to 1."
            )
        return {
            action_labels[0]: probability_ns,
            action_labels[1]: probability_ew,
        }

    return mixed_strategy(strategy, actions=action_labels)


def expected_payoff(
    payoff,
    player,
    own_strategy,
    opponent_strategy,
    actions=ACTIONS,
    tol=1e-9,
):
    """Return expected payoff for *player* under the two mixed strategies.

    Args:
        payoff: Player's 2x2 payoff matrix (rows = A actions, columns = B
            actions).
        player: ``"A"`` or ``"B"``.
        own_strategy: Player's mixed strategy (dict or ``p_NS``).
        opponent_strategy: Opponent's mixed strategy (dict or ``p_NS``).
        actions: Must be exactly ``("NS", "EW")``.
        tol: Tolerance used when validating dict strategies.
    """
    action_labels = _validate_actions(actions)
    tol_value = _validate_tol(tol)
    player = _validate_player(player)
    matrix = _validate_matrix(payoff, f"payoff_{player}")
    own = validate_mixed_strategy(
        own_strategy, actions=action_labels, tol=tol_value
    )
    opponent = validate_mixed_strategy(
        opponent_strategy, actions=action_labels, tol=tol_value
    )

    own_vector = np.array([own[action] for action in action_labels], dtype=float)
    opponent_vector = np.array(
        [opponent[action] for action in action_labels], dtype=float
    )

    if player == "A":
        # A's own mix is over rows, opponent's mix over columns.
        return float(own_vector @ matrix @ opponent_vector)
    # B's own mix is over columns, opponent's mix over rows.
    return float(opponent_vector @ matrix @ own_vector)


def is_mixed_nash(
    payoff_A,
    payoff_B,
    strategy_A,
    strategy_B,
    actions=ACTIONS,
    tol=1e-9,
):
    """Return True if the mixed profile is a Nash equilibrium.

    Checks that neither player can gain by deviating to any pure action
    against the opponent's mixed strategy (sufficient in a finite game).
    """
    action_labels = _validate_actions(actions)
    tol_value = _validate_tol(tol)
    matrix_A = _validate_matrix(payoff_A, "payoff_A")
    matrix_B = _validate_matrix(payoff_B, "payoff_B")
    mixed_A = validate_mixed_strategy(
        strategy_A, actions=action_labels, tol=tol_value
    )
    mixed_B = validate_mixed_strategy(
        strategy_B, actions=action_labels, tol=tol_value
    )

    expected_A = expected_payoff(
        matrix_A,
        "A",
        mixed_A,
        mixed_B,
        actions=action_labels,
        tol=tol_value,
    )
    expected_B = expected_payoff(
        matrix_B,
        "B",
        mixed_B,
        mixed_A,
        actions=action_labels,
        tol=tol_value,
    )

    for index, action in enumerate(action_labels):
        pure_A = mixed_strategy(
            1.0 if index == 0 else 0.0, actions=action_labels
        )
        pure_B = mixed_strategy(
            1.0 if index == 0 else 0.0, actions=action_labels
        )
        deviation_A = expected_payoff(
            matrix_A,
            "A",
            pure_A,
            mixed_B,
            actions=action_labels,
            tol=tol_value,
        )
        deviation_B = expected_payoff(
            matrix_B,
            "B",
            pure_B,
            mixed_A,
            actions=action_labels,
            tol=tol_value,
        )
        if deviation_A > expected_A + tol_value:
            return False
        if deviation_B > expected_B + tol_value:
            return False

    return True


def _build_result(
    *,
    result_type,
    interior,
    strategy_A,
    strategy_B,
    payoff_A_value,
    payoff_B_value,
    support_A,
    support_B,
    pure_equilibria,
    denominators,
    note,
):
    p_A_NS = None if strategy_A is None else strategy_A["NS"]
    p_B_NS = None if strategy_B is None else strategy_B["NS"]
    return {
        "type": result_type,
        "interior": interior,
        "A": strategy_A,
        "B": strategy_B,
        "p_A_NS": p_A_NS,
        "p_B_NS": p_B_NS,
        "support_A": list(support_A),
        "support_B": list(support_B),
        "payoff_A": payoff_A_value,
        "payoff_B": payoff_B_value,
        "pure_equilibria": list(pure_equilibria),
        "denominators": denominators,
        "note": note,
    }


def mixed_nash(payoff_A, payoff_B, actions=ACTIONS, tol=1e-9):
    """Compute the mixed Nash equilibrium for the two-action 2x2 game.

    Args:
        payoff_A: 2x2 payoff matrix for A (rows = A actions, columns = B
            actions in ``actions`` order).
        payoff_B: 2x2 payoff matrix for B with the same indexing.
        actions: Must be exactly ``("NS", "EW")``.
        tol: Non-negative tolerance for denominators, boundary/interior checks
            and tie comparisons.

    Returns:
        dict:
            ``type``: ``"interior"``, ``"pure"``, ``"edge"`` or ``"none"``.
            ``interior``: True only when a fully mixed equilibrium exists.
            ``A`` / ``B``: representative mixed strategy dicts (or None).
            ``p_A_NS`` / ``p_B_NS``: probabilities of playing ``"NS"`` (or
                None).
            ``support_A`` / ``support_B``: actions with positive probability.
            ``payoff_A`` / ``payoff_B``: expected payoffs of the representative
                equilibrium (or None).
            ``pure_equilibria``: all pure Nash equilibria of the game.
            ``denominators``: the two indifference denominators.
            ``note``: human-readable explanation of the result type.

        On the shared example the result has ``type == "interior"``,
        ``p_A_NS == 0.25`` and ``p_B_NS == 0.4``. When no interior equilibrium
        exists, the result reports pure support (if any) instead of dividing
        by zero.
    """
    action_labels = _validate_actions(actions)
    tol_value = _validate_tol(tol)
    matrix_A = _validate_matrix(payoff_A, "payoff_A")
    matrix_B = _validate_matrix(payoff_B, "payoff_B")

    # A's payoffs: a = (NS,NS), b = (NS,EW), c = (EW,NS), d = (EW,EW).
    a, b = float(matrix_A[0, 0]), float(matrix_A[0, 1])
    c, d = float(matrix_A[1, 0]), float(matrix_A[1, 1])
    # B's payoffs: e = (NS,NS), f = (NS,EW), g = (EW,NS), h = (EW,EW).
    e, f = float(matrix_B[0, 0]), float(matrix_B[0, 1])
    g, h = float(matrix_B[1, 0]), float(matrix_B[1, 1])

    denominator_A = (a - b) - (c - d)
    denominator_B = (e - g) - (f - h)
    denominators = {
        "A": denominator_A,
        "B": denominator_B,
    }

    pure_equilibria = pure_nash(
        matrix_A, matrix_B, actions=action_labels, tol=tol_value
    )

    p_A_ns = None
    p_B_ns = None
    if abs(denominator_A) > tol_value:
        p_B_ns = (d - b) / denominator_A
    if abs(denominator_B) > tol_value:
        p_A_ns = (h - g) / denominator_B

    if (
        p_A_ns is not None
        and p_B_ns is not None
        and tol_value < p_A_ns < 1.0 - tol_value
        and tol_value < p_B_ns < 1.0 - tol_value
    ):
        strategy_A = mixed_strategy(p_A_ns, actions=action_labels)
        strategy_B = mixed_strategy(p_B_ns, actions=action_labels)
        payoff_A_value = expected_payoff(
            matrix_A,
            "A",
            strategy_A,
            strategy_B,
            actions=action_labels,
            tol=tol_value,
        )
        payoff_B_value = expected_payoff(
            matrix_B,
            "B",
            strategy_B,
            strategy_A,
            actions=action_labels,
            tol=tol_value,
        )
        return _build_result(
            result_type="interior",
            interior=True,
            strategy_A=strategy_A,
            strategy_B=strategy_B,
            payoff_A_value=payoff_A_value,
            payoff_B_value=payoff_B_value,
            support_A=action_labels,
            support_B=action_labels,
            pure_equilibria=pure_equilibria,
            denominators=denominators,
            note=(
                "Interior mixed Nash equilibrium: both players mix over "
                "NS and EW."
            ),
        )

    if pure_equilibria:
        action_A, action_B = pure_equilibria[0]
        strategy_A = mixed_strategy(
            1.0 if action_A == "NS" else 0.0, actions=action_labels
        )
        strategy_B = mixed_strategy(
            1.0 if action_B == "NS" else 0.0, actions=action_labels
        )
        payoff_A_value = expected_payoff(
            matrix_A,
            "A",
            strategy_A,
            strategy_B,
            actions=action_labels,
            tol=tol_value,
        )
        payoff_B_value = expected_payoff(
            matrix_B,
            "B",
            strategy_B,
            strategy_A,
            actions=action_labels,
            tol=tol_value,
        )
        zero_denominators = [
            player
            for player, denominator in denominators.items()
            if abs(denominator) <= tol_value
        ]
        if zero_denominators:
            reason = (
                "No interior mixed equilibrium (zero indifference "
                f"denominator for player(s) {', '.join(zero_denominators)}); "
            )
        else:
            reason = "No interior mixed equilibrium (boundary probabilities); "
        if len(pure_equilibria) == 1:
            reason += "unique pure equilibrium reported."
        else:
            reason += (
                f"{len(pure_equilibria)} pure equilibria exist; "
                "the first pure equilibrium is reported as representative."
            )
        return _build_result(
            result_type="pure",
            interior=False,
            strategy_A=strategy_A,
            strategy_B=strategy_B,
            payoff_A_value=payoff_A_value,
            payoff_B_value=payoff_B_value,
            support_A=[action_A],
            support_B=[action_B],
            pure_equilibria=pure_equilibria,
            denominators=denominators,
            note=reason,
        )

    return _build_result(
        result_type="edge",
        interior=False,
        strategy_A=None,
        strategy_B=None,
        payoff_A_value=None,
        payoff_B_value=None,
        support_A=[],
        support_B=[],
        pure_equilibria=[],
        denominators=denominators,
        note=(
            "No interior mixed or pure equilibrium found; an edge-support "
            "equilibrium is required."
        ),
    )


# Aliases for callers that prefer explicit names.
mixed_nash_equilibrium = mixed_nash
solve_mixed_nash = mixed_nash


def interior_mixed_nash(payoff_A, payoff_B, actions=ACTIONS, tol=1e-9):
    """Return the interior mixed Nash result, or None if it does not exist."""
    result = mixed_nash(
        payoff_A, payoff_B, actions=actions, tol=tol
    )
    return result if result["interior"] else None
