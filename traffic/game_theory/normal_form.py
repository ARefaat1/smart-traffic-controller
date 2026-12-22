"""Normal-form payoff builder for the two-intersection traffic game.

Owner: Refaat (interface aligned to the updated issue #1/#3 contract during
Seif's review)

Updated two-action design:
    Two neighbouring intersections A (upstream) and B (downstream), each
    controlled by an independent agent. Both agents choose simultaneously
    between ``"NS"`` and ``"EW"`` only; there is no ``"RED"`` action.

State contract:
    {
        "A": {"NS": int, "EW": int},
        "B": {"NS": int, "EW": int},
        "road_occupancy": int,     # vehicles currently on the A->B road
        "road_capacity": int,      # maximum occupancy of the connecting road
        "B_queue_capacity": int,   # maximum occupancy of B's NS receiving queue
    }

Physical model:
    * A.NS green transfers up to ``GREEN_CAPACITY`` vehicles onto the
      connecting road; blocked vehicles remain in A.NS (spillback).
    * B.NS green serves B.NS locally and can receive vehicles from the road,
      bounded by ``GREEN_CAPACITY`` and free space in B.NS.
    * B.EW green serves B.EW locally and never receives from the road.
    * A.EW green serves A.EW locally and transfers no NS vehicles.
    * Coordination (``COORDINATION_BONUS``) is awarded only when both choose
      NS and there is actual successful NS progression (at least one transfer
      from A or receipt by B). EW/EW never receives coordination.
"""

from __future__ import annotations

import numpy as np

ACTIONS = ("NS", "EW")

GREEN_CAPACITY = 6
COORDINATION_BONUS = 4
SPILLBACK_PENALTY = 2

_STATE_KEYS = {
    "A",
    "B",
    "road_occupancy",
    "road_capacity",
    "B_queue_capacity",
}


def _is_non_negative_int(value):
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and int(value) >= 0
    )


def validate_state(state):
    """Validate the agreed state dictionary."""
    if not isinstance(state, dict) or set(state) != _STATE_KEYS:
        raise ValueError(
            "State must contain exactly A, B, road_occupancy, road_capacity "
            "and B_queue_capacity."
        )

    for intersection in ("A", "B"):
        queues = state[intersection]
        if not isinstance(queues, dict) or set(queues) != {"NS", "EW"}:
            raise ValueError(f"{intersection} must contain NS and EW queues.")
        for direction in ("NS", "EW"):
            if not _is_non_negative_int(queues[direction]):
                raise ValueError(
                    f"{intersection}.{direction} queue must be a non-negative integer."
                )

    for key in ("road_occupancy", "road_capacity", "B_queue_capacity"):
        if not _is_non_negative_int(state[key]):
            raise ValueError(f"{key} must be a non-negative integer.")

    if state["road_occupancy"] > state["road_capacity"]:
        raise ValueError("road_occupancy must not exceed road_capacity.")
    if state["B"]["NS"] > state["B_queue_capacity"]:
        raise ValueError("B.NS must not exceed B_queue_capacity.")


# Backwards-compatible private alias for callers that used the old name.
_validate_state = validate_state


def evaluate_profile(state, action_A, action_B):
    """Evaluate the deterministic one-step outcome for one action profile.

    This follows the updated issue contract (no random external arrivals):
    B's service/receiving happens first, then A's action uses the road
    occupancy left after B's receipt. The order is traffic bookkeeping only;
    both actions are chosen simultaneously.

    Returns:
        dict with keys ``served_A_EW``, ``served_B_NS``, ``served_B_EW``,
        ``transferred_A``, ``received_B``, ``blocked_A``, ``coordination``,
        ``payoff_A``, ``payoff_B`` and ``road_occupancy_after``.
    """
    validate_state(state)
    if action_A not in ACTIONS:
        raise ValueError(f"Action A must be one of {ACTIONS}; got {action_A!r}.")
    if action_B not in ACTIONS:
        raise ValueError(f"Action B must be one of {ACTIONS}; got {action_B!r}.")

    a_ns = int(state["A"]["NS"])
    a_ew = int(state["A"]["EW"])
    b_ns = int(state["B"]["NS"])
    b_ew = int(state["B"]["EW"])
    road_occupancy = int(state["road_occupancy"])
    road_capacity = int(state["road_capacity"])
    b_queue_capacity = int(state["B_queue_capacity"])

    # 1. B service and receiving.
    served_B_NS = 0
    served_B_EW = 0
    received_B = 0
    if action_B == "NS":
        served_B_NS = min(b_ns, GREEN_CAPACITY)
        remaining_B_NS = b_ns - served_B_NS
        free_space_B = max(0, b_queue_capacity - remaining_B_NS)
        received_B = min(road_occupancy, GREEN_CAPACITY, free_space_B)
    else:
        served_B_EW = min(b_ew, GREEN_CAPACITY)

    # 2. A action using the road occupancy after B's receipt.
    road_after_B = road_occupancy - received_B
    served_A_EW = 0
    transferred_A = 0
    blocked_A = 0
    if action_A == "NS":
        requested_A = min(a_ns, GREEN_CAPACITY)
        available_road_space = max(0, road_capacity - road_after_B)
        transferred_A = min(requested_A, available_road_space)
        blocked_A = requested_A - transferred_A
    else:
        served_A_EW = min(a_ew, GREEN_CAPACITY)

    # 3. Coordination only for actual successful NS progression.
    coordination = 0
    if (
        action_A == "NS"
        and action_B == "NS"
        and (transferred_A > 0 or received_B > 0)
    ):
        coordination = COORDINATION_BONUS

    # 4. Payoffs.
    payoff_A = (
        served_A_EW
        + transferred_A
        + coordination
        - SPILLBACK_PENALTY * blocked_A
    )
    payoff_B = served_B_NS + served_B_EW + received_B + coordination

    return {
        "served_A_EW": served_A_EW,
        "served_B_NS": served_B_NS,
        "served_B_EW": served_B_EW,
        "transferred_A": transferred_A,
        "received_B": received_B,
        "blocked_A": blocked_A,
        "coordination": coordination,
        "payoff_A": payoff_A,
        "payoff_B": payoff_B,
        "road_occupancy_after": road_after_B + transferred_A,
    }


def build_payoffs(state):
    """Build the two 2x2 normal-form payoff matrices for A and B.

    Args:
        state: State dictionary following the agreed two-action contract.

    Returns:
        tuple: ``(payoff_A, payoff_B)``, each a 2x2 NumPy float array with
        rows = A's action and columns = B's action in ``ACTIONS`` order
        ``("NS", "EW")``.
    """
    validate_state(state)

    payoff_A = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=float)
    payoff_B = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=float)

    for i, action_A in enumerate(ACTIONS):
        for j, action_B in enumerate(ACTIONS):
            outcome = evaluate_profile(state, action_A, action_B)
            payoff_A[i, j] = outcome["payoff_A"]
            payoff_B[i, j] = outcome["payoff_B"]

    return payoff_A, payoff_B
