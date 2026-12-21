
import numpy as np

ACTIONS = ("NS", "EW")

GREEN_CAPACITY = 6
COORDINATION_BONUS = 4
SPILLBACK_PENALTY = 2


def build_payoffs(state):
    """
    Build payoff matrices for two neighboring intersections.

    A is upstream and sends NS traffic to B.
    B is downstream and has limited NS queue capacity.

    Args:
        state (dict): Current traffic queues and road capacity.

    Returns:
        tuple: (payoff_A, payoff_B), both 2x2 NumPy arrays.
    """

    # Validate intersections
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

    road_capacity = state["road_capacity"]

    if (
        isinstance(road_capacity, bool)
        or not isinstance(road_capacity, int)
        or road_capacity < 0
    ):
        raise ValueError("road_capacity must be a non-negative integer.")

    payoff_A = np.zeros((2, 2), dtype=float)
    payoff_B = np.zeros((2, 2), dtype=float)

    for i, action_A in enumerate(ACTIONS):
        for j, action_B in enumerate(ACTIONS):

            # Cars that each intersection can serve locally
            cleared_A = min(state["A"][action_A], GREEN_CAPACITY)
            cleared_B = min(state["B"][action_B], GREEN_CAPACITY)

            # Calculate available space at B after its own service
            remaining_B_NS = state["B"]["NS"]

            if action_B == "NS":
                remaining_B_NS = max(
                    0,
                    remaining_B_NS - GREEN_CAPACITY
                )

            available_space = max(
                0,
                road_capacity - remaining_B_NS
            )

            # A can send NS traffic only if it selects NS
            transferred = 0
            blocked = 0

            if action_A == "NS":
                transferable = min(
                    state["A"]["NS"],
                    GREEN_CAPACITY
                )

                transferred = min(
                    transferable,
                    available_space
                )

                blocked = transferable - transferred

            # Coordination benefit for successful NS progression
            coordination = 0

            if action_A == "NS" and action_B == "NS":
                coordination = min(transferred, GREEN_CAPACITY)

            # Spillback penalty for blocked traffic
            spillback_cost = blocked * SPILLBACK_PENALTY

            # Individual payoffs
            reward_A = cleared_A + coordination - spillback_cost
            reward_B = cleared_B + coordination

            payoff_A[i, j] = reward_A
            payoff_B[i, j] = reward_B

    return payoff_A, payoff_B
