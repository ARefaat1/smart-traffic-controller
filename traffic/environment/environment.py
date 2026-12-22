"""Queue road environment for intersections A (upstream) and B (downstream).

The state holds four queues, the A->B road occupancy/capacity and B.NS's
separate queue capacity. Both intersections choose ``"NS"`` or ``"EW"``
simultaneously. Bookkeeping order: arrivals, add arrivals, B local service,
B receiving from the road, A action, validation, event info.
"""

from __future__ import annotations

import numpy as np

from traffic.environment.traffic_generator import (
    DEFAULT_RATES,
    PoissonArrivalGenerator,
)
from traffic.game_theory.normal_form import (
    ACTIONS,
    COORDINATION_BONUS,
    GREEN_CAPACITY,
    validate_state,
)


def _copy_state(state):
    return {
        "A": {"NS": int(state["A"]["NS"]), "EW": int(state["A"]["EW"])},
        "B": {"NS": int(state["B"]["NS"]), "EW": int(state["B"]["EW"])},
        "road_occupancy": int(state["road_occupancy"]),
        "road_capacity": int(state["road_capacity"]),
        "B_queue_capacity": int(state["B_queue_capacity"]),
    }


def _validate_actions(actions):
    if not isinstance(actions, dict) or set(actions) != {"A", "B"}:
        raise ValueError("actions must contain exactly A and B.")
    for intersection in ("A", "B"):
        if actions[intersection] not in ACTIONS:
            raise ValueError(
                f"Action for {intersection} must be 'NS' or 'EW'; "
                f"got {actions[intersection]!r}."
            )
    return {"A": actions["A"], "B": actions["B"]}


def _is_non_negative_int(value):
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and int(value) >= 0
    )


def _validate_arrivals(arrivals):
    """Validate and copy one arrival sample ``{A: {NS, EW}, B: {NS, EW}}``."""
    if not isinstance(arrivals, dict) or set(arrivals) != {"A", "B"}:
        raise ValueError(
            "Arrival generator sample() must contain exactly A and B."
        )
    cleaned = {}
    for intersection in ("A", "B"):
        queues = arrivals[intersection]
        if not isinstance(queues, dict) or set(queues) != {"NS", "EW"}:
            raise ValueError(
                f"Arrival sample for {intersection} must contain exactly NS and EW."
            )
        cleaned[intersection] = {}
        for direction in ("NS", "EW"):
            count = queues[direction]
            if not _is_non_negative_int(count):
                raise ValueError(
                    f"Arrival count {intersection}.{direction} must be a "
                    "non-negative integer."
                )
            cleaned[intersection][direction] = int(count)
    return cleaned


class TrafficEnvironment:
    """Queue and connecting-road environment for intersections A and B.

    Provide at most one arrival source: *scenario* (with optional *seed*),
    *arrival_rates*, or *arrival_generator* (an object with ``sample()``).
    With no arrival source, arrivals are zero.
    """

    def __init__(
        self,
        state,
        scenario=None,
        seed=None,
        *,
        arrival_rates=None,
        arrival_generator=None,
    ):
        validate_state(state)
        self._state = _copy_state(state)
        if arrival_generator is not None:
            if scenario is not None or arrival_rates is not None or seed is not None:
                raise ValueError(
                    "arrival_generator cannot be combined with scenario, "
                    "arrival_rates or seed."
                )
            if not callable(getattr(arrival_generator, "sample", None)):
                raise ValueError("arrival_generator needs a sample() method.")
            self._arrival_generator = arrival_generator
        elif scenario is not None and arrival_rates is not None:
            raise ValueError("Provide either scenario or arrival_rates, not both.")
        elif scenario is not None:
            self._arrival_generator = PoissonArrivalGenerator(scenario, seed=seed)
        else:
            rates = DEFAULT_RATES if arrival_rates is None else arrival_rates
            self._arrival_generator = PoissonArrivalGenerator(rates=rates, seed=seed)

    @property
    def state(self):
        """Return a copy of the current state."""
        return _copy_state(self._state)

    def step(self, actions):
        """Advance one step and return ``(next_state, arrivals, info)``."""
        actions = _validate_actions(actions)
        action_A, action_B = actions["A"], actions["B"]
        state = _copy_state(self._state)

        # 1. Generate arrivals and validate the sample before touching state.
        arrivals = _validate_arrivals(self._arrival_generator.sample())

        # 2. Add arrivals; reject B.NS arrivals that do not fit.
        state["A"]["NS"] += arrivals["A"]["NS"]
        state["A"]["EW"] += arrivals["A"]["EW"]
        state["B"]["EW"] += arrivals["B"]["EW"]
        free_b_ns = max(
            0, state["B_queue_capacity"] - state["B"]["NS"]
        )
        accepted_b_ns = min(arrivals["B"]["NS"], free_b_ns)
        overflow = arrivals["B"]["NS"] - accepted_b_ns
        state["B"]["NS"] += accepted_b_ns

        # 3-4. B serves locally, then receives from the road if playing NS.
        served_B_NS = served_B_EW = received = 0
        if action_B == "NS":
            served_B_NS = min(state["B"]["NS"], GREEN_CAPACITY)
            state["B"]["NS"] -= served_B_NS
            free_b_ns = max(
                0, state["B_queue_capacity"] - state["B"]["NS"]
            )
            received = min(
                state["road_occupancy"], GREEN_CAPACITY, free_b_ns
            )
            state["road_occupancy"] -= received
            state["B"]["NS"] += received
        else:
            served_B_EW = min(state["B"]["EW"], GREEN_CAPACITY)
            state["B"]["EW"] -= served_B_EW

        # 5. A acts using the road occupancy left after B's receipt.
        served_A_EW = transferred = blocked = 0
        if action_A == "NS":
            requested = min(state["A"]["NS"], GREEN_CAPACITY)
            free_road = max(
                0, state["road_capacity"] - state["road_occupancy"]
            )
            transferred = min(requested, free_road)
            state["A"]["NS"] -= transferred
            state["road_occupancy"] += transferred
            blocked = requested - transferred
        else:
            served_A_EW = min(state["A"]["EW"], GREEN_CAPACITY)
            state["A"]["EW"] -= served_A_EW

        # 6. Validate the updated state.
        validate_state(state)

        # 7. Record event counts.
        arrivals_total = (
            arrivals["A"]["NS"]
            + arrivals["A"]["EW"]
            + arrivals["B"]["NS"]
            + arrivals["B"]["EW"]
        )
        network_exits = served_A_EW + served_B_NS + served_B_EW
        coordination = int(
            action_A == "NS"
            and action_B == "NS"
            and (transferred > 0 or received > 0)
        )
        info = {
            "actions": actions,
            "arrivals": arrivals,
            "arrivals_total": arrivals_total,
            "served_A_EW": served_A_EW,
            "served_B_NS": served_B_NS,
            "served_B_EW": served_B_EW,
            "local_service": {
                "A_EW": served_A_EW,
                "B_NS": served_B_NS,
                "B_EW": served_B_EW,
            },
            "transfers": transferred,
            "received": received,
            "blocked": blocked,
            "spillback_events": int(blocked > 0),
            "network_exits": network_exits,
            "coordination_events": coordination,
            "coordination_reward": coordination * COORDINATION_BONUS,
            "overflow": overflow,
            "unaccepted": overflow,
            "road_occupancy": state["road_occupancy"],
        }

        self._state = _copy_state(state)
        return state, arrivals, info
