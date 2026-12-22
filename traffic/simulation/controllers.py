"""Simulation controllers for the two-action traffic model.

Owner: Mazen

Agreed interface::

    controller.choose(state) -> {"A": "NS" | "EW", "B": "NS" | "EW"}

Only ``"NS"`` and ``"EW"`` are ever returned; ``"RED"`` is rejected. Both
intersections choose simultaneously, so no controller uses the neighbour's
same-step action when selecting its own.

Controllers
-----------
FixedTimeController
    Deterministic configured schedule (default: alternate ``"NS"`` and
    ``"EW"`` every 5 steps) applied to both intersections.
RandomController
    Samples uniformly from ``{"NS", "EW"}`` independently for A and B using
    a seeded NumPy RNG, so fixed seeds reproduce identical action sequences.
GameTheoryController
    Builds the state-dependent 2x2 payoff matrices and selects a pure Nash
    equilibrium (preferring the one with the highest joint payoff when there
    are several), with a mixed/queue fallback when no pure equilibrium exists.
LearningController
    Maintains independent beliefs about the neighbour's action over
    ``{"NS", "EW"}``, chooses a best response to those beliefs, and updates
    them after each observed step (exponential-moving-average smoothing).
"""

from __future__ import annotations

import numpy as np

from traffic.agents.agents import SimultaneousAgents
from traffic.game_theory.mixed_nash import mixed_nash
from traffic.game_theory.normal_form import ACTIONS, build_payoffs
from traffic.game_theory.pure_nash import pure_nash

DEFAULT_SCHEDULE = ("NS", "EW")
DEFAULT_PHASE_LENGTH = 5
CONTROLLER_NAMES = ("fixed_time", "random", "game_theory", "learning")


def _validate_action(action, name="action"):
    if action not in ACTIONS:
        raise ValueError(
            f"{name} must be one of {ACTIONS}; got {action!r} "
            "('RED' is not allowed)."
        )
    return action


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


class FixedTimeController:
    """Deterministic fixed-time signal controller.

    The configured ``schedule`` is repeated, holding each entry for
    ``phase_length`` calls to :meth:`choose`. By default both intersections
    follow the same deterministic schedule: ``NS`` for 5 steps, then ``EW``
    for 5 steps, and so on.
    """

    def __init__(
        self,
        schedule=DEFAULT_SCHEDULE,
        phase_length=DEFAULT_PHASE_LENGTH,
        start_step=0,
    ):
        if isinstance(schedule, str):
            raise ValueError("schedule must be a sequence of actions, not a string.")
        schedule = tuple(schedule)
        if not schedule:
            raise ValueError("schedule must contain at least one action.")
        for action in schedule:
            _validate_action(action, "schedule action")
        if not _is_int(phase_length) or int(phase_length) <= 0:
            raise ValueError("phase_length must be a positive integer.")
        if not _is_int(start_step) or int(start_step) < 0:
            raise ValueError("start_step must be a non-negative integer.")

        self.schedule = schedule
        self.phase_length = int(phase_length)
        self.start_step = int(start_step)
        self.step_index = self.start_step

    def reset(self):
        """Restart the deterministic schedule from ``start_step``."""
        self.step_index = self.start_step

    def choose(self, state=None):
        """Return the scheduled action for both intersections."""
        index = (self.step_index // self.phase_length) % len(self.schedule)
        action = self.schedule[index]
        self.step_index += 1
        return {"A": action, "B": action}


class RandomController:
    """Uniform random controller over ``{"NS", "EW"}`` with seeded RNG."""

    def __init__(self, seed=None):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        """Reset the RNG, optionally with a new seed."""
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)

    def choose(self, state=None):
        """Sample an independent uniform action for A and B."""
        action_A = ACTIONS[int(self.rng.integers(0, len(ACTIONS)))]
        action_B = ACTIONS[int(self.rng.integers(0, len(ACTIONS)))]
        return {"A": action_A, "B": action_B}


def _queue_preference(queues, extra_ns=0):
    return "NS" if queues["NS"] + extra_ns >= queues["EW"] else "EW"


class GameTheoryController:
    """Select a state-dependent equilibrium of the 2x2 traffic game.

    Pure Nash equilibria are computed dynamically from ``build_payoffs(state)``.
    If several pure equilibria exist, the profile with the largest joint payoff
    is selected (ties broken by the order returned by ``pure_nash``). If no
    pure equilibrium exists, the interior mixed equilibrium is computed and a
    deterministic best-response/queue fallback is used.
    """

    def __init__(self, tol=1e-9):
        self.tol = tol

    def choose(self, state):
        payoff_A, payoff_B = build_payoffs(state)
        equilibria = pure_nash(
            payoff_A, payoff_B, actions=ACTIONS, tol=self.tol
        )
        if equilibria:
            def joint_payoff(profile):
                action_A, action_B = profile
                row = ACTIONS.index(action_A)
                col = ACTIONS.index(action_B)
                return float(payoff_A[row, col] + payoff_B[row, col])

            # max() keeps the first profile in row-major order on ties.
            best_profile = max(equilibria, key=joint_payoff)
            return {"A": best_profile[0], "B": best_profile[1]}

        mixed_result = mixed_nash(
            payoff_A, payoff_B, actions=ACTIONS, tol=self.tol
        )
        if mixed_result["interior"]:
            # Both actions are best responses in the mixed equilibrium; use
            # queue pressure as a deterministic tie-break for the simulation.
            return {
                "A": _queue_preference(state["A"]),
                "B": _queue_preference(
                    state["B"], extra_ns=state["road_occupancy"]
                ),
            }

        return {
            "A": _queue_preference(state["A"]),
            "B": _queue_preference(
                state["B"], extra_ns=state["road_occupancy"]
            ),
        }


LearningController = SimultaneousAgents


def create_controller(name, seed=None):
    """Create a controller by name.

    Args:
        name: One of ``"fixed_time"``, ``"random"``, ``"game_theory"`` or
            ``"learning"``.
        seed: Optional seed for randomized controllers.

    Returns:
        Controller instance with a ``choose(state)`` method.
    """
    key = str(name).strip().lower()
    if key == "fixed_time":
        return FixedTimeController()
    if key == "random":
        return RandomController(seed=seed)
    if key == "game_theory":
        return GameTheoryController()
    if key == "learning":
        return LearningController(seed=seed)
    raise ValueError(
        f"Unknown controller {name!r}; expected one of {CONTROLLER_NAMES}."
    )


make_controller = create_controller
