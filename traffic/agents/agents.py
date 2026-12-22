"""Intelligent intersection agents with decision-making and learning.

Owner: Kareem Balbaa

Each intersection is controlled by an independent :class:`IntelligentAgent`.
At every step the agent observes the current traffic state and its own belief
about the neighbour's action, evaluates the state-dependent two-action payoff
matrix from :func:`traffic.game_theory.normal_form.build_payoffs`, and chooses
``"NS"`` or ``"EW"``. There is no ``"RED"`` action and no 3x3 support.

Simultaneity
------------
The live simulation is simultaneous: A's agent chooses from the state and its
own belief about B, and B's agent chooses from the state and its own belief
about A. :meth:`IntelligentAgent.choose` never reads the neighbour's same-step
action and never updates beliefs; belief updates happen only afterwards in
:meth:`IntelligentAgent.observe` when the environment step's actions are
available. :class:`SimultaneousAgents` wraps one A agent and one B agent and
exposes the agreed ``choose(state) -> {"A": ..., "B": ...}`` controller
interface.

Decision rule
-------------
For A, action values are the expected row payoffs of ``payoff_A`` against A's
belief about B's action. For B, action values are the expected column payoffs
of ``payoff_B`` against B's belief about A's action. The agent chooses the
action with the higher expected payoff; ties are broken by queue pressure
(including connecting-road occupancy as NS pressure for B). The payoff
matrices already include spillback penalties for blocked A NS vehicles and the
coordination bonus for actual successful NS progression, so both contexts are
reflected in the decision values.

Seeded mixed/randomized decisions
---------------------------------
``epsilon`` in ``[0, 1]`` is an optional exploration rate. With probability
``epsilon`` the agent samples uniformly from ``{"NS", "EW"}`` using a seeded
NumPy RNG; otherwise it follows the best response. Fixed seeds reproduce
identical action sequences. The default ``epsilon=0.0`` is deterministic
best-response behaviour.

Learning
--------
After each step, :meth:`observe` updates the agent's belief about the
neighbour's action with the smoothing rule from
:mod:`traffic.agents.beliefs`. Beliefs remain valid distributions over
``{"NS", "EW"}`` and update every step.
"""

from __future__ import annotations

import numpy as np

from traffic.agents.beliefs import (
    Belief,
    validate_action,
    validate_alpha,
    validate_probability,
)
from traffic.game_theory.normal_form import ACTIONS, build_payoffs

DEFAULT_EPSILON = 0.0
_TIE_TOL = 1e-12


def _validate_intersection(intersection):
    if intersection not in ("A", "B"):
        raise ValueError("intersection must be 'A' or 'B'.")
    return intersection


def _validate_epsilon(epsilon):
    if isinstance(epsilon, bool) or not isinstance(
        epsilon, (int, float, np.integer, np.floating)
    ):
        raise ValueError("epsilon must be a finite number in [0, 1].")
    value = float(epsilon)
    if not np.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("epsilon must be a finite number in [0, 1].")
    return value


def _validate_seed(seed):
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be a non-negative integer or None.")
    value = int(seed)
    if value < 0:
        raise ValueError("seed must be a non-negative integer or None.")
    return value


def _queue_preference(state, intersection):
    """Tie-break between NS and EW using local queue/road pressure."""
    if intersection == "A":
        ns_pressure = int(state["A"]["NS"])
        ew_pressure = int(state["A"]["EW"])
    else:
        ns_pressure = int(state["B"]["NS"]) + int(state["road_occupancy"])
        ew_pressure = int(state["B"]["EW"])
    return "NS" if ns_pressure >= ew_pressure else "EW"


class IntelligentAgent:
    """Independent learning agent for intersection A or B."""

    def __init__(
        self,
        intersection,
        alpha=0.2,
        initial_prob_ns=0.5,
        seed=None,
        epsilon=DEFAULT_EPSILON,
    ):
        self.intersection = _validate_intersection(intersection)
        self.neighbor = "B" if self.intersection == "A" else "A"
        self.alpha = validate_alpha(alpha)
        self.initial_prob_ns = validate_probability(
            initial_prob_ns, "initial_prob_ns"
        )
        self.seed = _validate_seed(seed)
        self.epsilon = _validate_epsilon(epsilon)
        self.rng = np.random.default_rng(self.seed)
        self.belief_state = Belief(self.initial_prob_ns, self.alpha)
        self.last_info = None

    @property
    def belief(self):
        """Current distribution about the neighbour's action."""
        return self.belief_state.probabilities

    @property
    def beliefs(self):
        return self.belief_state.probabilities

    @property
    def prob_ns(self):
        return self.belief_state.prob_ns

    @property
    def updates(self):
        return self.belief_state.updates

    def reset(self):
        """Reset belief, RNG stream and step records to the initial state."""
        self.belief_state.reset()
        self.rng = np.random.default_rng(self.seed)
        self.last_info = None
        return self.belief

    def expected_payoffs(self, state):
        """Return ``{"NS": value, "EW": value}`` against current beliefs.

        Uses the state-dependent 2x2 payoff matrices from ``build_payoffs``,
        including spillback penalties and the coordination bonus. Raises
        ``ValueError`` for invalid states (via ``build_payoffs``).
        """
        payoff_A, payoff_B = build_payoffs(state)
        belief = self.belief_state.probabilities
        prob_ns = belief["NS"]
        prob_ew = belief["EW"]

        if self.intersection == "A":
            value_ns = prob_ns * payoff_A[0, 0] + prob_ew * payoff_A[0, 1]
            value_ew = prob_ns * payoff_A[1, 0] + prob_ew * payoff_A[1, 1]
        else:
            value_ns = prob_ns * payoff_B[0, 0] + prob_ew * payoff_B[1, 0]
            value_ew = prob_ns * payoff_B[0, 1] + prob_ew * payoff_B[1, 1]
        return {"NS": float(value_ns), "EW": float(value_ew)}

    def choose(self, state):
        """Choose ``"NS"`` or ``"EW"`` without observing the neighbour's move.

        The agent uses only the current state and its own belief. With
        probability ``epsilon`` it takes a uniform seeded random action;
        otherwise it chooses the action with higher expected payoff, breaking
        ties by queue pressure. Beliefs are not modified here, preserving
        simultaneous decision-making.
        """
        values = self.expected_payoffs(state)
        if self.epsilon > 0.0 and float(self.rng.random()) < self.epsilon:
            action = ACTIONS[int(self.rng.integers(0, len(ACTIONS)))]
        elif values["NS"] > values["EW"] + _TIE_TOL:
            action = "NS"
        elif values["EW"] > values["NS"] + _TIE_TOL:
            action = "EW"
        else:
            action = _queue_preference(state, self.intersection)
        return validate_action(action, f"action for {self.intersection}")

    choose_action = choose
    act = choose

    def observe(self, neighbor_or_actions, info=None):
        """Update beliefs after the step from the neighbour's action.

        Args:
            neighbor_or_actions: Either the neighbour's action string
                (``"NS"``/``"EW"``) or a dict ``{"A": ..., "B": ...}`` of the
                simultaneous step actions, from which the neighbour's action
                is extracted.
            info: Optional environment step info dict.

        Returns:
            dict: Updated belief distribution ``{"NS": p, "EW": 1 - p}``.
        """
        if isinstance(neighbor_or_actions, dict):
            if set(neighbor_or_actions) != {"A", "B"}:
                raise ValueError(
                    "actions must be a dict with keys A and B."
                )
            validate_action(neighbor_or_actions["A"], "action A")
            validate_action(neighbor_or_actions["B"], "action B")
            observed = neighbor_or_actions[self.neighbor]
        else:
            observed = validate_action(
                neighbor_or_actions, "observed neighbour action"
            )
        if info is not None and not isinstance(info, dict):
            raise ValueError("info must be a dict or None.")

        updated = self.belief_state.update(observed)
        self.last_info = info
        return updated

    update = observe
    learn = observe

    def __repr__(self):
        return (
            f"IntelligentAgent(intersection={self.intersection!r}, "
            f"belief={self.belief}, epsilon={self.epsilon:g}, "
            f"updates={self.updates})"
        )


def _spawn_seeds(seed):
    if seed is None:
        return None, None
    seed_value = _validate_seed(seed)
    children = np.random.SeedSequence(seed_value).spawn(2)
    return (
        int(children[0].generate_state(1)[0]),
        int(children[1].generate_state(1)[0]),
    )


class SimultaneousAgents:
    """Pair of independent A and B agents choosing simultaneously.

    Exposes the agreed controller interface ``choose(state) -> {"A": ...,
    "B": ...}`` and ``observe(actions, info=None)`` for post-step learning.
    Both agents decide from the same pre-step state and their own beliefs;
    neither uses the neighbour's same-step action.
    """

    def __init__(
        self,
        alpha=0.2,
        initial_prob_ns=0.5,
        seed=None,
        seed_A=None,
        seed_B=None,
        epsilon=DEFAULT_EPSILON,
    ):
        if seed_A is None or seed_B is None:
            derived_A, derived_B = _spawn_seeds(seed)
            if seed_A is None:
                seed_A = derived_A
            if seed_B is None:
                seed_B = derived_B
        self.agent_A = IntelligentAgent(
            "A",
            alpha=alpha,
            initial_prob_ns=initial_prob_ns,
            seed=seed_A,
            epsilon=epsilon,
        )
        self.agent_B = IntelligentAgent(
            "B",
            alpha=alpha,
            initial_prob_ns=initial_prob_ns,
            seed=seed_B,
            epsilon=epsilon,
        )
        self.A = self.agent_A
        self.B = self.agent_B
        self.steps = 0

    @property
    def beliefs(self):
        return {
            "A": self.agent_A.belief,
            "B": self.agent_B.belief,
        }

    def choose(self, state):
        """Return simultaneous actions ``{"A": action_A, "B": action_B}``."""
        action_A = self.agent_A.choose(state)
        action_B = self.agent_B.choose(state)
        return {"A": action_A, "B": action_B}

    choose_simultaneously = choose

    def observe(self, actions, info=None):
        """Update both agents' beliefs after a simultaneous step."""
        if not isinstance(actions, dict) or set(actions) != {"A", "B"}:
            raise ValueError("actions must be a dict with keys A and B.")
        validate_action(actions["A"], "action A")
        validate_action(actions["B"], "action B")
        belief_A = self.agent_A.observe(actions, info)
        belief_B = self.agent_B.observe(actions, info)
        self.steps += 1
        return {"A": belief_A, "B": belief_B}

    update = observe
    learn = observe

    def reset(self):
        """Reset both agents and the step counter."""
        self.agent_A.reset()
        self.agent_B.reset()
        self.steps = 0
        return self.beliefs


def choose_simultaneously(agent_A, agent_B, state):
    """Choose actions for two agents from the same state independently."""
    if not isinstance(agent_A, IntelligentAgent) or not isinstance(
        agent_B, IntelligentAgent
    ):
        raise ValueError("agent_A and agent_B must be IntelligentAgent instances.")
    if agent_A.intersection != "A" or agent_B.intersection != "B":
        raise ValueError(
            "agent_A must control intersection A and agent_B must control B."
        )
    return {"A": agent_A.choose(state), "B": agent_B.choose(state)}


def update_agents(agent_A, agent_B, actions, info=None):
    """Update both agents' beliefs after simultaneous *actions*."""
    if not isinstance(agent_A, IntelligentAgent) or not isinstance(
        agent_B, IntelligentAgent
    ):
        raise ValueError("agent_A and agent_B must be IntelligentAgent instances.")
    if agent_A.intersection != "A" or agent_B.intersection != "B":
        raise ValueError(
            "agent_A must control intersection A and agent_B must control B."
        )
    return {
        "A": agent_A.observe(actions, info),
        "B": agent_B.observe(actions, info),
    }


# Convenient aliases for callers that prefer explicit names.
Agent = IntelligentAgent
SimultaneousAgentSystem = SimultaneousAgents
AgentPair = SimultaneousAgents
