"""Beliefs about the neighbour's action in the two-action traffic game.

Owner: Kareem Balbaa

Beliefs are probability distributions over exactly ``{"NS", "EW"}``. There is
no ``"RED"`` key and no 3x3 support. A belief is stored as ``p_NS`` with
``p_EW = 1 - p_NS`` so every update remains a valid probability distribution
(``0 <= p <= 1`` and probabilities sum to 1).

Update rule
-----------
After observing the neighbour's action at a step, the agent uses exponential
smoothing (a recursive Bayesian-style update with forgetting):

    p_new(NS) = (1 - alpha) * p_old(NS) + alpha * 1[observed == "NS"]
    p_new(EW) = 1 - p_new(NS)

``alpha`` is the learning rate in ``(0, 1]``. Larger ``alpha`` reacts faster
to the latest observation; smaller ``alpha`` gives more weight to history.
The rule keeps probabilities in ``[0, 1]`` automatically and never divides by
zero.

:class:`Beliefs` manages independent beliefs for the two intersections:
``A``'s belief about ``B``'s action and ``B``'s belief about ``A``'s action.
Calling :meth:`Beliefs.update` with simultaneous actions ``{"A": ..., "B": ...}``
updates both beliefs after the step and increments the step counter.
"""

from __future__ import annotations

import numpy as np

from traffic.game_theory.normal_form import ACTIONS

DEFAULT_ALPHA = 0.2
DEFAULT_INITIAL_PROB_NS = 0.5


def validate_probability(value, name="probability"):
    """Validate and return a finite probability in ``[0, 1]``."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number in [0, 1].")
    probability = float(value)
    if not np.isfinite(probability) or probability < 0.0 or probability > 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1].")
    return probability


def validate_alpha(alpha):
    """Validate and return a smoothing learning rate in ``(0, 1]``."""
    if isinstance(alpha, bool) or not isinstance(
        alpha, (int, float, np.integer, np.floating)
    ):
        raise ValueError("alpha must be a finite number in (0, 1].")
    value = float(alpha)
    if not np.isfinite(value) or not (0.0 < value <= 1.0):
        raise ValueError("alpha must be a finite number in (0, 1].")
    return value


def validate_action(action, name="action"):
    """Validate that *action* is ``"NS"`` or ``"EW"``."""
    if action not in ACTIONS:
        raise ValueError(
            f"{name} must be one of {ACTIONS}; got {action!r} "
            "('RED' is not allowed)."
        )
    return action


def validate_distribution(distribution, tol=1e-9):
    """Validate a ``{"NS": p_NS, "EW": p_EW}`` belief distribution."""
    if not isinstance(distribution, dict) or set(distribution) != set(ACTIONS):
        raise ValueError(
            "Belief distribution must contain exactly 'NS' and 'EW' "
            "probabilities; 'RED' is not allowed."
        )
    prob_ns = validate_probability(distribution["NS"], "NS probability")
    prob_ew = validate_probability(distribution["EW"], "EW probability")
    if abs(prob_ns + prob_ew - 1.0) > tol:
        raise ValueError("Belief probabilities must sum to 1.")
    return {"NS": prob_ns, "EW": prob_ew}


def update_probability(prob_ns, observed_action, alpha=DEFAULT_ALPHA):
    """Return the updated ``P(NS)`` after observing *observed_action*."""
    probability = validate_probability(prob_ns, "prob_ns")
    action = validate_action(observed_action, "observed action")
    rate = validate_alpha(alpha)
    target = 1.0 if action == "NS" else 0.0
    return (1.0 - rate) * probability + rate * target


smoothing_update = update_probability


class Belief:
    """Belief distribution about one neighbour's action over ``{"NS", "EW"}``."""

    def __init__(
        self,
        prob_ns=DEFAULT_INITIAL_PROB_NS,
        alpha=DEFAULT_ALPHA,
    ):
        self.initial_prob_ns = validate_probability(prob_ns, "prob_ns")
        self.alpha = validate_alpha(alpha)
        self.prob_ns = self.initial_prob_ns
        self.updates = 0

    @property
    def prob_ew(self):
        return 1.0 - self.prob_ns

    @property
    def probabilities(self):
        """Return a copy of the distribution ``{"NS": p_NS, "EW": p_EW}``."""
        return {"NS": float(self.prob_ns), "EW": float(self.prob_ew)}

    def as_dict(self):
        return self.probabilities

    to_dict = as_dict

    def __getitem__(self, action):
        label = validate_action(action, "belief action")
        return self.probabilities[label]

    def update(self, observed_action, alpha=None):
        """Update the belief from the neighbour's observed action.

        Returns the new distribution ``{"NS": ..., "EW": ...}`` and increments
        the update counter by one.
        """
        action = validate_action(observed_action, "observed action")
        rate = self.alpha if alpha is None else validate_alpha(alpha)
        self.prob_ns = update_probability(self.prob_ns, action, rate)
        self.updates += 1
        return self.probabilities

    observe = update

    def reset(self):
        """Reset the belief to its initial distribution."""
        self.prob_ns = self.initial_prob_ns
        self.updates = 0
        return self.probabilities

    def __repr__(self):
        return (
            f"Belief(NS={self.prob_ns:.4f}, EW={self.prob_ew:.4f}, "
            f"alpha={self.alpha:g}, updates={self.updates})"
        )


class Beliefs:
    """Independent beliefs for A about B and B about A.

    ``A`` is A's belief about B's action; ``B`` is B's belief about A's
    action. Updating with simultaneous actions ``{"A": action_A, "B":
    action_B}`` makes A observe B's action and B observe A's action after the
    step, so no same-step action leaks into the decision phase.
    """

    def __init__(
        self,
        initial_prob_ns=DEFAULT_INITIAL_PROB_NS,
        alpha=DEFAULT_ALPHA,
    ):
        self.initial_prob_ns = validate_probability(
            initial_prob_ns, "initial_prob_ns"
        )
        self.alpha = validate_alpha(alpha)
        self.A = Belief(self.initial_prob_ns, self.alpha)
        self.B = Belief(self.initial_prob_ns, self.alpha)
        self.A_about_B = self.A
        self.B_about_A = self.B
        self.steps = 0

    @property
    def belief_A_about_B(self):
        return self.A.probabilities

    @property
    def belief_B_about_A(self):
        return self.B.probabilities

    @property
    def beliefs(self):
        return {
            "A": self.A.probabilities,
            "B": self.B.probabilities,
        }

    @property
    def probabilities(self):
        return self.beliefs

    def update(self, actions, info=None):
        """Update both beliefs after observing simultaneous actions.

        Args:
            actions: Dict ``{"A": action_A, "B": action_B}`` with actions in
                ``{"NS", "EW"}``. A observes B's action and B observes A's.
            info: Optional environment step info dict (accepted for
                interface compatibility; action beliefs depend on the
                observed neighbour action).

        Returns:
            dict: ``{"A": A's updated belief about B, "B": B's updated belief
            about A}`` as ``{"NS": p, "EW": 1 - p}`` dicts.
        """
        if not isinstance(actions, dict) or set(actions) != {"A", "B"}:
            raise ValueError("actions must be a dict with keys A and B.")
        validate_action(actions["A"], "action A")
        validate_action(actions["B"], "action B")
        if info is not None and not isinstance(info, dict):
            raise ValueError("info must be a dict or None.")

        self.A.update(actions["B"])
        self.B.update(actions["A"])
        self.steps += 1
        return self.beliefs

    observe = update
    update_from_step = update

    def reset(self):
        """Reset both beliefs and the step counter."""
        self.A.reset()
        self.B.reset()
        self.steps = 0
        return self.beliefs

    def __repr__(self):
        return (
            f"Beliefs(A_about_B={self.belief_A_about_B}, "
            f"B_about_A={self.belief_B_about_A}, steps={self.steps})"
        )


# Convenient aliases for callers that prefer explicit names.
BeliefState = Beliefs
AgentBeliefs = Beliefs
BeliefModel = Beliefs
BeliefDistribution = Belief
