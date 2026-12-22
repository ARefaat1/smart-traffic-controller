"""Tests for the sequential game, beliefs and intelligent agents.

Owner: Kareem Balbaa
"""

from __future__ import annotations

import numpy as np
import pytest

from traffic.agents.agents import (
    Agent,
    AgentPair,
    IntelligentAgent,
    SimultaneousAgentSystem,
    SimultaneousAgents,
    choose_simultaneously,
    update_agents,
)
from traffic.agents.beliefs import (
    AgentBeliefs,
    Belief,
    BeliefDistribution,
    BeliefModel,
    BeliefState,
    Beliefs,
    smoothing_update,
    update_probability,
    validate_action,
    validate_alpha,
    validate_distribution,
    validate_probability,
)
from traffic.agents.sequential import (
    backward_induction,
    backward_induction_from_state,
    build_extensive_form,
    extensive_form,
    extensive_form_game,
    game_tree,
    sequential_from_state,
    sequential_nash,
    solve_extensive_form,
    solve_sequential_game,
)
from traffic.game_theory.normal_form import ACTIONS, build_payoffs

SHARED_STATE = {
    "A": {"NS": 6, "EW": 4},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 2,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

DOMINANCE_STATE = {
    "A": {"NS": 0, "EW": 5},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 0,
    "road_capacity": 4,
    "B_queue_capacity": 4,
}

EW_ONLY_STATE = {
    "A": {"NS": 0, "EW": 6},
    "B": {"NS": 0, "EW": 6},
    "road_occupancy": 0,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

NS_ONLY_STATE = {
    "A": {"NS": 6, "EW": 0},
    "B": {"NS": 6, "EW": 0},
    "road_occupancy": 0,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}


# ---------------------------------------------------------------------------
# Extensive form and backward induction
# ---------------------------------------------------------------------------


def test_shared_example_backward_induction_gives_ns_ns():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    result = backward_induction(payoff_A, payoff_B)

    assert result["first_mover"] == "A"
    assert result["second_mover"] == "B"
    assert result["outcome"] == ("NS", "NS")
    assert result["actions"] == {"A": "NS", "B": "NS"}
    assert result["profile"] == {"A": "NS", "B": "NS"}
    assert result["path"] == [("A", "NS"), ("B", "NS")]
    assert result["action_path"] == ("NS", "NS")
    assert result["payoff_A"] == pytest.approx(10.0)
    assert result["payoff_B"] == pytest.approx(8.0)
    assert result["payoffs"] == {
        "A": pytest.approx(10.0),
        "B": pytest.approx(8.0),
    }
    assert result["best_responses"] == {
        "B": {"NS": ["NS"], "EW": ["EW"]},
    }
    assert result["first_mover_best_actions"] == ["NS"]
    assert "Backward induction" in result["note"]


def test_shared_example_from_state_and_aliases():
    result = backward_induction_from_state(SHARED_STATE)

    assert result["outcome"] == ("NS", "NS")
    assert result["payoff_A"] == pytest.approx(10.0)
    assert result["payoff_B"] == pytest.approx(8.0)
    assert sequential_from_state(SHARED_STATE)["outcome"] == ("NS", "NS")
    assert solve_sequential_game(*build_payoffs(SHARED_STATE))["outcome"] == (
        "NS",
        "NS",
    )
    assert sequential_nash(*build_payoffs(SHARED_STATE))["outcome"] == (
        "NS",
        "NS",
    )
    assert solve_extensive_form(*build_payoffs(SHARED_STATE))["outcome"] == (
        "NS",
        "NS",
    )


def test_extensive_form_tree_representation():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    tree = build_extensive_form(payoff_A, payoff_B)

    assert tree["type"] == "decision"
    assert tree["player"] == "A"
    assert set(tree["children"]) == {"NS", "EW"}

    ns_node = tree["children"]["NS"]
    assert ns_node["type"] == "decision"
    assert ns_node["player"] == "B"
    assert ns_node["action_from_parent"] == "NS"
    assert ns_node["parent_player"] == "A"
    assert set(ns_node["children"]) == {"NS", "EW"}

    ns_ns = ns_node["children"]["NS"]
    assert ns_ns["type"] == "terminal"
    assert ns_ns["actions"] == ("NS", "NS")
    assert ns_ns["profile"] == {"A": "NS", "B": "NS"}
    assert ns_ns["payoff_A"] == pytest.approx(10.0)
    assert ns_ns["payoff_B"] == pytest.approx(8.0)
    assert ns_ns["payoffs"] == {
        "A": pytest.approx(10.0),
        "B": pytest.approx(8.0),
    }

    ns_ew = ns_node["children"]["EW"]
    assert ns_ew["payoff_A"] == pytest.approx(0.0)
    assert ns_ew["payoff_B"] == pytest.approx(5.0)

    ew_node = tree["children"]["EW"]
    assert ew_node["player"] == "B"
    assert ew_node["children"]["NS"]["payoff_A"] == pytest.approx(4.0)
    assert ew_node["children"]["NS"]["payoff_B"] == pytest.approx(4.0)
    assert ew_node["children"]["EW"]["payoff_A"] == pytest.approx(4.0)
    assert ew_node["children"]["EW"]["payoff_B"] == pytest.approx(5.0)

    assert extensive_form(payoff_A, payoff_B) == tree
    assert extensive_form_game(payoff_A, payoff_B) == tree
    assert game_tree(payoff_A, payoff_B) == tree


def test_sequential_outcome_is_state_dependent():
    assert backward_induction_from_state(DOMINANCE_STATE)["outcome"] == (
        "EW",
        "EW",
    )
    dominance = backward_induction_from_state(DOMINANCE_STATE)
    assert dominance["payoff_A"] == pytest.approx(5.0)
    assert dominance["payoff_B"] == pytest.approx(5.0)

    assert backward_induction_from_state(EW_ONLY_STATE)["outcome"] == (
        "EW",
        "EW",
    )
    assert backward_induction_from_state(NS_ONLY_STATE)["outcome"] == (
        "NS",
        "NS",
    )


def test_arbitrary_matrices_and_b_first_variant():
    # After A=NS, B chooses NS (1 > 0) and A gets 0.
    # After A=EW, B chooses EW (1 > 0) and A gets 4.
    # A therefore chooses EW.
    payoff_A = np.array([[0.0, 1.0], [5.0, 4.0]])
    payoff_B = np.array([[1.0, 0.0], [0.0, 1.0]])

    result = backward_induction(payoff_A, payoff_B)
    assert result["outcome"] == ("EW", "EW")
    assert result["payoff_A"] == pytest.approx(4.0)
    assert result["payoff_B"] == pytest.approx(1.0)
    assert result["best_responses"] == {
        "B": {"NS": ["NS"], "EW": ["EW"]},
    }
    assert result["first_mover_best_actions"] == ["EW"]

    # If B moves first: after B=NS, A chooses EW (5 > 0), B gets 0;
    # after B=EW, A chooses EW (4 > 1), B gets 1; B chooses EW.
    b_first = backward_induction(payoff_A, payoff_B, first_mover="B")
    assert b_first["first_mover"] == "B"
    assert b_first["second_mover"] == "A"
    assert b_first["outcome"] == ("EW", "EW")
    assert b_first["path"] == [("B", "EW"), ("A", "EW")]
    assert b_first["action_path"] == ("EW", "EW")
    assert b_first["best_responses"] == {
        "A": {"NS": ["EW"], "EW": ["EW"]},
    }
    assert b_first["first_mover_best_actions"] == ["EW"]
    assert b_first["payoff_A"] == pytest.approx(4.0)
    assert b_first["payoff_B"] == pytest.approx(1.0)


def test_shared_example_b_first_also_gives_ns_ns():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    result = backward_induction(payoff_A, payoff_B, first_mover="B")

    assert result["outcome"] == ("NS", "NS")
    assert result["path"] == [("B", "NS"), ("A", "NS")]
    assert result["best_responses"] == {
        "A": {"NS": ["NS"], "EW": ["EW"]},
    }
    assert result["payoff_A"] == pytest.approx(10.0)
    assert result["payoff_B"] == pytest.approx(8.0)


def test_backward_induction_ties_report_all_best_responses():
    payoff_A = np.zeros((2, 2))
    payoff_B = np.zeros((2, 2))
    result = backward_induction(payoff_A, payoff_B)

    assert result["outcome"] == ("NS", "NS")
    assert result["best_responses"] == {
        "B": {"NS": ["NS", "EW"], "EW": ["NS", "EW"]},
    }
    assert result["first_mover_best_actions"] == ["NS", "EW"]
    assert "indifferent" in result["note"].lower()


def test_sequential_validation_rejects_red_and_3x3():
    payoff_A, payoff_B = build_payoffs(SHARED_STATE)
    payoff_3x3 = np.zeros((3, 3))

    with pytest.raises(ValueError):
        backward_induction(payoff_A, payoff_B, actions=("NS", "RED"))
    with pytest.raises(ValueError):
        backward_induction(payoff_A, payoff_B, actions=("NS", "EW", "RED"))
    with pytest.raises(ValueError):
        backward_induction(payoff_3x3, payoff_B)
    with pytest.raises(ValueError):
        backward_induction(payoff_A, payoff_3x3)
    with pytest.raises(ValueError):
        backward_induction([[1.0, 2.0]], payoff_B)
    with pytest.raises(ValueError):
        backward_induction(
            [[1.0, float("nan")], [2.0, 3.0]], payoff_B
        )
    with pytest.raises(ValueError):
        backward_induction(payoff_A, payoff_B, tol=-1.0)
    with pytest.raises(ValueError):
        backward_induction(payoff_A, payoff_B, first_mover="C")
    with pytest.raises(ValueError):
        build_extensive_form(payoff_A, payoff_B, actions=("NS", "RED"))
    with pytest.raises(ValueError):
        build_extensive_form(payoff_3x3, payoff_B)
    with pytest.raises(ValueError):
        build_extensive_form(payoff_A, payoff_B, first_mover="C")


# ---------------------------------------------------------------------------
# Beliefs
# ---------------------------------------------------------------------------


def test_belief_initial_distribution_and_updates_every_step():
    belief = Belief(prob_ns=0.5, alpha=0.25)

    assert belief.probabilities == {"NS": 0.5, "EW": 0.5}
    assert belief.prob_ns == pytest.approx(0.5)
    assert belief.prob_ew == pytest.approx(0.5)
    assert set(belief.probabilities) == {"NS", "EW"}
    assert sum(belief.probabilities.values()) == pytest.approx(1.0)
    assert belief["NS"] == pytest.approx(0.5)
    assert belief.updates == 0

    after_ns = belief.update("NS")
    assert after_ns == {
        "NS": pytest.approx(0.625),
        "EW": pytest.approx(0.375),
    }
    assert belief.updates == 1
    assert sum(belief.probabilities.values()) == pytest.approx(1.0)

    after_ew = belief.observe("EW")
    assert after_ew["NS"] == pytest.approx(0.75 * 0.625)
    assert after_ew["EW"] == pytest.approx(1.0 - 0.75 * 0.625)
    assert belief.updates == 2
    assert set(after_ew) == {"NS", "EW"}
    assert sum(after_ew.values()) == pytest.approx(1.0)

    # alpha=1 jumps directly to the observed action.
    belief.update("EW", alpha=1.0)
    assert belief.probabilities == {"NS": 0.0, "EW": 1.0}
    belief.update("NS", alpha=1.0)
    assert belief.probabilities == {"NS": 1.0, "EW": 0.0}


def test_update_probability_and_smoothing_helper():
    assert update_probability(0.5, "NS", alpha=0.2) == pytest.approx(0.6)
    assert update_probability(0.5, "EW", alpha=0.2) == pytest.approx(0.4)
    assert smoothing_update(0.5, "NS", alpha=0.5) == pytest.approx(0.75)
    assert update_probability(0.0, "EW", alpha=0.2) == pytest.approx(0.0)
    assert update_probability(1.0, "NS", alpha=0.2) == pytest.approx(1.0)


def test_independent_beliefs_update_for_both_agents():
    beliefs = Beliefs(initial_prob_ns=0.5, alpha=0.2)

    assert beliefs.belief_A_about_B == {"NS": 0.5, "EW": 0.5}
    assert beliefs.belief_B_about_A == {"NS": 0.5, "EW": 0.5}
    assert beliefs.steps == 0

    updated = beliefs.update({"A": "NS", "B": "EW"})
    # A observes B=EW -> P(A's belief NS) moves toward 0.
    assert updated["A"] == {
        "NS": pytest.approx(0.4),
        "EW": pytest.approx(0.6),
    }
    # B observes A=NS -> P(B's belief NS) moves toward 1.
    assert updated["B"] == {
        "NS": pytest.approx(0.6),
        "EW": pytest.approx(0.4),
    }
    assert beliefs.steps == 1
    assert set(beliefs.belief_A_about_B) == {"NS", "EW"}
    assert set(beliefs.belief_B_about_A) == {"NS", "EW"}
    for distribution in (updated["A"], updated["B"]):
        assert sum(distribution.values()) == pytest.approx(1.0)

    second = beliefs.observe({"A": "NS", "B": "EW"}, info={"steps": 1})
    assert second["A"]["NS"] == pytest.approx(0.8 * 0.4)
    assert second["B"]["NS"] == pytest.approx(0.8 * 0.6 + 0.2)
    assert beliefs.steps == 2
    assert beliefs.beliefs == {
        "A": pytest.approx(second["A"]),
        "B": pytest.approx(second["B"]),
    }

    # The two beliefs are independent objects.
    beliefs.A.reset()
    assert beliefs.belief_A_about_B == {"NS": 0.5, "EW": 0.5}
    assert beliefs.belief_B_about_A["NS"] == pytest.approx(0.68)

    reset = beliefs.reset()
    assert reset == {
        "A": {"NS": 0.5, "EW": 0.5},
        "B": {"NS": 0.5, "EW": 0.5},
    }
    assert beliefs.steps == 0


def test_belief_aliases_and_manager_aliases():
    assert BeliefState is Beliefs
    assert AgentBeliefs is Beliefs
    assert BeliefModel is Beliefs
    assert BeliefDistribution is Belief

    manager = BeliefState(initial_prob_ns=0.25, alpha=0.5)
    assert manager.belief_A_about_B == {"NS": 0.25, "EW": 0.75}
    assert manager.update_from_step({"A": "EW", "B": "EW"})["A"] == {
        "NS": pytest.approx(0.125),
        "EW": pytest.approx(0.875),
    }


def test_beliefs_validation_rejects_invalid_probabilities_and_red():
    for bad in (-0.1, 1.1, float("nan"), float("inf"), True, "0.5", None):
        with pytest.raises(ValueError):
            validate_probability(bad)
        with pytest.raises(ValueError):
            Belief(prob_ns=bad)

    for bad_alpha in (0.0, -0.1, 1.1, float("nan"), float("inf"), True, "0.2"):
        with pytest.raises(ValueError):
            validate_alpha(bad_alpha)
        with pytest.raises(ValueError):
            Belief(alpha=bad_alpha)

    with pytest.raises(ValueError):
        validate_action("RED")
    with pytest.raises(ValueError):
        Belief().update("RED")
    with pytest.raises(ValueError):
        Beliefs(initial_prob_ns=-0.2)
    with pytest.raises(ValueError):
        Beliefs(alpha=0.0)
    with pytest.raises(ValueError):
        Beliefs().update({"A": "NS", "B": "RED"})
    with pytest.raises(ValueError):
        Beliefs().update({"A": "NS"})
    with pytest.raises(ValueError):
        Beliefs().update({"A": "NS", "B": "EW", "C": "NS"})
    with pytest.raises(ValueError):
        Beliefs().update({"A": "NS", "B": "EW"}, info="not-a-dict")
    with pytest.raises(ValueError):
        Beliefs().update(["NS", "EW"])

    with pytest.raises(ValueError):
        validate_distribution({"NS": 0.5, "RED": 0.5})
    with pytest.raises(ValueError):
        validate_distribution({"NS": 0.5})
    with pytest.raises(ValueError):
        validate_distribution({"NS": 0.5, "EW": 0.4})
    with pytest.raises(ValueError):
        validate_distribution({"NS": -0.2, "EW": 1.2})
    assert validate_distribution({"NS": 0.25, "EW": 0.75}) == {
        "NS": 0.25,
        "EW": 0.75,
    }


# ---------------------------------------------------------------------------
# Intelligent agents
# ---------------------------------------------------------------------------


def test_agent_expected_payoffs_and_choices_on_shared_example():
    agent_A = IntelligentAgent("A")
    agent_B = IntelligentAgent("B")

    # Uniform belief: A NS = .5*10 + .5*0 = 5, EW = .5*4 + .5*4 = 4.
    assert agent_A.expected_payoffs(SHARED_STATE) == {
        "NS": pytest.approx(5.0),
        "EW": pytest.approx(4.0),
    }
    # Uniform belief: B NS = .5*8 + .5*4 = 6, EW = .5*5 + .5*5 = 5.
    assert agent_B.expected_payoffs(SHARED_STATE) == {
        "NS": pytest.approx(6.0),
        "EW": pytest.approx(5.0),
    }
    assert agent_A.choose(SHARED_STATE) == "NS"
    assert agent_B.choose(SHARED_STATE) == "NS"
    assert agent_A.updates == 0
    assert agent_B.updates == 0


def test_agent_choices_are_state_dependent_and_only_two_actions():
    agent_A = IntelligentAgent("A")
    agent_B = IntelligentAgent("B")

    assert agent_A.choose(DOMINANCE_STATE) == "EW"
    assert agent_B.choose(DOMINANCE_STATE) == "EW"
    assert agent_A.choose(EW_ONLY_STATE) == "EW"
    assert agent_B.choose(EW_ONLY_STATE) == "EW"
    assert agent_A.choose(NS_ONLY_STATE) == "NS"
    assert agent_B.choose(NS_ONLY_STATE) == "NS"

    for state in (
        SHARED_STATE,
        DOMINANCE_STATE,
        EW_ONLY_STATE,
        NS_ONLY_STATE,
    ):
        action_A = agent_A.choose(state)
        action_B = agent_B.choose(state)
        assert action_A in ACTIONS
        assert action_B in ACTIONS
        assert action_A != "RED"
        assert action_B != "RED"


def test_agents_choose_independently_and_simultaneously():
    agent_A = IntelligentAgent("A", alpha=0.25)
    agent_B = IntelligentAgent("B", alpha=0.25)
    belief_A_before = agent_A.belief
    belief_B_before = agent_B.belief

    # Choosing must not inspect or update the neighbour's same-step action.
    action_A = agent_A.choose(SHARED_STATE)
    assert agent_A.belief == belief_A_before
    assert agent_B.belief == belief_B_before
    assert agent_A.updates == 0
    assert agent_B.updates == 0
    action_B = agent_B.choose(SHARED_STATE)
    assert agent_B.belief == belief_B_before

    # Order of independent decisions does not change either action.
    fresh_A = IntelligentAgent("A", alpha=0.25)
    fresh_B = IntelligentAgent("B", alpha=0.25)
    action_B_reverse = fresh_B.choose(SHARED_STATE)
    action_A_reverse = fresh_A.choose(SHARED_STATE)
    assert (action_A, action_B) == (action_A_reverse, action_B_reverse)

    # Helper and pair wrapper return the agreed simultaneous action dict.
    pair = SimultaneousAgents(alpha=0.25)
    assert pair.choose(SHARED_STATE) == {"A": "NS", "B": "NS"}
    assert choose_simultaneously(agent_A, agent_B, SHARED_STATE) == {
        "A": action_A,
        "B": action_B,
    }
    assert pair.beliefs == {
        "A": {"NS": 0.5, "EW": 0.5},
        "B": {"NS": 0.5, "EW": 0.5},
    }
    assert pair.steps == 0
    assert pair.agent_A.updates == 0
    assert pair.agent_B.updates == 0


def test_agent_learning_updates_beliefs_and_changes_decision():
    agent_A = IntelligentAgent("A", alpha=0.25, initial_prob_ns=0.5)
    agent_B = IntelligentAgent("B", alpha=0.25, initial_prob_ns=0.5)

    # On the shared example A chooses NS while q > 0.4; B chooses NS while
    # p > 0.25.
    assert agent_A.choose(SHARED_STATE) == "NS"
    assert agent_B.choose(SHARED_STATE) == "NS"

    updated_A = agent_A.observe({"A": "NS", "B": "EW"})
    updated_B = agent_B.observe({"A": "NS", "B": "EW"})
    assert updated_A == {
        "NS": pytest.approx(0.375),
        "EW": pytest.approx(0.625),
    }
    assert updated_B == {
        "NS": pytest.approx(0.625),
        "EW": pytest.approx(0.375),
    }
    assert agent_A.updates == 1
    assert agent_B.updates == 1
    assert set(agent_A.belief) == {"NS", "EW"}
    assert sum(agent_A.belief.values()) == pytest.approx(1.0)
    assert sum(agent_B.belief.values()) == pytest.approx(1.0)

    # Direct neighbour action form and info dict are accepted.
    assert agent_A.observe("NS")["NS"] == pytest.approx(
        0.75 * 0.375 + 0.25
    )
    assert agent_A.updates == 2

    # Repeatedly observing EW makes A believe B plays EW and switch to EW.
    for _ in range(10):
        agent_A.observe("EW")
    assert agent_A.belief["NS"] < 0.4
    assert agent_A.choose(SHARED_STATE) == "EW"

    # Repeatedly observing A=EW makes B believe A plays EW and switch to EW.
    for _ in range(10):
        agent_B.observe({"A": "EW", "B": "NS"}, info={"step": 1})
    assert agent_B.belief["NS"] < 0.25
    assert agent_B.choose(SHARED_STATE) == "EW"


def test_simultaneous_agents_learning_and_reset():
    pair = SimultaneousAgents(alpha=0.25, initial_prob_ns=0.5)
    actions = pair.choose(SHARED_STATE)
    assert set(actions) == {"A", "B"}
    assert set(actions.values()).issubset(ACTIONS)
    assert pair.steps == 0

    beliefs = pair.observe({"A": "NS", "B": "EW"}, info={"step": 1})
    assert beliefs["A"] == {
        "NS": pytest.approx(0.375),
        "EW": pytest.approx(0.625),
    }
    assert beliefs["B"] == {
        "NS": pytest.approx(0.625),
        "EW": pytest.approx(0.375),
    }
    assert pair.steps == 1
    assert pair.agent_A.updates == 1
    assert pair.agent_B.updates == 1

    # Second step updates again and stays a valid distribution.
    pair.update({"A": "EW", "B": "NS"})
    assert pair.steps == 2
    assert pair.agent_A.updates == 2
    assert pair.agent_B.updates == 2
    for distribution in pair.beliefs.values():
        assert set(distribution) == {"NS", "EW"}
        assert sum(distribution.values()) == pytest.approx(1.0)

    pair.learn({"A": "NS", "B": "NS"})
    assert pair.steps == 3
    assert pair.reset() == {
        "A": {"NS": 0.5, "EW": 0.5},
        "B": {"NS": 0.5, "EW": 0.5},
    }
    assert pair.steps == 0
    assert pair.agent_A.updates == 0
    assert pair.agent_B.updates == 0


def test_agent_seeded_randomized_decisions_are_reproducible():
    first = IntelligentAgent("A", seed=42, epsilon=1.0)
    second = IntelligentAgent("A", seed=42, epsilon=1.0)
    sequence_first = [first.choose(SHARED_STATE) for _ in range(60)]
    sequence_second = [second.choose(SHARED_STATE) for _ in range(60)]

    assert sequence_first == sequence_second
    assert all(action in ACTIONS for action in sequence_first)
    assert set(sequence_first) == {"NS", "EW"}

    different = IntelligentAgent("A", seed=43, epsilon=1.0)
    assert [different.choose(SHARED_STATE) for _ in range(60)] != sequence_first

    first.reset()
    assert [first.choose(SHARED_STATE) for _ in range(60)] == sequence_first

    # epsilon=0 is deterministic best response regardless of seed.
    deterministic_one = IntelligentAgent("A", seed=1, epsilon=0.0)
    deterministic_two = IntelligentAgent("A", seed=2, epsilon=0.0)
    assert [
        deterministic_one.choose(SHARED_STATE) for _ in range(20)
    ] == ["NS"] * 20
    assert [
        deterministic_two.choose(SHARED_STATE) for _ in range(20)
    ] == ["NS"] * 20


def test_simultaneous_agents_seeded_randomized_decisions_reproducible():
    first = SimultaneousAgents(seed=7, epsilon=0.5)
    second = SimultaneousAgents(seed=7, epsilon=0.5)
    sequence_first = [first.choose(SHARED_STATE) for _ in range(40)]
    sequence_second = [second.choose(SHARED_STATE) for _ in range(40)]

    assert sequence_first == sequence_second
    assert all(set(actions) == {"A", "B"} for actions in sequence_first)
    assert all(
        action in ACTIONS
        for actions in sequence_first
        for action in actions.values()
    )
    assert any(
        actions["A"] != actions["B"] for actions in sequence_first
    )

    first.reset()
    assert [first.choose(SHARED_STATE) for _ in range(40)] == sequence_first


def test_agent_validation_rejects_invalid_inputs_and_red():
    with pytest.raises(ValueError):
        IntelligentAgent("C")
    with pytest.raises(ValueError):
        IntelligentAgent("A", alpha=0.0)
    with pytest.raises(ValueError):
        IntelligentAgent("A", alpha=1.5)
    with pytest.raises(ValueError):
        IntelligentAgent("A", initial_prob_ns=-0.1)
    with pytest.raises(ValueError):
        IntelligentAgent("A", initial_prob_ns=1.1)
    with pytest.raises(ValueError):
        IntelligentAgent("A", epsilon=-0.1)
    with pytest.raises(ValueError):
        IntelligentAgent("A", epsilon=1.1)
    with pytest.raises(ValueError):
        IntelligentAgent("A", seed=-1)
    with pytest.raises(ValueError):
        IntelligentAgent("A", seed="42")

    agent = IntelligentAgent("A")
    with pytest.raises(ValueError):
        agent.observe("RED")
    with pytest.raises(ValueError):
        agent.observe({"A": "NS", "B": "RED"})
    with pytest.raises(ValueError):
        agent.observe({"A": "NS"})
    with pytest.raises(ValueError):
        agent.observe({"A": "NS", "B": "EW"}, info="bad")
    with pytest.raises(ValueError):
        agent.observe(["NS", "EW"])
    with pytest.raises(ValueError):
        agent.choose({"A": {"NS": 0}, "B": {"NS": 0}})

    pair = SimultaneousAgents()
    with pytest.raises(ValueError):
        pair.observe({"A": "NS", "B": "RED"})
    with pytest.raises(ValueError):
        pair.observe({"A": "NS"})
    with pytest.raises(ValueError):
        pair.observe(["NS", "EW"])

    agent_A = IntelligentAgent("A")
    agent_B = IntelligentAgent("B")
    with pytest.raises(ValueError):
        choose_simultaneously(agent_B, agent_A, SHARED_STATE)
    with pytest.raises(ValueError):
        choose_simultaneously("not-an-agent", agent_B, SHARED_STATE)
    with pytest.raises(ValueError):
        update_agents(agent_B, agent_A, {"A": "NS", "B": "NS"})
    with pytest.raises(ValueError):
        update_agents(agent_A, agent_B, {"A": "NS", "B": "RED"})


def test_agent_and_belief_aliases():
    assert Agent is IntelligentAgent
    assert SimultaneousAgentSystem is SimultaneousAgents
    assert AgentPair is SimultaneousAgents

    agent = Agent("A", seed=3)
    assert agent.intersection == "A"
    assert agent.neighbor == "B"
    assert repr(agent).startswith("IntelligentAgent(")
    assert repr(Beliefs()).startswith("Beliefs(")
