"""Pure-Python simulation engine for the interactive traffic GUI.

Contains zero Tkinter or Matplotlib imports so all simulation, game-theory,
belief, and comparison logic is cleanly testable headless.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from traffic.agents.agents import SimultaneousAgents
from traffic.agents.sequential import backward_induction_from_state
from traffic.environment.environment import TrafficEnvironment
from traffic.environment.traffic_generator import SCENARIO_MEANS
from traffic.game_theory.mixed_nash import mixed_nash
from traffic.game_theory.normal_form import (
    ACTIONS,
    COORDINATION_BONUS,
    SPILLBACK_PENALTY,
    build_payoffs,
)
from traffic.game_theory.pure_nash import pure_nash
from traffic.simulation.controllers import (
    FixedTimeController,
    NashEquilibriumController,
    RandomController,
)

SHARED_EXAMPLE_TEMPLATE = {
    "A": {"NS": 6, "EW": 4},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 2,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

EMPTY_STATE_TEMPLATE = {
    "A": {"NS": 0, "EW": 0},
    "B": {"NS": 0, "EW": 0},
    "road_occupancy": 0,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

SIMULTANEOUS_STRATEGY_KEYS = (
    "fixed_time",
    "random",
    "nash_equilibrium",
    "beliefs",
)

STRATEGY_SPECS: dict[str, dict[str, str]] = {
    "beliefs": {
        "label": "Beliefs (Learning Agents)",
        "short": "Beliefs",
        "color": "#A78BFA",
        "tag": "Learning",
        "description": (
            "Independent A & B agents pick expected-payoff best responses "
            "using learned P(NS) beliefs updated every step."
        ),
    },
    "nash_equilibrium": {
        "label": "Nash Equilibrium",
        "short": "Nash Eq.",
        "color": "#38BDF8",
        "tag": "Game Theory",
        "description": (
            "Recomputes pure Nash equilibria from the live 2×2 payoff matrix "
            "and picks the highest joint payoff."
        ),
    },
    "fixed_time": {
        "label": "Fixed-Time Baseline",
        "short": "Fixed-Time",
        "color": "#14B8A6",
        "tag": "Baseline",
        "description": (
            "Deterministic schedule alternating NS and EW every N steps "
            "at both intersections regardless of queues."
        ),
    },
    "random": {
        "label": "Random Baseline",
        "short": "Random",
        "color": "#F97316",
        "tag": "Baseline",
        "description": (
            "Independently samples NS or EW uniformly at random for A and B "
            "using a reproducible seeded RNG."
        ),
    },
    "sequential": {
        "label": "Sequential (Backward Induction)",
        "short": "Sequential",
        "color": "#F59E0B",
        "tag": "Demo Mode",
        "description": (
            "Turn-by-turn demo: A commits first, B observes and best-responds "
            "(not part of the simultaneous benchmark)."
        ),
    },
}


class SequentialDemoController:
    """Turn-by-turn demo controller using backward induction (A moves first)."""

    def __init__(self, first_mover: str = "A", tol: float = 1e-9):
        self.first_mover = first_mover
        self.tol = tol

    def choose(self, state: dict[str, Any]) -> dict[str, str]:
        result = backward_induction_from_state(
            state, actions=ACTIONS, tol=self.tol, first_mover=self.first_mover
        )
        return dict(result["actions"])


@dataclass
class SimulationConfig:
    strategy: str = "beliefs"
    scenario: str = "Light"
    seed: int = 1
    start_mode: str = "shared_example"
    alpha: float = 0.2
    epsilon: float = 0.0
    initial_prob_ns: float = 0.5
    phase_length: int = 5
    road_capacity: int = 6
    b_queue_capacity: int = 6

    def validate(self) -> None:
        if self.strategy not in STRATEGY_SPECS:
            raise ValueError(f"Unknown strategy {self.strategy!r}.")
        if self.scenario not in SCENARIO_MEANS:
            raise ValueError(f"Unknown scenario {self.scenario!r}.")
        if self.start_mode not in ("empty", "shared_example"):
            raise ValueError(f"Unknown start_mode {self.start_mode!r}.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1].")
        if not (0.0 <= self.epsilon <= 1.0):
            raise ValueError("epsilon must be in [0, 1].")
        if not (0.0 <= self.initial_prob_ns <= 1.0):
            raise ValueError("initial_prob_ns must be in [0, 1].")
        if self.phase_length < 1:
            raise ValueError("phase_length must be >= 1.")
        if self.road_capacity < 1:
            raise ValueError("road_capacity must be >= 1.")
        if self.b_queue_capacity < 1:
            raise ValueError("b_queue_capacity must be >= 1.")


@dataclass
class StepSnapshot:
    step: int
    pre_state: dict[str, Any]
    post_state: dict[str, Any]
    actions: dict[str, str] | None
    arrivals: dict[str, dict[str, int]] | None
    info: dict[str, Any] | None
    payoff_A: np.ndarray
    payoff_B: np.ndarray
    pure_equilibria: list[tuple[str, str]]
    mixed_result: dict[str, Any]
    sequential_result: dict[str, Any]
    beliefs_before: dict[str, dict[str, float]] | None
    beliefs_after: dict[str, dict[str, float]] | None
    expected_payoffs: dict[str, dict[str, float]] | None
    explanation: str
    total_network_exits: int
    avg_queue_length: float
    total_transfers: int
    total_blocked: int
    spillback_events: int
    coordination_events: int
    coordination_reward: int
    total_overflow: int


def copy_state(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "A": {"NS": int(state["A"]["NS"]), "EW": int(state["A"]["EW"])},
        "B": {"NS": int(state["B"]["NS"]), "EW": int(state["B"]["EW"])},
        "road_occupancy": int(state["road_occupancy"]),
        "road_capacity": int(state["road_capacity"]),
        "B_queue_capacity": int(state["B_queue_capacity"]),
    }


def total_queue(state: dict[str, Any]) -> int:
    return (
        int(state["A"]["NS"])
        + int(state["A"]["EW"])
        + int(state["B"]["NS"])
        + int(state["B"]["EW"])
    )


def build_initial_state(
    start_mode: str,
    road_capacity: int,
    b_queue_capacity: int,
) -> dict[str, Any]:
    template = (
        SHARED_EXAMPLE_TEMPLATE if start_mode == "shared_example" else EMPTY_STATE_TEMPLATE
    )
    state = copy_state(template)
    state["road_capacity"] = int(road_capacity)
    state["B_queue_capacity"] = int(b_queue_capacity)
    # Clamp safely if user lowers capacities below shared example values.
    state["road_occupancy"] = min(state["road_occupancy"], state["road_capacity"])
    state["B"]["NS"] = min(state["B"]["NS"], state["B_queue_capacity"])
    return state


def _make_controller(config: SimulationConfig):
    if config.strategy == "beliefs":
        return SimultaneousAgents(
            alpha=config.alpha,
            initial_prob_ns=config.initial_prob_ns,
            seed=config.seed,
            epsilon=config.epsilon,
        )
    if config.strategy == "nash_equilibrium":
        return NashEquilibriumController()
    if config.strategy == "fixed_time":
        return FixedTimeController(phase_length=config.phase_length)
    if config.strategy == "random":
        return RandomController(seed=config.seed)
    if config.strategy == "sequential":
        return SequentialDemoController(first_mover="A")
    raise ValueError(f"Unsupported strategy: {config.strategy!r}")


def _analyze_state(state: dict[str, Any]):
    payoff_A, payoff_B = build_payoffs(state)
    pure_eq = pure_nash(payoff_A, payoff_B, actions=ACTIONS)
    mixed_res = mixed_nash(payoff_A, payoff_B, actions=ACTIONS)
    seq_res = backward_induction_from_state(state, actions=ACTIONS, first_mover="A")
    return payoff_A, payoff_B, pure_eq, mixed_res, seq_res


def _copy_beliefs(controller: Any) -> dict[str, dict[str, float]] | None:
    if not isinstance(controller, SimultaneousAgents):
        return None
    raw = controller.beliefs
    return {
        "A": {"NS": float(raw["A"]["NS"]), "EW": float(raw["A"]["EW"])},
        "B": {"NS": float(raw["B"]["NS"]), "EW": float(raw["B"]["EW"])},
    }


def _expected_payoffs(controller: Any, state: dict[str, Any]) -> dict[str, dict[str, float]] | None:
    if not isinstance(controller, SimultaneousAgents):
        return None
    return {
        "A": controller.agent_A.expected_payoffs(state),
        "B": controller.agent_B.expected_payoffs(state),
    }


def _format_explanation(
    strategy: str,
    actions: dict[str, str],
    info: dict[str, Any],
    pure_eq: list[tuple[str, str]],
    expected_payoffs: dict[str, dict[str, float]] | None,
    beliefs_after: dict[str, dict[str, float]] | None,
) -> str:
    a_act, b_act = actions["A"], actions["B"]
    exits = info["network_exits"]
    transfers = info["transfers"]
    received = info["received"]
    blocked = info["blocked"]
    coord = info["coordination_events"]

    if strategy == "beliefs" and expected_payoffs is not None:
        va = expected_payoffs["A"]
        vb = expected_payoffs["B"]
        reason = (
            f"A chose {a_act} (V_NS={va['NS']:.2f}, V_EW={va['EW']:.2f}); "
            f"B chose {b_act} (V_NS={vb['NS']:.2f}, V_EW={vb['EW']:.2f})."
        )
        if beliefs_after is not None:
            reason += (
                f" Updated P(NS): A→B {beliefs_after['A']['NS'] * 100:.0f}%, "
                f"B→A {beliefs_after['B']['NS'] * 100:.0f}%."
            )
    elif strategy == "nash_equilibrium":
        if pure_eq:
            eq_txt = ", ".join(f"({x},{y})" for x, y in pure_eq)
            reason = f"Pure Nash [{eq_txt}] → picked ({a_act}, {b_act}) for best joint payoff."
        else:
            reason = f"No pure Nash equilibrium; queue-pressure fallback chose ({a_act}, {b_act})."
    elif strategy == "fixed_time":
        reason = f"Fixed-time schedule switched both lights to ({a_act}, {b_act})."
    elif strategy == "random":
        reason = f"Seeded uniform random draw picked ({a_act}, {b_act})."
    else:
        reason = (
            f"Sequential backward induction (A first, B observes) yielded "
            f"({a_act}, {b_act})."
        )

    outcome_parts = [f"{exits} exited"]
    if transfers:
        outcome_parts.append(f"{transfers} A→road")
    if received:
        outcome_parts.append(f"{received} road→B")
    if coord:
        outcome_parts.append(f"green wave +{COORDINATION_BONUS}")
    if blocked:
        outcome_parts.append(f"spillback {blocked} blocked (-{SPILLBACK_PENALTY * blocked})")
    if info.get("overflow", 0):
        outcome_parts.append(f"{info['overflow']} B.NS overflow")

    return f"{reason} Outcome: {', '.join(outcome_parts)}."


class SimulationEngine:
    """Stateful step-by-step driver backing the Live Simulation tab."""

    def __init__(self, config: SimulationConfig | None = None):
        self.config = config or SimulationConfig()
        self.config.validate()
        self.env: TrafficEnvironment
        self.controller: Any
        self.state: dict[str, Any]
        self.step_count = 0
        self.total_network_exits = 0
        self.total_transfers = 0
        self.total_blocked = 0
        self.spillback_events = 0
        self.coordination_events = 0
        self.coordination_reward = 0
        self.total_overflow = 0
        self.queue_sum = 0
        self.queue_history: list[int] = []
        self.road_history: list[int] = []
        self.exits_history: list[int] = []
        self.belief_a_history: list[float] = []
        self.belief_b_history: list[float] = []
        self.last_snapshot: StepSnapshot | None = None
        self.reset(self.config)

    def reset(self, config: SimulationConfig | None = None) -> StepSnapshot:
        if config is not None:
            config.validate()
            self.config = config

        init_state = build_initial_state(
            self.config.start_mode,
            self.config.road_capacity,
            self.config.b_queue_capacity,
        )
        self.env = TrafficEnvironment(
            init_state,
            arrival_rates=dict(SCENARIO_MEANS[self.config.scenario]),
            seed=self.config.seed,
        )
        self.controller = _make_controller(self.config)
        self.state = copy_state(init_state)

        self.step_count = 0
        self.total_network_exits = 0
        self.total_transfers = 0
        self.total_blocked = 0
        self.spillback_events = 0
        self.coordination_events = 0
        self.coordination_reward = 0
        self.total_overflow = 0
        self.queue_sum = 0

        self.queue_history = [total_queue(self.state)]
        self.road_history = [self.state["road_occupancy"]]
        self.exits_history = [0]

        beliefs_now = _copy_beliefs(self.controller)
        if beliefs_now is not None:
            self.belief_a_history = [beliefs_now["A"]["NS"]]
            self.belief_b_history = [beliefs_now["B"]["NS"]]
        else:
            self.belief_a_history = []
            self.belief_b_history = []

        payoff_A, payoff_B, pure_eq, mixed_res, seq_res = _analyze_state(self.state)
        exp_pay = _expected_payoffs(self.controller, self.state)

        start_desc = (
            "Shared Example state loaded"
            if self.config.start_mode == "shared_example"
            else "Empty queues initialized"
        )
        snap = StepSnapshot(
            step=0,
            pre_state=copy_state(self.state),
            post_state=copy_state(self.state),
            actions=None,
            arrivals=None,
            info=None,
            payoff_A=payoff_A,
            payoff_B=payoff_B,
            pure_equilibria=pure_eq,
            mixed_result=mixed_res,
            sequential_result=seq_res,
            beliefs_before=beliefs_now,
            beliefs_after=beliefs_now,
            expected_payoffs=exp_pay,
            explanation=(
                f"{start_desc} ({self.config.scenario} scenario, seed {self.config.seed}). "
                "Press Step or Play to simulate."
            ),
            total_network_exits=0,
            avg_queue_length=float(total_queue(self.state)),
            total_transfers=0,
            total_blocked=0,
            spillback_events=0,
            coordination_events=0,
            coordination_reward=0,
            total_overflow=0,
        )
        self.last_snapshot = snap
        return snap

    def step(self) -> StepSnapshot:
        pre_state = copy_state(self.state)
        payoff_A, payoff_B, pure_eq, mixed_res, seq_res = _analyze_state(pre_state)
        beliefs_before = _copy_beliefs(self.controller)
        exp_pay = _expected_payoffs(self.controller, pre_state)

        actions = dict(self.controller.choose(copy_state(pre_state)))
        post_state, arrivals, info = self.env.step(actions)
        if hasattr(self.controller, "observe"):
            self.controller.observe(actions, info)

        beliefs_after = _copy_beliefs(self.controller)
        self.state = copy_state(post_state)
        self.step_count += 1

        q_now = total_queue(self.state)
        self.queue_sum += q_now
        self.total_network_exits += int(info["network_exits"])
        self.total_transfers += int(info["transfers"])
        self.total_blocked += int(info["blocked"])
        self.spillback_events += int(info["spillback_events"])
        self.coordination_events += int(info["coordination_events"])
        self.coordination_reward += int(info["coordination_reward"])
        self.total_overflow += int(info.get("overflow", 0))

        self.queue_history.append(q_now)
        self.road_history.append(int(self.state["road_occupancy"]))
        self.exits_history.append(self.total_network_exits)
        if beliefs_after is not None:
            self.belief_a_history.append(beliefs_after["A"]["NS"])
            self.belief_b_history.append(beliefs_after["B"]["NS"])

        explanation = _format_explanation(
            self.config.strategy,
            actions,
            info,
            pure_eq,
            exp_pay,
            beliefs_after,
        )

        snap = StepSnapshot(
            step=self.step_count,
            pre_state=pre_state,
            post_state=copy_state(self.state),
            actions=actions,
            arrivals=arrivals,
            info=info,
            payoff_A=payoff_A,
            payoff_B=payoff_B,
            pure_equilibria=pure_eq,
            mixed_result=mixed_res,
            sequential_result=seq_res,
            beliefs_before=beliefs_before,
            beliefs_after=beliefs_after,
            expected_payoffs=exp_pay,
            explanation=explanation,
            total_network_exits=self.total_network_exits,
            avg_queue_length=self.queue_sum / self.step_count,
            total_transfers=self.total_transfers,
            total_blocked=self.total_blocked,
            spillback_events=self.spillback_events,
            coordination_events=self.coordination_events,
            coordination_reward=self.coordination_reward,
            total_overflow=self.total_overflow,
        )
        self.last_snapshot = snap
        return snap

    def step_many(self, n: int) -> StepSnapshot:
        if n <= 0:
            raise ValueError("n must be positive.")
        snap = self.last_snapshot
        for _ in range(n):
            snap = self.step()
        assert snap is not None
        return snap


def _normalize_scores(results: list[dict[str, Any]]) -> None:
    higher_better = ("total_network_exits", "total_transfers", "coordination_events")
    lower_better = ("avg_queue_length", "total_blocked", "spillback_events")
    all_keys = higher_better + lower_better

    normalized_by_key: dict[str, list[float]] = {}
    for key in all_keys:
        vals = [float(item[key]) for item in results]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        if span <= 1e-12:
            normalized_by_key[key] = [1.0 for _ in vals]
        elif key in higher_better:
            normalized_by_key[key] = [(v - lo) / span for v in vals]
        else:
            normalized_by_key[key] = [(hi - v) / span for v in vals]

    for idx, item in enumerate(results):
        avg_norm = sum(normalized_by_key[k][idx] for k in all_keys) / len(all_keys)
        item["composite_score"] = round(avg_norm * 100.0, 1)


def compare_strategies(
    scenario: str,
    seed: int,
    steps: int = 200,
    *,
    alpha: float = 0.2,
    epsilon: float = 0.0,
    phase_length: int = 5,
    road_capacity: int = 6,
    b_queue_capacity: int = 6,
) -> list[dict[str, Any]]:
    """Run all 4 simultaneous strategies on identical scenario/seed/steps."""
    if scenario not in SCENARIO_MEANS:
        raise ValueError(f"Unknown scenario {scenario!r}.")
    if steps <= 0:
        raise ValueError("steps must be positive.")
    if seed < 0:
        raise ValueError("seed must be non-negative.")

    results: list[dict[str, Any]] = []
    for key in SIMULTANEOUS_STRATEGY_KEYS:
        cfg = SimulationConfig(
            strategy=key,
            scenario=scenario,
            seed=seed,
            start_mode="empty",
            alpha=alpha,
            epsilon=epsilon,
            initial_prob_ns=0.5,
            phase_length=phase_length,
            road_capacity=road_capacity,
            b_queue_capacity=b_queue_capacity,
        )
        engine = SimulationEngine(cfg)
        snap = engine.step_many(steps)
        spec = STRATEGY_SPECS[key]
        results.append(
            {
                "strategy": key,
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "steps": steps,
                "total_network_exits": snap.total_network_exits,
                "avg_queue_length": snap.avg_queue_length,
                "total_transfers": snap.total_transfers,
                "total_blocked": snap.total_blocked,
                "spillback_events": snap.spillback_events,
                "coordination_events": snap.coordination_events,
                "coordination_reward": snap.coordination_reward,
                "total_overflow": snap.total_overflow,
                "queue_history": list(engine.queue_history[1:]),
                "exits_history": list(engine.exits_history[1:]),
                "composite_score": 0.0,
            }
        )

    _normalize_scores(results)
    return results
