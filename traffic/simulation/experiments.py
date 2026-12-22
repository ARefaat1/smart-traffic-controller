"""Experiment runner: all controllers, all scenarios, fixed seeds.

Owner: Mazen

Runs the fixed-time and random baselines plus the game-theory and learning
controllers on the three traffic scenarios (Light, Heavy, Uneven) with fixed
seeds (default: 20 seeds, 500 steps) and saves:

    baseline_results.csv        (fixed_time, random)
    game_theory_results.csv     (game_theory)
    learning_results.csv        (learning)

The environment, traffic generator and agent modules owned by Refaat and
Kareem are still placeholders on ``develop``. This module therefore includes a
built-in ``ReferenceEnvironment`` implementing the agreed two-action physical
model and seeded Poisson arrivals, and accepts an optional
``environment_factory`` so the real environment can be injected later without
changing the runner or CSV schema.

Every row includes the metrics required by ``traffic.simulation.metrics``:
network exits (actual network exits only, never transfers/receipts), average
queue length, average waiting time (blank when not tracked), successful A->B
transfers, blocked vehicles, spillback events, and coordination events/reward.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from traffic.game_theory.normal_form import (
    ACTIONS,
    COORDINATION_BONUS,
    GREEN_CAPACITY,
)
from traffic.simulation import metrics
from traffic.simulation.controllers import (
    CONTROLLER_NAMES,
    create_controller,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "data"
DEFAULT_STEPS = 500
DEFAULT_SEEDS = 20

SCENARIOS = {
    "Light": {"NS": 1.0, "EW": 1.0},
    "Heavy": {"NS": 2.5, "EW": 2.5},
    "Uneven": {"NS": 4.0, "EW": 1.0},
}

INITIAL_STATE = {
    "A": {"NS": 0, "EW": 0},
    "B": {"NS": 0, "EW": 0},
    "road_occupancy": 0,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

CONTROLLER_FILES = {
    "fixed_time": "baseline_results.csv",
    "random": "baseline_results.csv",
    "game_theory": "game_theory_results.csv",
    "learning": "learning_results.csv",
}

CSV_COLUMNS = (
    "scenario",
    "controller",
    "seed",
    "total_network_exits",
    "avg_queue_length",
    "avg_waiting_time",
    "total_transfers",
    "total_blocked",
    "spillback_events",
    "coordination_events",
    "coordination_reward",
    "total_received",
    "total_overflow",
    "steps",
    "avg_network_exits_per_step",
)


def _copy_state(state):
    return {
        "A": {
            "NS": int(state["A"]["NS"]),
            "EW": int(state["A"]["EW"]),
        },
        "B": {
            "NS": int(state["B"]["NS"]),
            "EW": int(state["B"]["EW"]),
        },
        "road_occupancy": int(state["road_occupancy"]),
        "road_capacity": int(state["road_capacity"]),
        "B_queue_capacity": int(state["B_queue_capacity"]),
    }


class ReferenceEnvironment:
    """Reference two-action environment implementing the issue #1 contract.

    Used by the experiment runner until ``traffic/environment`` is
    implemented. Follows the agreed seven-step bookkeeping order and returns
    ``(next_state, arrivals, info)`` from :meth:`step`.
    """

    def __init__(self, state, arrival_rates=None, seed=0):
        self.state = _copy_state(state)
        rates = dict(arrival_rates or {"NS": 0.0, "EW": 0.0})
        self.arrival_rates = {
            "NS": float(rates.get("NS", 0.0)),
            "EW": float(rates.get("EW", 0.0)),
        }
        self.rng = np.random.default_rng(seed)

    def _sample_arrivals(self):
        rates = self.arrival_rates
        return {
            "A": {
                "NS": int(self.rng.poisson(rates["NS"])),
                "EW": int(self.rng.poisson(rates["EW"])),
            },
            "B": {
                "NS": int(self.rng.poisson(rates["NS"])),
                "EW": int(self.rng.poisson(rates["EW"])),
            },
        }

    def step(self, actions):
        if not isinstance(actions, dict) or set(actions) != {"A", "B"}:
            raise ValueError("actions must be a dict with keys A and B.")
        for intersection, action in actions.items():
            if action not in ACTIONS:
                raise ValueError(
                    f"Action for {intersection} must be 'NS' or 'EW'; "
                    f"got {action!r} ('RED' is not allowed)."
                )

        state = _copy_state(self.state)

        # 1. Generate external arrivals.
        arrivals = self._sample_arrivals()

        # 2. Add arrivals to queues; B.NS respects B_queue_capacity and any
        #    unaccepted arrivals are recorded as overflow.
        state["A"]["NS"] += arrivals["A"]["NS"]
        state["A"]["EW"] += arrivals["A"]["EW"]
        state["B"]["EW"] += arrivals["B"]["EW"]
        free_b_ns = max(
            0, state["B_queue_capacity"] - state["B"]["NS"]
        )
        accepted_b_ns = min(arrivals["B"]["NS"], free_b_ns)
        overflow = arrivals["B"]["NS"] - accepted_b_ns
        state["B"]["NS"] += accepted_b_ns

        # 3-4. B service and road->B receipt (only when B chooses NS).
        served_B_NS = 0
        served_B_EW = 0
        received = 0
        if actions["B"] == "NS":
            served_B_NS = min(state["B"]["NS"], GREEN_CAPACITY)
            state["B"]["NS"] -= served_B_NS
            free_space = max(
                0, state["B_queue_capacity"] - state["B"]["NS"]
            )
            received = min(
                state["road_occupancy"], GREEN_CAPACITY, free_space
            )
            state["road_occupancy"] -= received
            state["B"]["NS"] += received
        else:
            served_B_EW = min(state["B"]["EW"], GREEN_CAPACITY)
            state["B"]["EW"] -= served_B_EW

        # 5. A action.
        served_A_EW = 0
        transferred = 0
        blocked = 0
        if actions["A"] == "NS":
            requested = min(state["A"]["NS"], GREEN_CAPACITY)
            available_road = max(
                0, state["road_capacity"] - state["road_occupancy"]
            )
            transferred = min(requested, available_road)
            state["A"]["NS"] -= transferred
            state["road_occupancy"] += transferred
            blocked = requested - transferred
        else:
            served_A_EW = min(state["A"]["EW"], GREEN_CAPACITY)
            state["A"]["EW"] -= served_A_EW

        # 6. Capacities and non-negativity.
        assert 0 <= state["road_occupancy"] <= state["road_capacity"]
        assert 0 <= state["B"]["NS"] <= state["B_queue_capacity"]
        for intersection in ("A", "B"):
            for direction in ("NS", "EW"):
                assert state[intersection][direction] >= 0

        # 7. Event info.
        network_exits = served_A_EW + served_B_NS + served_B_EW
        coordination_event = int(
            actions["A"] == "NS"
            and actions["B"] == "NS"
            and (transferred > 0 or received > 0)
        )
        info = {
            "arrivals": arrivals,
            "arrivals_total": sum(arrivals["A"].values())
            + sum(arrivals["B"].values()),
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
            "spillback_events": 1 if blocked > 0 else 0,
            "network_exits": network_exits,
            "coordination_events": coordination_event,
            "coordination_reward": coordination_event * COORDINATION_BONUS,
            "overflow": overflow,
            "unaccepted": overflow,
            "road_occupancy": state["road_occupancy"],
            "actions": dict(actions),
        }

        self.state = state
        next_state = _copy_state(state)
        return next_state, arrivals, info


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_steps(steps):
    if not _is_int(steps) or int(steps) <= 0:
        raise ValueError("steps must be a positive integer.")
    return int(steps)


def _normalize_seeds(seeds):
    if seeds is None:
        seeds = DEFAULT_SEEDS
    if _is_int(seeds):
        count = int(seeds)
        if count <= 0:
            raise ValueError("seeds must be a positive integer or non-empty list.")
        return list(range(1, count + 1))

    if isinstance(seeds, (str, bytes)) or not hasattr(seeds, "__iter__"):
        raise ValueError("seeds must be a positive integer or non-empty list.")
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("seeds must be a positive integer or non-empty list.")
    normalized = []
    for seed in seed_list:
        if not _is_int(seed) or int(seed) < 0:
            raise ValueError(
                "Each seed must be a non-negative integer."
            )
        normalized.append(int(seed))
    return normalized


def _validate_actions(actions):
    if not isinstance(actions, dict) or set(actions) != {"A", "B"}:
        raise ValueError("Controller must return a dict with keys A and B.")
    for intersection in ("A", "B"):
        action = actions[intersection]
        if action not in ACTIONS:
            raise ValueError(
                f"Action for {intersection} must be 'NS' or 'EW'; "
                f"got {action!r} ('RED' is not allowed)."
            )
    return {"A": actions["A"], "B": actions["B"]}


def run_single_run(
    scenario,
    controller_name,
    seed,
    steps=DEFAULT_STEPS,
    environment_factory=None,
):
    """Run one scenario/controller/seed simulation and return its metric row.

    Args:
        scenario: One of ``Light``, ``Heavy``, ``Uneven``.
        controller_name: One of ``fixed_time``, ``random``, ``game_theory``,
            ``learning``.
        seed: Non-negative integer seed.
        steps: Positive number of simulation steps.
        environment_factory: Optional callable with the same signature as
            :class:`ReferenceEnvironment`; defaults to
            :class:`ReferenceEnvironment`.

    Returns:
        dict: One CSV row containing scenario, controller, seed and all
        required/optional metric columns.
    """
    if scenario not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario {scenario!r}; expected one of "
            f"{tuple(SCENARIOS)}."
        )
    if controller_name not in CONTROLLER_NAMES:
        raise ValueError(
            f"Unknown controller {controller_name!r}; expected one of "
            f"{CONTROLLER_NAMES}."
        )
    if not _is_int(seed) or int(seed) < 0:
        raise ValueError("seed must be a non-negative integer.")
    steps = _validate_steps(steps)
    seed = int(seed)

    factory = environment_factory or ReferenceEnvironment
    env = factory(
        _copy_state(INITIAL_STATE),
        arrival_rates=dict(SCENARIOS[scenario]),
        seed=seed,
    )
    controller = create_controller(controller_name, seed=seed)

    state = _copy_state(INITIAL_STATE)
    total_queues = []
    step_infos = []

    for _ in range(steps):
        actions = _validate_actions(controller.choose(state))
        state, _arrivals, info = env.step(actions)
        if hasattr(controller, "observe"):
            controller.observe(actions, info)
        total_queues.append(metrics.total_queue_length(state))
        step_infos.append(info)

    run_metrics = metrics.compute_run_metrics(
        total_queues, step_infos, waiting_times=None
    )
    avg_waiting_time = run_metrics["avg_waiting_time"]
    row = {
        "scenario": scenario,
        "controller": controller_name,
        "seed": seed,
        "total_network_exits": run_metrics["total_network_exits"],
        "avg_queue_length": run_metrics["avg_queue_length"],
        "avg_waiting_time": (
            "" if avg_waiting_time is None else avg_waiting_time
        ),
        "total_transfers": run_metrics["total_transfers"],
        "total_blocked": run_metrics["total_blocked"],
        "spillback_events": run_metrics["spillback_events"],
        "coordination_events": run_metrics["coordination_events"],
        "coordination_reward": run_metrics["coordination_reward"],
        "total_received": run_metrics["total_received"],
        "total_overflow": run_metrics["total_overflow"],
        "steps": run_metrics["steps"],
        "avg_network_exits_per_step": run_metrics[
            "avg_network_exits_per_step"
        ],
    }
    return {column: row[column] for column in CSV_COLUMNS}


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in CSV_COLUMNS})


def run_experiments(
    steps=DEFAULT_STEPS,
    seeds=DEFAULT_SEEDS,
    output_dir=None,
    environment_factory=None,
):
    """Run every controller on every scenario and save the three CSV files.

    Args:
        steps: Time steps per run (default: 500).
        seeds: Number of fixed seeds ``1..N`` (default: 20) or an explicit
            sequence of non-negative seed integers.
        output_dir: Directory where the CSV files are written (default:
            ``results/data`` in the project root).
        environment_factory: Optional environment factory for dependency
            injection/tests; defaults to :class:`ReferenceEnvironment`.

    Returns:
        dict: ``output_dir``, ``files`` (filename -> Path), ``n_runs`` and
        ``rows`` (filename -> list of row dicts).
    """
    steps = _validate_steps(steps)
    seed_list = _normalize_seeds(seeds)
    output_path = (
        DEFAULT_OUTPUT_DIR if output_dir is None else Path(output_dir)
    )
    output_path.mkdir(parents=True, exist_ok=True)

    rows_by_file = {
        filename: [] for filename in metrics.RESULT_FILES
    }

    for scenario in SCENARIOS:
        for controller_name in CONTROLLER_NAMES:
            filename = CONTROLLER_FILES[controller_name]
            for seed in seed_list:
                row = run_single_run(
                    scenario,
                    controller_name,
                    seed,
                    steps=steps,
                    environment_factory=environment_factory,
                )
                rows_by_file[filename].append(row)

    files = {}
    for filename in metrics.RESULT_FILES:
        path = output_path / filename
        _write_csv(path, rows_by_file[filename])
        files[filename] = path

    return {
        "output_dir": output_path,
        "files": files,
        "n_runs": sum(len(rows) for rows in rows_by_file.values()),
        "rows": rows_by_file,
    }
