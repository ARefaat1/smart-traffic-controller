# Smart Traffic Controller

Game Theory Applications in Intelligent Systems Using Python — two neighbouring
intersections **A (upstream)** and **B (downstream)** are controlled by
independent intelligent agents that choose signals simultaneously, observe
queues, and learn how their neighbour tends to behave. The project compares
game-theoretic and learning controllers against fixed-time and random
baselines.

## Updated two-action design

Each agent chooses exactly one of two actions: **`NS`** (North-South green,
East-West red) or **`EW`** (East-West green, North-South red). There is no
`"RED"` action. Both agents choose **simultaneously**; ordering inside
`env.step` is traffic bookkeeping only.

### Physical model

- Queues: `A.NS`, `A.EW`, `B.NS`, `B.EW`; external Poisson arrivals at both
  intersections.
- Connecting road A→B along NS with capacity `road_capacity` and occupancy
  `road_occupancy`; separate B NS receiving-queue capacity `B_queue_capacity`.
- One-way A→B NS progression only (no B→A traffic, turning movements, or other
  connections).
- A's NS green transfers up to `GREEN_CAPACITY = 6` vehicles onto the
  connecting road. If the road is full, blocked vehicles remain in `A.NS`
  (spillback).
- B's NS green serves `B.NS` locally and receives from the road up to
  `min(road_occupancy, 6, free space in B.NS)`. If B's NS queue is full, the
  road cannot discharge into B (backpressure).
- B's EW green serves `B.EW` locally and never receives from the road.
- A's EW green serves `A.EW` locally and transfers no NS vehicles.
- Coordination bonus (`COORDINATION_BONUS = 4`) is awarded only when both
  choose NS and there is **actual successful NS progression** (at least one
  transfer from A or receipt by B). EW/EW never receives coordination.
- Spillback penalty: `SPILLBACK_PENALTY = 2` per blocked A NS vehicle.

### State and actions

```python
state = {
    "A": {"NS": int, "EW": int},
    "B": {"NS": int, "EW": int},
    "road_occupancy": int,
    "road_capacity": int,
    "B_queue_capacity": int,
}
```

- Queues and capacities are non-negative integers, `road_occupancy <=
  road_capacity`, and `B.NS <= B_queue_capacity`.
- Actions are `"NS"` and `"EW"` only, chosen simultaneously as
  `{"A": action_A, "B": action_B}`.
- `"RED"` and 3×3 games are rejected everywhere.

### Payoff rules (`build_payoffs(state)`)

For each action profile `(a_A, a_B)` in `{"NS", "EW"} × {"NS", "EW"}`:

1. If `a_B == "NS"`: `served_B_NS = min(B.NS, 6)`, then `received_B =
   min(road_occupancy, 6, max(0, B_queue_capacity - (B.NS - served_B_NS)))`.
   If `a_B == "EW"`: `served_B_EW = min(B.EW, 6)`, `received_B = 0`.
2. Let `road_after_B = road_occupancy - received_B`. If `a_A == "NS"`:
   `requested_A = min(A.NS, 6)`, `transferred_A = min(requested_A,
   max(0, road_capacity - road_after_B))`, `blocked_A = requested_A -
   transferred_A`. If `a_A == "EW"`: `served_A_EW = min(A.EW, 6)`,
   `transferred_A = 0`, `blocked_A = 0`.
3. `coordination = 4` if `a_A == "NS"` and `a_B == "NS"` and
   `(transferred_A > 0 or received_B > 0)`, otherwise `0`.
4. `payoff_A = served_A_EW + transferred_A + coordination - 2 * blocked_A`
   and `payoff_B = served_B_NS + served_B_EW + received_B + coordination`.

`build_payoffs(state)` returns `(payoff_A, payoff_B)`, two 2×2 NumPy arrays
with rows = A's action and columns = B's action in `("NS", "EW")` order.

### Shared example

```python
shared_state = {
    "A": {"NS": 6, "EW": 4},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 2,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}
```

**A's payoffs**

| A \ B | NS | EW |
|-------|----|----|
| NS    | 10 | 0  |
| EW    | 4  | 4  |

**B's payoffs**

| A \ B | NS | EW |
|-------|----|----|
| NS    | 8  | 5  |
| EW    | 4  | 5  |

Combined `(A, B)`:

| A \ B | NS      | EW     |
|-------|---------|--------|
| NS    | (10, 8) | (0, 5) |
| EW    | (4, 4)  | (4, 5) |

Expected results: no action is strictly dominated; pure Nash equilibria are
`(NS, NS)` and `(EW, EW)`; mixed Nash has `P(A plays NS) = 0.25` and
`P(B plays NS) = 0.4`; sequential play with A first and B observing gives
`(NS, NS)` via backward induction. Other states can produce different results
and must be computed dynamically.

### Traffic scenarios

| Scenario | NS mean arrivals | EW mean arrivals |
|----------|------------------|------------------|
| Light    | 1.0 | 1.0 |
| Heavy    | 2.5 | 2.5 |
| Uneven   | 4.0 | 1.0 |

Arrivals are Poisson-distributed (applied to external arrivals at both
intersections by direction) and seeded so the same seed reproduces the same run.

## Game theory topics

| Topic | Module | Owner |
|-------|--------|-------|
| Normal form | `traffic/game_theory/normal_form.py` | Refaat |
| Dominance, IESDS, best response | `dominance.py`, `iesds.py`, `best_response.py` | Motassem |
| Pure Nash equilibrium | `traffic/game_theory/pure_nash.py` | Seif |
| Mixed strategies & mixed Nash | `traffic/game_theory/mixed_nash.py` | Mazen |
| Extensive form & beliefs | `sequential.py`, `beliefs.py` | Kareem Balbaa |
| Intelligent agents & learning | `traffic/agents/agents.py` | Kareem Balbaa |

See the GitHub issues (#1–#5) and `docs/project_plan.md` for full role details.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

With `uv` (optional):

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Dependencies: `numpy`, `matplotlib`, `pytest`.

## Usage

Run the complete pipeline (default: 500 steps, 20 seeds, outputs in
`results/`):

```bash
python main.py
```

Custom run:

```bash
python main.py --steps 500 --seeds 20 --output results
```

Run the tests:

```bash
pytest
```

`main.py` first prints the shared-example payoff matrices and pure Nash
equilibria, then calls the experiment runner to write the three result CSV
files with fixed seeds, validates and aggregates them, and generates all four
charts. The experiment runner uses the implemented `TrafficEnvironment` by
default and still accepts an optional `environment_factory` for tests or
dependency injection; `ReferenceEnvironment` remains only as a deprecated
compatibility wrapper around the same class.

### Implementation status

| Area | Files | Status |
|------|-------|--------|
| Normal form (two-action 2×2 shared example) | `traffic/game_theory/normal_form.py` | Implemented |
| Dominance, IESDS, best response (two-action 2×2) | `traffic/game_theory/dominance.py`, `traffic/game_theory/iesds.py`, `traffic/game_theory/best_response.py` | Implemented |
| Pure Nash equilibrium (2×2, rejects RED/3×3) | `traffic/game_theory/pure_nash.py` | Implemented |
| Mixed strategies & mixed Nash equilibrium (2×2, rejects RED/3×3) | `traffic/game_theory/mixed_nash.py` | Implemented |
| Extensive form & backward induction (2×2, rejects RED/3×3) | `traffic/agents/sequential.py` | Implemented |
| Beliefs over `{"NS","EW"}` with per-step updates | `traffic/agents/beliefs.py` | Implemented |
| Intelligent simultaneous learning agents with seeded exploration | `traffic/agents/agents.py` | Implemented |
| Fixed-time, random, game-theory and learning controllers | `traffic/simulation/controllers.py` | Implemented |
| Environment and generator (seven-step queue dynamics, spillback, backpressure, seeded Poisson arrivals) | `traffic/environment/environment.py`, `traffic/environment/traffic_generator.py` | Implemented |
| Experiment runner and CSV outputs (uses `TrafficEnvironment` by default) | `traffic/simulation/experiments.py` | Implemented |
| Metrics & charts (updated two-action metrics) | `traffic/simulation/metrics.py` | Implemented |
| Entry-point integration | `main.py` | Implemented |
| Tests (pure Nash, game theory, simulation, agents, metrics, environment, integration) | `tests/test_pure_nash.py`, `tests/test_game_theory.py`, `tests/test_simulation.py`, `tests/test_agents.py`, `tests/test_metrics.py`, `tests/test_environment.py`, `tests/test_integration.py` | Implemented |
| Methodology (dominance, IESDS, best response, mixed Nash, controllers, environment, experiments, extensive form, beliefs, agents) | `docs/methodology.md` | Implemented |
| Report sections and assembled report | `report/sections/*.md`, `report/final_report.md` | Implemented |

## Agreed module interfaces

- **State:** see the state contract above.
- **Actions:** `"NS"` / `"EW"` only, chosen simultaneously for
  `{"A": ..., "B": ...}`.
- `build_payoffs(state)` → `(payoff_A, payoff_B)`, two 2×2 NumPy arrays in
  `("NS", "EW")` order.
- `evaluate_profile(state, action_A, action_B)` → dict with deterministic
  one-step event counts and payoffs for one profile.
- `pure_nash(payoff_A, payoff_B, actions=("NS", "EW"), tol=1e-9)` → list of
  `(action_A, action_B)` pure equilibria; rejects `"RED"` and 3×3 matrices.
- `mixed_nash(payoff_A, payoff_B, actions=("NS", "EW"), tol=1e-9)` → dict with
  `type` (`"interior"`/`"pure"`/`"edge"`), `interior`, strategy dicts `A`/`B`,
  `p_A_NS`/`p_B_NS`, expected payoffs, supports, denominators, pure
  equilibria and a note; rejects `"RED"` and 3×3 matrices.
- `backward_induction(payoff_A, payoff_B, actions=("NS", "EW"), tol=1e-9,
  first_mover="A")` → dict with `outcome`, `actions`, `path`, `payoffs`,
  `best_responses` and the extensive-form `tree`; rejects `"RED"`/3×3.
  `backward_induction_from_state(state)` builds payoffs via `build_payoffs`.
- `Beliefs(initial_prob_ns=0.5, alpha=0.2)` → independent `A` (about B) and
  `B` (about A) beliefs over `{"NS", "EW"}`; `update(actions)`/`observe`
  updates both after simultaneous actions and returns valid distributions.
- `IntelligentAgent(intersection, alpha=0.2, initial_prob_ns=0.5, seed=None,
  epsilon=0.0)` → `choose(state)` returns `"NS"`/`"EW"` from state + own
  belief (simultaneous, no neighbour same-step action), `observe(...)` updates
  beliefs; `SimultaneousAgents` wraps an A/B pair with `choose(state)` →
  `{"A": ..., "B": ...}` and seeded `epsilon` exploration.
- `controller.choose(state)` → `{"A": "NS"|"EW", "B": "NS"|"EW"}`;
  `create_controller(name, seed=None)` supports `fixed_time`, `random`,
  `game_theory` and `learning`.
- `TrafficEnvironment(state, scenario=None, seed=None, *, arrival_rates=None,
  arrival_generator=None)` implements the two-action queue/road model;
  `PoissonArrivalGenerator(scenario=None, seed=None, *, rates=None)` and
  `sample_poisson_arrivals(rng, rates)` produce seeded arrivals for
  `A.NS`, `A.EW`, `B.NS`, `B.EW`.
- `env.step(actions)` → `(next_state, arrivals, info)`.

### Environment `info` contract

`info` is a dict containing at least:

- `network_exits`: int (or breakdown dict) — only vehicles exiting the network
  (`A.EW` service, `B.EW` service, `B.NS` service). Transfers and receipts are
  **not** exits.
- `transfers`: int — successful A→road transfers.
- `received`: int — road→B receipts.
- `blocked`: int — A NS vehicles blocked by road capacity (spillback); they
  remain in `A.NS`.
- `spillback_events`: int (0/1 per step; steps with `blocked > 0`).
- `coordination_events`: int (0/1 per step; actual successful NS progression
  only).
- `coordination_reward`: int (0 or 4 per step).
- `overflow` / `unaccepted`: int (unaccepted arrivals when B queue is full).
- `arrivals`: nested dict of generated `A.NS`, `A.EW`, `B.NS`, `B.EW` counts;
  `arrivals_total`: total generated arrivals.
- `local_service`: `{"A_EW": ..., "B_NS": ..., "B_EW": ...}` exit breakdown.

- `experiments.run_experiments(steps=..., seeds=..., output_dir=...)` writes
  `baseline_results.csv`, `game_theory_results.csv` and
  `learning_results.csv` into `output_dir`.
- `metrics.generate_charts(data_dir, figures_dir)` writes the four charts.
- `metrics.compute_run_metrics(total_queues, step_infos, waiting_times=None)`
  computes one run's metrics from per-step queues and `info` dicts.

### Results CSV schema

Each CSV row represents one simulation run. Required columns:

```text
scenario, controller, seed, total_network_exits, avg_queue_length,
total_transfers, total_blocked, spillback_events, coordination_events
```

Optional numeric columns: `avg_waiting_time` (blank if not tracked),
`coordination_reward`, `total_received`, `total_overflow`, `steps`,
`avg_network_exits_per_step`.

- `baseline_results.csv`: fixed-time and random controllers
- `game_theory_results.csv`: game-theory controller(s)
- `learning_results.csv`: learning agent controller

### Metric definitions

- **Total network exits (throughput):** only vehicles that actually leave the
  network (A.EW service, B.EW service, B.NS service). A→road transfers and
  road→B receipts are **not** exits.
- **Average queue length:** mean total queue length per step across the four
  intersection queues (A.NS + A.EW + B.NS + B.EW); road occupancy is separate.
- **Average waiting time:** average individual vehicle waiting time **only if
  tracked** by the environment. If not tracked, it is reported as unavailable
  (`None`/blank, `n/a` in the summary table) and `average_waiting_time.png`
  clearly states it is not tracked rather than inventing values.
- **Successful A→B transfers:** vehicles moved from A.NS onto the connecting
  road.
- **Blocked vehicles:** A NS vehicles requested for transfer but blocked by
  road capacity (spillback); distinct from spillback events.
- **Spillback events:** number of steps with blocked vehicles > 0.
- **Coordination performance:** number of steps/rewards from actual successful
  NS progression; EW/EW coordination is always zero.
- **Composite performance score:** within each scenario, min-max normalized
  mean of network exits, transfers and coordination events (higher better) plus
  queue length, blocked vehicles and spillback events (lower better), and
  waiting time only when tracked/available.

## Outputs

- `results/data/baseline_results.csv`
- `results/data/game_theory_results.csv`
- `results/data/learning_results.csv`
- `results/figures/average_waiting_time.png`
- `results/figures/queue_length.png`
- `results/figures/throughput.png`
- `results/figures/performance_comparison.png`
- `docs/results_analysis.md` — performance analysis write-up
- `report/sections/seif.md` — draft of Seif's report sections

## Team workflow

Work happens on feature branches created from `develop` and merged through pull
requests; `main` is only updated for releases. Branch naming follows
`issue-<number>/<topic>` (for example `issue-1/normal_form`,
`issue-3/integration`).
