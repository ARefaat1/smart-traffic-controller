# Report Sections — Seif (Member 3, Technical Lead)

Sections for the final report: **System Design**, **Pure Nash Equilibrium**,
and **Performance Analysis**, updated for the two-action design (issue #3).
Simulation results were produced by `python main.py --steps 500 --seeds 20`
with the implemented environment and controllers.

## 1. System Design

### 1.1 Overview

The project models a smart traffic control system with two neighbouring
intersections, **A (upstream)** and **B (downstream)**, each controlled by an
independent intelligent agent. At every discrete time step, both agents observe
the current state and choose their signal **simultaneously** from two actions:
`"NS"` (North-South green, East-West red) and `"EW"` (East-West green,
North-South red). There is no `"RED"` action. Each agent receives a payoff based
on local service, successful NS progression along the A→B connection,
coordination and spillback.

The system is a Python multi-agent simulation with modular components for the
environment, game-theoretic analysis, agents, controllers, experiments and
metrics:

| Layer | Module(s) | Responsibility |
|-------|-----------|----------------|
| Environment | `traffic/environment/environment.py`, `traffic_generator.py` | Queue/road dynamics, spillback/backpressure and seeded Poisson arrivals |
| Game theory | `traffic/game_theory/*.py` | Normal form (2×2), dominance, IESDS, best response, pure and mixed Nash, sequential play |
| Agents | `traffic/agents/*.py` | Belief updates, learning agent and extensive-form reasoning |
| Simulation | `traffic/simulation/controllers.py`, `experiments.py`, `metrics.py` | Fixed-time/random baselines, game-theoretic/learning controllers, experiment runner, metrics and charts |
| Entry point | `main.py` | One-command orchestration of analysis, experiments, metrics and charts |

### 1.2 State, actions and physical model

The agreed state contract is:

```python
state = {
    "A": {"NS": int, "EW": int},
    "B": {"NS": int, "EW": int},
    "road_occupancy": int,     # vehicles currently on the A->B connecting road
    "road_capacity": int,      # maximum occupancy of the connecting road
    "B_queue_capacity": int,   # maximum occupancy of B's NS receiving queue
}
```

All queues and capacities are non-negative integers, `road_occupancy <=
road_capacity`, and `B.NS <= B_queue_capacity`.

The physical model includes the four intersection queues `A.NS`, `A.EW`,
`B.NS`, `B.EW`, a limited-capacity connecting road A→B along NS, and separate
B NS receiving-queue capacity. External arrivals are Poisson with scenario
means applied by direction at both intersections:

| Scenario | NS mean arrivals | EW mean arrivals |
|----------|------------------|------------------|
| Light    | 1.0 | 1.0 |
| Heavy    | 2.5 | 2.5 |
| Uneven   | 4.0 | 1.0 |

Each step follows a fixed traffic-bookkeeping order (not sequential
decision-making):

1. Generate external arrivals.
2. Add arrivals to queues, respecting `B_queue_capacity` and recording overflow
   as unaccepted rather than silently dropping vehicles.
3. Process B's service: if B chooses NS, serve `min(B.NS, 6)` and then receive
   up to `min(road_occupancy, 6, free space in B.NS)` from the road; if B
   chooses EW, serve `min(B.EW, 6)` and receive nothing.
4. Apply A's action: if A chooses NS, request `min(A.NS, 6)` and transfer up to
   available road space; blocked requested vehicles remain in `A.NS`
   (spillback). If A chooses EW, serve `min(A.EW, 6)` and transfer no NS
   vehicles.
5. Update queues and `road_occupancy`, enforcing non-negativity and capacity
   limits. Vehicle conservation holds:
   `initial queues + road occupancy + arrivals = next queues + road occupancy +
   network exits + unaccepted overflow`.

Coordination is rewarded only for actual successful NS progression along the
A→B connection (`transferred > 0` or `received > 0` when both choose NS).
EW/EW never receives coordination.

### 1.3 Payoff structure

Constants: `GREEN_CAPACITY = 6`, `COORDINATION_BONUS = 4`,
`SPILLBACK_PENALTY = 2`. For each simultaneous action profile `(a_A, a_B)`:

- `served_B_NS`, `served_B_EW`, `received_B`, `served_A_EW`, `transferred_A`
  and `blocked_A` are computed deterministically from the current state as
  above.
- `coordination = 4` if `a_A == a_B == "NS"` and actual NS progression occurs,
  else `0`.
- `payoff_A = served_A_EW + transferred_A + coordination - 2 * blocked_A`
- `payoff_B = served_B_NS + served_B_EW + received_B + coordination`

This distinguishes vehicles served locally, transferred A→road, received
road→B, exiting the network, and blocked by capacity, without double-counting
transfers or receipts as exits. `build_payoffs(state)` returns two 2×2 NumPy
arrays over actions `("NS", "EW")`.

### 1.4 Agreed interfaces

- `build_payoffs(state)` → `(payoff_A, payoff_B)`, two 2×2 arrays.
- `evaluate_profile(state, action_A, action_B)` → deterministic one-step
  outcome dict (event counts and payoffs) for one action profile.
- `pure_nash(payoff_A, payoff_B, actions=("NS", "EW"), tol=1e-9)` → all pure
  Nash equilibria as `(action_A, action_B)` tuples; rejects `"RED"`/3×3 input.
- `controller.choose(state)` → `{"A": "NS"|"EW", "B": "NS"|"EW"}`.
- `env.step(actions)` → `(next_state, arrivals, info)` where `info` contains
  `network_exits`, `transfers`, `received`, `blocked`, `spillback_events`,
  `coordination_events`, `coordination_reward`, and `overflow`.
- `experiments.run_experiments(steps=..., seeds=..., output_dir=...)` writes
  `baseline_results.csv`, `game_theory_results.csv`, and
  `learning_results.csv`.
- `metrics.compute_run_metrics(total_queues, step_infos, waiting_times=None)`
  and `metrics.generate_charts(data_dir, figures_dir)`.

Required results CSV columns:

```text
scenario, controller, seed, total_network_exits, avg_queue_length,
total_transfers, total_blocked, spillback_events, coordination_events
```

Optional columns include `avg_waiting_time` (blank when not tracked),
`coordination_reward`, `total_received`, `total_overflow`, `steps`.

### 1.5 Experiment design and reproducibility

Experiments compare fixed-time and random baselines against game-theoretic and
learning controllers across the Light, Heavy, and Uneven scenarios, using 20
fixed seeds and 500 steps per run by default. `main.py` runs the updated
shared-example analysis, invokes the experiment runner, validates the three CSV
files, prints an aggregated summary table, and generates four figures:
`average_waiting_time.png`, `queue_length.png`, `throughput.png`, and
`performance_comparison.png`.

The repository follows a Git flow workflow: feature branches are created from
`develop` and integrated through pull requests, while `main` is kept stable for
releases. Automated tests cover the 2×2 normal form, pure Nash equilibrium,
metrics/charts, environment dynamics and end-to-end integration (including
conservation, capacity, spillback, coordination and seeded reproducibility
with the real `TrafficEnvironment`).

## 2. Pure Nash Equilibrium

### 2.1 Definition

For a two-player normal-form game with action sets `S_A = S_B = {"NS", "EW"}`
and payoff functions `u_A`, `u_B`, a pure profile `(a*, b*)` is a **pure Nash
equilibrium** if neither player can obtain a strictly higher payoff by
unilaterally changing strategy:

```text
u_A(a*, b*) >= u_A(a, b*)   for all a in S_A
u_B(a*, b*) >= u_B(a*, b)   for all b in S_B
```

Both agents choose simultaneously; the pure Nash equilibrium is the stable
strategy combination for this simultaneous normal-form game.

### 2.2 Computation

`traffic/game_theory/pure_nash.py` checks all four action profiles of the two
2×2 payoff matrices. For each profile `(i, j)` it computes:

- A's best payoff against B's current action: `max_k payoff_A[k, j]`.
- B's best payoff against A's current action: `max_l payoff_B[i, l]`.

The profile is a pure Nash equilibrium if `payoff_A[i, j]` is within tolerance
`1e-9` of A's best payoff and `payoff_B[i, j]` is within tolerance of B's best
payoff. The function validates that the matrices are finite 2×2 arrays and that
actions are exactly `("NS", "EW")` — `"RED"` and 3×3 matrices are rejected. It
returns all pure equilibria (empty list if none exist), supports checking a
single profile with `is_pure_nash(...)`, and computes dynamically for each state
rather than hard-coding the shared example.

### 2.3 Shared example (updated two-action design)

State:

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

Profile verification:

| Profile | A payoff | A best deviation | B payoff | B best deviation | Pure Nash? |
|---------|----------|------------------|----------|------------------|------------|
| (NS, NS) | 10 | EW → 4 | 8 | EW → 5 | Yes |
| (NS, EW) | 0 | EW → 4 | 5 | NS → 8 | No (A deviates) |
| (EW, NS) | 4 | NS → 10 | 4 | EW → 5 | No (both deviate) |
| (EW, EW) | 4 | NS → 0 | 5 | NS → 4 | Yes |

Key payoff checks:

- `(NS, NS)`: B serves 2 NS and receives 2 from the road; A transfers 6 to the
  road; actual NS progression gives coordination bonus 4, so A earns
  `6 + 4 = 10` and B earns `2 + 2 + 4 = 8`.
- `(NS, EW)`: B EW serves 5 and receives 0; the road still holds 2, leaving
  room for only 4 transfers; A blocks 2 vehicles (spillback cost `2 × 2 = 4`),
  so A earns `4 - 4 = 0` and B earns 5.
- `(EW, EW)`: no NS progression and no coordination bonus, so A earns 4 and B
  earns 5.

Therefore the pure Nash equilibria are **(NS, NS)** and **(EW, EW)**. On this
shared example no action is strictly dominated; the mixed equilibrium has
`P(A plays NS) = 0.25`, `P(B plays NS) = 0.4`; and sequential play with A first
gives `(NS, NS)`.

### 2.4 State dependence

The equilibrium depends on the current state and is recalculated every time:

- When only EW queues are non-empty, `(EW, EW)` is the unique pure equilibrium.
- When only NS queues are non-empty, `(NS, NS)` is the unique pure equilibrium.
- On the additional dominance test state from issue #2
  (`A = {"NS": 0, "EW": 5}`, `B = {"NS": 2, "EW": 5}`, `road_occupancy = 0`,
  `road_capacity = 4`, `B_queue_capacity = 4`), payoffs are
  `A = [[0, 0], [5, 5]]`, `B = [[2, 5], [2, 5]]`, so A's NS is strictly
  dominated by EW, B's NS is strictly dominated by EW, and IESDS leaves
  `(EW, EW)`.

This motivates computing equilibria dynamically inside the controller at each
step instead of replaying the shared-example solution.

### 2.5 Implementation and verification

The implementation is in `traffic/game_theory/pure_nash.py`, with the aligned
two-action payoff builder and profile evaluator in
`traffic/game_theory/normal_form.py`. Tests in `tests/test_pure_nash.py` verify
the shared-example matrices and profile outcomes, coordination only on actual
NS progression (never EW/EW), spillback/backpressure cases, the dominance state
matrices, both pure equilibria, state-dependent equilibria, a game with no pure
equilibrium, tolerance handling, validation, and rejection of `"RED"`/3×3
inputs.

## 3. Performance Analysis

### 3.1 Metrics

- **Total network exits (throughput):** vehicles that actually leave the
  network — A.EW service, B.EW service and B.NS service. Transfers A→road and
  receipts road→B are excluded.
- **Average queue length:** mean total queue length per step across the four
  intersection queues; road occupancy is separate.
- **Average waiting time:** average individual vehicle waiting time when
  tracked. If not tracked, it is reported as unavailable (blank/`n/a`,
  placeholder chart) rather than fabricated.
- **Successful A→B transfers:** vehicles moved from `A.NS` onto the connecting
  road.
- **Blocked vehicles:** A NS vehicles requested for transfer but blocked by
  road capacity (spillback); blocked vehicles remain in `A.NS`.
- **Spillback events:** number of steps with blocked vehicles > 0, distinct
  from total blocked vehicles.
- **Coordination performance:** number of steps/rewards with actual successful
  NS progression; EW/EW coordination is always zero.
- **Composite performance score:** within each scenario, min-max normalized
  mean of network exits, transfers and coordination events (higher better)
  plus queue length, blocked vehicles and spillback events (lower better), and
  waiting time only when tracked/available; scaled to 0–100.

### 3.2 Experimental setup

| Item | Value |
|------|-------|
| Scenarios | Light (NS 1.0, EW 1.0), Heavy (NS 2.5, EW 2.5), Uneven (NS 4.0, EW 1.0) |
| Steps per run | 500 |
| Seeds | 20 |
| Controllers | Fixed-time, random, game-theory, learning agent |
| Outputs | 3 result CSV files and 4 charts |

### 3.3 Results

All values are means over 20 seeds (500 steps each), produced by
`python main.py --steps 500 --seeds 20` with the real `TrafficEnvironment`.

**Total network exits** (higher is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 1871.4     | 1865.5 | 1977.5      | 1979.2   |
| Heavy    | 3930.7     | 3802.2 | 3802.7      | 3810.4   |
| Uneven   | 2491.9     | 2390.4 | 3280.4      | 3305.6   |

**Average queue length** (lower is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 7.62       | 6.31   | 6.39        | 5.39     |
| Heavy    | 24.26      | 164.66 | 365.44      | 324.43   |
| Uneven   | 261.62     | 515.18 | 213.19      | 175.18   |

**Average waiting time:** unavailable (`n/a`) because individual vehicle
waiting times are not tracked; no estimate is fabricated.

**Successful A→B transfers** (higher is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 497.1      | 499.7  | 501.8       | 501.8    |
| Heavy    | 1237.2     | 994.9  | 1249.1      | 1249.2   |
| Uneven   | 1490.8     | 1000.2 | 2002.2      | 2001.8   |

**Blocked vehicles** (lower is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 0.0        | 63.4   | 0.0         | 0.0      |
| Heavy    | 0.0        | 499.2  | 0.1         | 5.5      |
| Uneven   | 0.0        | 503.2  | 0.0         | 0.8      |

**Spillback events** (lower is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 0.0        | 21.4   | 0.0         | 0.0      |
| Heavy    | 0.0        | 83.5   | 0.1         | 3.1      |
| Uneven   | 0.0        | 83.9   | 0.0         | 0.4      |

**Coordination events** (higher is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 231.1      | 118.8  | 342.6       | 302.2    |
| Heavy    | 249.8      | 124.8  | 281.1       | 209.8    |
| Uneven   | 250.0      | 124.8  | 411.7       | 382.6    |

**Composite performance score** (0–100, higher is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 42.56      | 19.01  | 92.31       | 97.00    |
| Heavy    | 95.88      | 9.81   | 66.70       | 61.33    |
| Uneven   | 63.04      | 0.00   | 97.68       | 98.20    |

Figures: `results/figures/average_waiting_time.png` (labelled unavailable),
`queue_length.png`, `throughput.png`, and `performance_comparison.png`.

### 3.4 Discussion

- **Light and Uneven:** game-theoretic and learning control outperform both
  baselines. On Light they reach 1977.5/1979.2 exits versus 1871.4/1865.5,
  lower queues (6.39/5.39 vs 7.62/6.31) and much higher coordination
  (342.6/302.2 vs 231.1/118.8) with zero spillback. On Uneven they roughly
  halve the average queue relative to fixed-time (213.19/175.18 vs 261.62) and
  raise exits by about 32% (3280.4/3305.6 vs 2491.9).
- **Heavy:** fixed-time wins because the myopic game-theoretic controller
  repeatedly selects `(NS, NS)`, which starves EW queues and raises the average
  queue to 365.44 versus 24.26 for fixed-time (composite score 95.88). Learning
  reduces the queue to 324.43 but still trails fixed-time.
- **Random baseline:** uncoordinated actions fill the connecting road and
  trigger substantial spillback (about 500 blocked vehicles and 83–84
  spillback steps on Heavy and Uneven), giving the worst scores on those
  scenarios.
- **Learning:** the belief-based controller is competitive with static game
  theory, with lower average queues on Heavy and Uneven and slightly higher
  Uneven exits, though it incurs a few spillback events and slightly lower
  coordination on Light and Heavy.
- **Coordination and equilibria:** coordination rewards only actual NS
  progression (EW/EW never counts). Realized action frequencies need not match
  the static shared-example mixed equilibrium because payoffs are
  state-dependent and arrivals/capacities vary over time. Average waiting time
  remains unavailable because individual waiting times are not tracked.

### 3.5 Limitations

- The environment is an aggregate discrete-time queue model; individual cars
  are not tracked, so average waiting time is unavailable unless per-vehicle
  waiting times are added.
- `build_payoffs` evaluates a deterministic one-step outcome from the current
  state without random external arrivals; it is a myopic game, not a full
  dynamic stochastic game.
- Capacities are fixed (`GREEN_CAPACITY = 6`); no yellow/clearance intervals,
  turning movements, B→A traffic or other connections are modelled.
- Results are averaged over 20 seeds; more seeds would tighten confidence
  intervals.
