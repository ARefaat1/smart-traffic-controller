# Report Sections — Seif (Member 3, Technical Lead)

Draft sections for the final report: **System Design**, **Pure Nash
Equilibrium**, and **Performance Analysis**.

> Simulation-result tables are marked `[pending]` until the teammate modules
> (environment, controllers, experiment runner, agents) are merged. Run
> `python main.py` and use the printed summary table / CSV files to fill them.

## 1. System Design

### 1.1 Overview

The project models a smart traffic control system with two neighbouring
intersections, **A** (upstream) and **B** (downstream), each controlled by an
intelligent agent. At every discrete time step, each agent observes the current
queue state, chooses a signal phase, and receives a payoff based on the cars
cleared and on coordination with its neighbour. The system is implemented as a
Python multi-agent simulation with modular components for the environment,
game-theoretic analysis, agents, controllers, experiments and metrics.

The design separates concerns so that each team member owns an independent
module while sharing fixed interfaces:

| Layer | Module(s) | Responsibility |
|-------|-----------|----------------|
| Environment | `traffic/environment/environment.py`, `traffic_generator.py` | Queue dynamics and seeded Poisson arrivals |
| Game theory | `traffic/game_theory/*.py` | Normal form, dominance, IESDS, best response, pure and mixed Nash, sequential play |
| Agents | `traffic/agents/*.py` | Belief updates, learning agent and extensive-form reasoning |
| Simulation | `traffic/simulation/controllers.py`, `experiments.py`, `metrics.py` | Baseline and game-theoretic controllers, experiment runner, metrics and charts |
| Entry point | `main.py` | One-command orchestration of analysis, experiments, metrics and charts |

### 1.2 State, actions and queue dynamics

A **state** is the current queue lengths at both intersections:

```text
{"A": {"NS": 6, "EW": 4}, "B": {"NS": 3, "EW": 5}}
```

Each agent has three actions: **NS green** (`"NS"`), **EW green** (`"EW"`),
and **All red** (`"RED"`).

Each of the four queues (NS and EW at A and B) is updated once per time step:

```text
Q_{t+1} = max(0, Q_t + A_t - C_t)
```

where `Q_t` is the current queue, `A_t` is the number of newly arriving cars
(Poisson), and `C_t` is the clearing capacity: `6` cars for the green
direction and `0` for a red direction. The number of cars actually cleared is
`min(Q_t + A_t, C_t)`, preventing an almost empty queue from being
over-counted. For example, `Q = 10`, `A = 3`, `C = 6` gives
`max(0, 10 + 3 - 6) = 7`.

Arrivals are generated for three scenarios:

| Scenario | NS mean arrivals | EW mean arrivals |
|----------|------------------|------------------|
| Light    | 1.0 | 1.0 |
| Heavy    | 2.5 | 2.5 |
| Uneven   | 4.0 | 1.0 |

The traffic generator is seeded so that the same seed reproduces the same run.

### 1.3 Payoff structure

Each agent's payoff is the number of cars it can clear from its current queue,
`min(Q_t, 6)`, plus a coordination bonus of `4` if both agents choose the same
green direction (a "green wave"). Agents choose before seeing new arrivals.
All red always pays `-2`, so it is strictly dominated for both agents. The
resulting normal-form game is a 3×3 payoff matrix for each state; the shared
example matrix is analysed in Section 2.

### 1.4 Agreed interfaces

- `build_payoffs(state)` returns two 3×3 NumPy arrays, one for A and one for B,
  with rows corresponding to A's action and columns to B's action in
  `("NS", "EW", "RED")` order.
- `pure_nash(payoff_A, payoff_B, actions=ACTIONS, tol=1e-9)` returns all pure
  Nash equilibria as `(action_A, action_B)` tuples.
- `controller.choose(state)` returns one action for each intersection.
- `env.step(actions)` applies the queue update and returns the new state,
  arrivals, and cars cleared.
- `experiments.run_experiments(steps=..., seeds=..., output_dir=...)` writes
  `baseline_results.csv`, `game_theory_results.csv`, and
  `learning_results.csv`.
- `metrics.generate_charts(data_dir, figures_dir)` produces the four result
  charts.

The results CSV schema is:

```text
scenario, controller, seed, avg_waiting_time, avg_queue_length, total_cars_cleared
```

### 1.5 Experiment design and reproducibility

Experiments compare fixed-time and random baselines against game-theoretic and
learning controllers across the Light, Heavy, and Uneven scenarios, using 20
seeds and 500 steps per run by default. `main.py` runs the shared-example game
theory analysis, invokes the experiment runner, validates the CSV files,
aggregates results across seeds, and generates four figures:
`average_waiting_time.png`, `queue_length.png`, `throughput.png`, and
`performance_comparison.png`.

The repository follows a Git flow workflow: feature branches are created from
`develop` and integrated through pull requests, while `main` is kept stable
for releases. Automated tests cover the normal form, pure Nash equilibrium,
metrics/charts, and the end-to-end entry point.

## 2. Pure Nash Equilibrium

### 2.1 Definition

For a two-player normal-form game with action sets `S_A` and `S_B` and payoff
functions `u_A`, `u_B`, a pure strategy profile `(a*, b*)` is a **pure Nash
equilibrium** if neither player can obtain a strictly higher payoff by
unilaterally changing strategy:

```text
u_A(a*, b*) >= u_A(a, b*)   for all a in S_A
u_B(a*, b*) >= u_B(a*, b)   for all b in S_B
```

Equivalently, `a*` is a best response to `b*` and `b*` is a best response to
`a*`.

### 2.2 Computation

`traffic/game_theory/pure_nash.py` checks every action profile `(i, j)` in the
payoff matrices. For each profile it computes:

- A's best payoff against B's current action: `max_k payoff_A[k, j]`.
- B's best payoff against A's current action: `max_l payoff_B[i, l]`.

The profile is a pure Nash equilibrium if `payoff_A[i, j]` is within tolerance
`1e-9` of A's best payoff and `payoff_B[i, j]` is within tolerance of B's best
payoff. With `n` actions the naive check is `O(n^3)` (for `n = 3`, 27 simple
comparisons). The function validates matrix shapes, finiteness, unique action
labels and non-negative tolerance, supports arbitrary action labels, and
returns an empty list when no pure equilibrium exists. A helper
`is_pure_nash(...)` checks a single profile, and `find_pure_nash` is provided
as an alias.

### 2.3 Shared example

For the state `{"A": {"NS": 6, "EW": 4}, "B": {"NS": 3, "EW": 5}}`, the payoff
matrices are:

| A \ B    | NS       | EW      | All red  |
|----------|----------|---------|----------|
| NS       | 10, 7    | 6, 5    | 6, −2    |
| EW       | 4, 3     | 8, 9    | 4, −2    |
| All red  | −2, 3    | −2, 5   | −2, −2   |

Checking the candidate profiles:

| Profile | A payoff | A best deviation | B payoff | B best deviation | Pure Nash? |
|---------|----------|------------------|----------|------------------|------------|
| (NS, NS) | 10 | EW → 4, RED → −2 | 7 | EW → 5, RED → −2 | Yes |
| (EW, EW) | 8 | NS → 6, RED → −2 | 9 | NS → 7, RED → −2 | Yes |
| (NS, EW) | 6 | EW → 8 | 5 | EW → 9 | No (A deviates) |
| (EW, NS) | 4 | NS → 10 | 3 | EW → 9 | No (B deviates) |

Profiles involving All red are not equilibria because All red is strictly
dominated (payoff −2 against every opponent action). Therefore the pure Nash
equilibria are **(NS, NS)** and **(EW, EW)**, matching the project plan.

### 2.4 State dependence

The equilibrium depends on the current queue lengths and is recalculated for
every state rather than hard-coded. For example:

- `{"A": {"NS": 0, "EW": 6}, "B": {"NS": 0, "EW": 6}}` has the unique pure
  equilibrium `(EW, EW)`.
- `{"A": {"NS": 6, "EW": 0}, "B": {"NS": 6, "EW": 0}}` has the unique pure
  equilibrium `(NS, NS)`.

This motivates using the equilibrium finder inside the game-theoretic
controller at every time step rather than replaying the shared-example
solution.

### 2.5 Implementation and verification

The implementation is in `traffic/game_theory/pure_nash.py`, with the aligned
3×3 normal-form builder in `traffic/game_theory/normal_form.py`. Unit tests in
`tests/test_pure_nash.py` verify the shared-example matrices, dominance of All
red, both pure equilibria, state-dependent equilibria, games without a pure
equilibrium, custom action labels, tolerance handling and input validation.

## 3. Performance Analysis

### 3.1 Metrics

For a run of `T` steps with total queue length `L_t` across all four queues at
step `t` and total cars cleared `C_t` at step `t`:

- **Average waiting time** = `sum_t L_t / sum_t C_t` — average vehicle-steps
  waited per cleared car (lower is better).
- **Average queue length** = `(1/T) * sum_t L_t` — mean total queue length
  per step (lower is better).
- **Cars cleared (throughput)** = `sum_t C_t` — total cars cleared over the
  run (higher is better).
- **Composite performance score** — within each scenario, min-max normalize
  waiting time (reversed), queue length (reversed), and cars cleared, then
  average and scale to 0–100 (higher is better). This is a summary aid; the
  individual metrics remain primary.

### 3.2 Experimental setup

| Item | Value |
|------|-------|
| Scenarios | Light (NS 1.0, EW 1.0), Heavy (NS 2.5, EW 2.5), Uneven (NS 4.0, EW 1.0) |
| Steps per run | 500 |
| Seeds | 20 |
| Controllers | Fixed-time, random, game-theory, learning agent |
| Outputs | 3 result CSV files and 4 charts |

### 3.3 Results

**Average waiting time** (lower is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

**Average queue length** (lower is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

**Cars cleared** (higher is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

**Composite performance score** (0–100, higher is better):

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

Figures: `results/figures/average_waiting_time.png`,
`queue_length.png`, `throughput.png`, and `performance_comparison.png`.

### 3.4 Discussion

[To be completed after simulation results are available.]

The discussion should compare the controllers within each scenario, explain
why the game-theory controller wins or loses relative to fixed-time, random
and learning controllers, and report results honestly even where the
game-theory controller does not win every scenario. Points to cover:

- Whether game-theoretic control lowers waiting time and queue length or
  raises throughput relative to the baselines.
- Scenario effects: Light traffic is lightly loaded, while Heavy and Uneven
  stress coordination and queue build-up; check adaptation to the NS/EW
  imbalance in Uneven.
- Tension between the +4 green-wave coordination bonus and each intersection's
  incentive to clear its own longest queue, and how state-dependent
  equilibria affect dynamic performance.
- Whether belief learning improves over time and how it compares with the
  static game-theoretic controller.
- Connection between observed action frequencies and the pure/mixed
  equilibria of the game.

### 3.5 Limitations

- The environment is an aggregate discrete-time queue model; individual cars
  are not tracked, so waiting time is approximated by vehicle-steps divided by
  cars cleared.
- Agents choose before seeing new arrivals, so payoffs use `min(Q_t, 6)` and
  the game is myopic rather than a full dynamic game.
- Capacities are fixed at 6 cars per green step; no yellow intervals, turning
  movements or spillback are modelled.
- Results are averaged over 20 seeds; more seeds would tighten confidence
  intervals.
