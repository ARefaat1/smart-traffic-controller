# Results Analysis

Owner: Seif

> **Status:** the analysis framework, metric definitions and game-theoretic
> baseline below are complete. The simulation tables are marked `[pending]`
> because the environment, controllers, experiment runner and agent modules
> are still placeholders on `develop`. Once those teammate modules are merged,
> run `python main.py` (default: 500 steps, 20 seeds) and replace the
> bracketed placeholders with the numbers printed by the pipeline and saved in
> `results/data/`.

## 1. Game-theoretic baseline (shared example)

State: `{"A": {"NS": 6, "EW": 4}, "B": {"NS": 3, "EW": 5}}`.

| A \ B    | NS       | EW      | All red  |
|----------|----------|---------|----------|
| NS       | 10, 7    | 6, 5    | 6, −2    |
| EW       | 4, 3     | 8, 9    | 4, −2    |
| All red  | −2, 3    | −2, 5   | −2, −2   |

- **Dominance / IESDS:** All red pays −2 against every opponent action and is
  strictly dominated for both agents by either NS or EW, so iterated
  elimination removes All red.
- **Pure Nash equilibria:** `(NS, NS)` and `(EW, EW)`. In `(NS, NS)`, A earns
  10 and B earns 7; deviating to EW would give A 4 and B 5, and RED pays −2.
  In `(EW, EW)`, A earns 8 and B earns 9; deviating to NS would give A 6 and
  B 7, and RED pays −2. No other profile is stable.
- **Mixed Nash equilibrium:** A plays NS with probability 0.75 and B plays NS
  with probability 0.25 (the probabilities that make the opponent indifferent
  between NS and EW).
- **Sequential play:** if A moves first and B observes, backward induction
  gives `(NS, NS)`.
- **State dependence:** the equilibrium is recalculated for each queue state.
  For example, when only EW has queued cars at both intersections, `(EW, EW)`
  is the unique pure equilibrium; when only NS has queued cars, `(NS, NS)` is
  unique. The simulation must therefore not hard-code the shared-example
  equilibria.

## 2. Metric definitions

For each run (one controller, scenario and seed) over `T` steps:

- **Average waiting time** = `sum_t (total queue length at step t) / total cars cleared`.
  This is the average number of vehicle-steps waited per cleared car (lower is
  better). It is computed from the four queues (A-NS, A-EW, B-NS, B-EW) after
  each queue update.
- **Average queue length** = `(1/T) * sum_t (total queue length at step t)`
  across all four queues (lower is better).
- **Cars cleared (throughput)** = total cars cleared over the run (higher is
  better).
- **Composite performance score** = within each scenario, min-max normalize
  waiting time (reversed), queue length (reversed) and cars cleared, average
  the three normalized values, and scale to 0–100 (higher is better). This is
  only a summary aid; the individual metrics remain the primary evidence.

Results are averaged over 20 random seeds; charts show the mean with error
bars for the standard deviation across seeds.

## 3. Experimental setup

| Item | Value |
|------|-------|
| Scenarios | Light (NS 1.0, EW 1.0), Heavy (NS 2.5, EW 2.5), Uneven (NS 4.0, EW 1.0) |
| Steps per run | 500 |
| Seeds | 20 |
| Controllers | Fixed-time, random, game-theory, learning agent |
| Result files | `results/data/baseline_results.csv`, `game_theory_results.csv`, `learning_results.csv` |
| Figures | `average_waiting_time.png`, `queue_length.png`, `throughput.png`, `performance_comparison.png` |

## 4. Simulation results

### 4.1 Average waiting time

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

### 4.2 Average queue length

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

### 4.3 Cars cleared (throughput)

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

### 4.4 Composite performance score (0–100)

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

### 4.5 Figures

- `results/figures/average_waiting_time.png`
- `results/figures/queue_length.png`
- `results/figures/throughput.png`
- `results/figures/performance_comparison.png`

## 5. Discussion

Complete this section after filling the tables above. Report what the results
show even if the game-theory controller does not win every scenario.

Guiding points:

1. **Baselines vs game-theoretic control:** does the game-theory controller
   reduce waiting time and queue length or increase cars cleared relative to
   fixed-time and random control? Note any scenario where it does not.
2. **Scenario effects:** Light traffic is close to capacity (arrivals 1.0 vs
   capacity 6), so differences may be small; Heavy (2.5 per direction) and
   Uneven (4.0 NS vs 1.0 EW) stress coordination and queue build-up. Check
   whether the controller adapts to the imbalance in the Uneven scenario.
3. **Coordination vs myopic best response:** the +4 green-wave bonus rewards
   matching the neighbour's direction, while each intersection also wants to
   clear its own longest queue. Discuss any mismatch between the static
   equilibrium and dynamic performance.
4. **Learning:** does the learning agent's belief update improve its
   performance over time or relative to the fixed game-theory controller?
5. **Equilibrium interpretation:** connect observed action frequencies to the
   pure equilibria of the shared example and to state-dependent equilibria.

## 6. Limitations

- The environment is a discrete-time, aggregate queue model; individual cars
  are not tracked, so waiting time is approximated by vehicle-steps divided by
  cars cleared.
- Payoffs use the current queue `min(Q_t, 6)` because agents choose before
  seeing new arrivals; this is a one-step myopic game, not a full dynamic
  game.
- Capacities are fixed at 6 cars per green step; no yellow/clearance intervals
  or turning movements are modelled.
- Results depend on the 20 sampled seeds; confidence intervals would require
  more seeds.
