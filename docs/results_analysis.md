# Results Analysis

Owner: Seif

> **Status:** the analysis framework, metric definitions and game-theoretic
> baseline below are updated for the two-action design (issue #3). The
> simulation tables are marked `[pending]` because the environment, controllers,
> experiment runner and agent modules are still placeholders on `develop`. Once
> those teammate modules are merged, run `python main.py` (default: 500 steps,
> 20 seeds) and replace the bracketed placeholders with the numbers printed by
> the pipeline and saved in `results/data/`.

## 1. Game-theoretic baseline (updated shared example)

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

Constants: `GREEN_CAPACITY = 6`, `COORDINATION_BONUS = 4`,
`SPILLBACK_PENALTY = 2`.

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

- **Dominance / IESDS:** no action is strictly dominated for either player, so
  IESDS leaves both `"NS"` and `"EW"` for both A and B. (On the additional
  dominance test state in issue #2, A's `"NS"` is strictly dominated by
  `"EW"`, B's `"NS"` is strictly dominated by `"EW"`, and IESDS leaves
  `(EW, EW)`.)
- **Pure Nash equilibria:** `(NS, NS)` and `(EW, EW)`.
  - In `(NS, NS)`: B serves 2 NS and receives 2 from the road; A transfers 6
    to the road; actual NS progression gives coordination bonus 4, so A earns
    `6 + 4 = 10` and B earns `2 + 2 + 4 = 8`. Neither player can improve by
    switching to EW (A would get 4, B would get 5).
  - In `(NS, EW)`: B EW serves 5 and receives 0; the road still holds 2,
    leaving room for only 4 transfers, so A blocks 2 vehicles
    (`2 × 2 = 4` spillback cost) and earns `4 - 4 = 0`; B earns 5. A can
    deviate to EW and earn 4, so this is not an equilibrium.
  - In `(EW, EW)`: no NS progression and no coordination bonus; A earns 4 and
    B earns 5. Neither can improve by switching to NS (A would get 0, B would
    get 4).
- **Mixed Nash equilibrium:** `P(A plays NS) = 0.25` and
  `P(B plays NS) = 0.4` (making the opponent indifferent).
- **Sequential play:** if A moves first and B observes, B's best response is
  NS after A NS (8 vs 5) and EW after A EW (5 vs 4); A compares 10 vs 4 and
  chooses NS. Backward induction gives `(NS, NS)`.
- **State dependence:** equilibria and dominance are recalculated for each
  queue/road state. For example, when only EW queues are non-empty, `(EW, EW)`
  is the unique pure equilibrium; when only NS queues are non-empty,
  `(NS, NS)` is unique. The simulation must not hard-code the shared example.

## 2. Metric definitions (two-action physical model)

- **Total network exits (throughput):** only vehicles that actually leave the
  network — A.EW local service, B.EW local service, and B.NS local service.
  A→road transfers and road→B receipts are **not** exits and are counted
  separately.
- **Average queue length:** mean total queue length per step across the four
  intersection queues (`A.NS + A.EW + B.NS + B.EW`); connecting-road occupancy
  is separate.
- **Average waiting time:** average individual vehicle waiting time when
  tracked by the environment. If individual waiting times are not tracked, it
  is reported as **unavailable** (`None`/blank, `n/a` in summary, placeholder
  `average_waiting_time.png`) rather than fabricated.
- **Successful A→B transfers:** vehicles moved from `A.NS` onto the connecting
  road.
- **Blocked vehicles:** A NS vehicles requested for transfer but blocked by
  road capacity (spillback); blocked vehicles remain in `A.NS`.
- **Spillback events:** number of steps with blocked vehicles > 0; kept
  distinct from total blocked vehicles.
- **Coordination performance:** number of steps/rewards where actual
  successful NS progression earned the coordination bonus. EW/EW coordination
  is always zero; matching actions without NS progression does not count.
- **Composite performance score:** within each scenario, min-max normalize
  network exits, transfers and coordination events (higher is better) and
  average queue length, blocked vehicles and spillback events (lower is
  better); include average waiting time only when tracked/available for all
  controllers in the scenario. Average the normalized components and scale to
  0–100 (higher is better). The individual metrics remain primary evidence.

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

### 4.1 Total network exits (throughput)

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

### 4.3 Average waiting time

If the environment does not track individual vehicle waiting times, state
clearly: **"Average waiting time is unavailable because individual vehicle
waiting times are not tracked; no estimate is fabricated."** If tracked, fill
the table:

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

### 4.4 Successful A→B transfers

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

### 4.5 Blocked vehicles (spillback)

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

### 4.6 Spillback events (steps with blocked vehicles > 0)

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

### 4.7 Coordination events (actual NS progression)

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

### 4.8 Composite performance score (0–100)

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | [pending]  | [pending] | [pending] | [pending] |
| Heavy    | [pending]  | [pending] | [pending] | [pending] |
| Uneven   | [pending]  | [pending] | [pending] | [pending] |

### 4.9 Figures

- `results/figures/average_waiting_time.png` (placeholder "not tracked" chart
  if waiting times are unavailable)
- `results/figures/queue_length.png`
- `results/figures/throughput.png`
- `results/figures/performance_comparison.png`

## 5. Discussion

Complete this section after filling the tables above. Report what the results
show even if the game-theory controller does not win every scenario.

Guiding points:

1. **Baselines vs game-theoretic/learning control:** compare total network
   exits, average queue length, transfers, blocked vehicles, spillback events
   and coordination events across fixed-time, random, game-theory and learning
   controllers in all three scenarios.
2. **Scenario effects:** Light traffic is lightly loaded; Heavy stresses both
   directions; Uneven (NS 4.0 vs EW 1.0) stresses the upstream/downstream NS
   connection and can cause road spillback or B-queue backpressure. Check
   whether controllers adapt to the imbalance.
3. **Coordination vs local service:** the +4 coordination bonus rewards actual
   NS progression, while A also wants to clear A.EW and B wants to clear B.EW.
   Discuss how this tension appears in observed actions, transfers, blocked
   vehicles and coordination events.
4. **Spillback and backpressure:** explain how blocked A NS vehicles remain in
   `A.NS`, how full B NS queues prevent road discharge, and how that shows up
   in payoffs, blocked/spillback metrics and performance differences.
5. **Learning:** does the learning agent's belief update improve its
   performance over time or relative to the fixed game-theory controller?
6. **Equilibrium interpretation:** connect observed action frequencies to the
   pure equilibria `(NS, NS)` and `(EW, EW)` and to state-dependent equilibria.

## 6. Limitations

- The environment is a discrete-time aggregate queue model; individual cars
  are not tracked, so average waiting time is unavailable unless per-vehicle
  waiting times are added.
- `build_payoffs` evaluates a deterministic one-step outcome from the current
  state without random external arrivals; it is a myopic game, not a full
  dynamic stochastic game.
- Capacities are fixed (`GREEN_CAPACITY = 6`); no yellow/clearance intervals,
  turning movements, B→A traffic or other connections are modelled.
- Results depend on the 20 sampled seeds; confidence intervals would require
  more seeds.
