# Results Analysis

Owner: Seif

> **Status:** the analysis framework, metric definitions and game-theoretic
> baseline are updated for the two-action design (issue #3). The controller
> and experiment modules (issue #4) are implemented, so `python main.py`
> (default: 500 steps, 20 seeds) now runs end-to-end. The tables in Section 4
> were produced with the built-in reference environment fallback while the
> environment/generator/agent modules owned by Refaat and Kareem remain
> placeholders on `develop`; regenerate the results after those modules are
> merged. Average waiting time remains unavailable because individual vehicle
> waiting times are not tracked.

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
| Light    | 1871.4     | 1865.5 | 1977.5      | 1979.2   |
| Heavy    | 3930.7     | 3802.2 | 3802.7      | 3810.4   |
| Uneven   | 2491.9     | 2390.4 | 3280.4      | 3305.6   |

### 4.2 Average queue length

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 7.62       | 6.31   | 6.39        | 5.39     |
| Heavy    | 24.26      | 164.66 | 365.44      | 324.43   |
| Uneven   | 261.62     | 515.18 | 213.19      | 175.18   |

### 4.3 Average waiting time

Average waiting time is unavailable because individual vehicle waiting times
are not tracked; no estimate is fabricated. The CSV column is blank and the
`average_waiting_time.png` chart is labelled accordingly.

### 4.4 Successful A→B transfers

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 497.1      | 499.7  | 501.8       | 501.8    |
| Heavy    | 1237.2     | 994.9  | 1249.1      | 1249.2   |
| Uneven   | 1490.8     | 1000.2 | 2002.2      | 2001.8   |

### 4.5 Blocked vehicles (spillback)

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 0.0        | 63.4   | 0.0         | 0.0      |
| Heavy    | 0.0        | 499.2  | 0.1         | 5.5      |
| Uneven   | 0.0        | 503.2  | 0.0         | 0.8      |

### 4.6 Spillback events (steps with blocked vehicles > 0)

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 0.0        | 21.4   | 0.0         | 0.0      |
| Heavy    | 0.0        | 83.5   | 0.1         | 3.1      |
| Uneven   | 0.0        | 83.9   | 0.0         | 0.4      |

### 4.7 Coordination events (actual NS progression)

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 231.1      | 118.8  | 342.6       | 302.2    |
| Heavy    | 249.8      | 124.8  | 281.1       | 209.8    |
| Uneven   | 250.0      | 124.8  | 411.7       | 382.6    |

### 4.8 Composite performance score (0–100)

| Scenario | Fixed-time | Random | Game theory | Learning |
|----------|------------|--------|-------------|----------|
| Light    | 42.56      | 19.01  | 92.31       | 97.00    |
| Heavy    | 95.88      | 9.81   | 66.70       | 61.33    |
| Uneven   | 63.04      | 0.00   | 97.68       | 98.20    |

### 4.9 Figures

- `results/figures/average_waiting_time.png` (placeholder "not tracked" chart
  if waiting times are unavailable)
- `results/figures/queue_length.png`
- `results/figures/throughput.png`
- `results/figures/performance_comparison.png`

## 5. Discussion

The game-theoretic and learning controllers outperform both baselines on Light
and Uneven traffic, while fixed-time wins Heavy. On Light, game theory and
learning achieve the highest exits (1977.5 and 1979.2 vs 1871.4 fixed-time and
1865.5 random), the lowest average queues (6.39 and 5.39 vs 7.62/6.31), and
much higher coordination (342.6/302.2 vs 231.1/118.8) with zero spillback.
Random control has the most blocked vehicles and spillback events in every
scenario because its uncoordinated actions fill the connecting road.

Scenario effects are substantial. Heavy traffic (NS 2.5, EW 2.5) exposes the
myopic game-theoretic controller: it repeatedly selects `(NS, NS)`, starving
the EW queues and raising the average queue to 365.44, whereas fixed-time's
alternating schedule keeps the queue at 24.26 and achieves the highest exits
(3930.7) and best composite score (95.88). Learning performs slightly better
than static game theory on Heavy queues (324.43) and Uneven queues (175.18),
while static game theory has higher coordination on Heavy/Light. On Uneven
traffic (NS 4.0, EW 1.0), game theory and learning roughly halve the average
queue relative to fixed-time and raise exits by about 32% (3280.4/3305.6 vs
2491.9), with composite scores near 98.

Coordination rewards only actual successful NS progression: EW/EW never earns
coordination. Fixed-time coordinates on its NS phases, random matches actions
only about half the time and often without successful progression, and the
game-theoretic/learning controllers coordinate frequently when NS progression
is valuable. Because payoffs are state-dependent and the environment adds
random arrivals and capacity constraints, observed action frequencies are not
expected to equal the static shared-example mixed equilibrium
(`P(A NS) = 0.25`, `P(B NS) = 0.4`). Average waiting time is unavailable
because individual vehicle waiting times are not tracked.

The numbers above were generated by `python main.py --steps 500 --seeds 20`
using the reference environment fallback while the teammate environment/agent
modules remain placeholders; they should be regenerated after those modules
are merged.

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
