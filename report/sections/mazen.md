# Report Sections — Mazen (Member 4)

Draft sections for the final report: **Mixed Strategies**, **Mixed Nash
Equilibrium**, and **Simulation Results**, aligned with the updated two-action
design (actions `"NS"` and `"EW"` only; no `"RED"` action).

## 1. Mixed Strategies

### 1.1 Definition

The normal-form traffic game has two players, A (upstream) and B
(downstream), each choosing simultaneously from the two-action set
`S_A = S_B = {"NS", "EW"}`. A **mixed strategy** for a player is a probability
distribution over those two actions:

```text
sigma_A = (p, 1 - p),   p = P(A plays NS),  P(A plays EW) = 1 - p
sigma_B = (q, 1 - q),   q = P(B plays NS),  P(B plays EW) = 1 - q
```

with `0 <= p <= 1` and `0 <= q <= 1`. In code a mixed strategy is represented
as a dictionary `{"NS": p_NS, "EW": p_EW}` (or as the single probability
`p_NS`, from which `p_EW = 1 - p_NS` is derived). Pure actions are the
boundary cases `p = 1` (`NS`) and `p = 0` (`EW`).

### 1.2 Expected payoff

Given the 2×2 payoff matrices `payoff_A` and `payoff_B` in `("NS", "EW")`
order, the expected payoffs of a mixed profile `(sigma_A, sigma_B)` are

```text
U_A(sigma_A, sigma_B) = sum_i sum_j sigma_A(i) * payoff_A[i, j] * sigma_B(j)
U_B(sigma_A, sigma_B) = sum_i sum_j sigma_A(i) * payoff_B[i, j] * sigma_B(j)
```

`traffic/game_theory/mixed_nash.py` provides:

- `mixed_strategy(p_ns, actions=("NS", "EW"))` — build a valid distribution
  over `{"NS", "EW"}`.
- `validate_probability(value)` and `validate_mixed_strategy(strategy)` —
  reject non-numeric, non-finite or out-of-range probabilities, distributions
  whose probabilities do not sum to 1, and any action other than `"NS"`/`"EW"`
  (including `"RED"`).
- `expected_payoff(payoff, player, own_strategy, opponent_strategy)` — compute
  A's or B's expected payoff.
- `is_mixed_nash(payoff_A, payoff_B, strategy_A, strategy_B)` — verify a
  mixed profile by checking that no pure deviation improves either player's
  expected payoff.

### 1.3 Validation and two-action assumptions

Only 2×2 matrices and actions exactly `("NS", "EW")` are accepted. Passing
`"RED"`, a 3×3 matrix, a non-finite payoff or a negative tolerance raises
`ValueError`. Because both actions remain available at every state, the mixed
analysis does not special-case `"RED"` or assume a permanently dominated
action; probabilities and payoffs are computed dynamically.

## 2. Mixed Nash Equilibrium

### 2.1 Indifference conditions

A mixed profile `(sigma_A, sigma_B)` is a **mixed Nash equilibrium** if each
player's mixed strategy is a best response to the opponent's strategy. In a
2×2 game with both actions in the support, the player mixing must be
indifferent between `"NS"` and `"EW"`.

Write the payoff matrices as

```text
payoff_A = [[a, b], [c, d]]       payoff_B = [[e, f], [g, h]]
```

where rows are A's actions and columns are B's actions in `("NS", "EW")`
order. A is indifferent between rows when

```text
q * a + (1 - q) * b = q * c + (1 - q) * d
=> q = (d - b) / ((a - b) - (c - d)).
```

B is indifferent between columns when

```text
p * e + (1 - p) * g = p * f + (1 - p) * h
=> p = (h - g) / ((e - g) - (f - h)).
```

When both denominators are non-zero and both resulting probabilities lie
strictly inside `(0, 1)`, this is the interior mixed Nash equilibrium. The
implementation returns a dictionary with `type == "interior"`,
`interior == True`, `A`/`B` strategy dictionaries, `p_A_NS`/`p_B_NS`, expected
payoffs, supports, the two denominators, all pure equilibria and a
human-readable note.

### 2.2 Shared example

For the shared state

```python
shared_state = {
    "A": {"NS": 6, "EW": 4},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 2,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}
```

`build_payoffs` gives

```text
payoff_A = [[10, 0], [4, 4]]      payoff_B = [[8, 5], [4, 5]].
```

The indifference denominators are

```text
denominator_A = (10 - 0) - (4 - 4) = 10
denominator_B = (8 - 4) - (5 - 5) = 4
```

so

```text
q = P(B plays NS) = (4 - 0) / 10 = 0.4,   P(B plays EW) = 0.6
p = P(A plays NS) = (5 - 4) / 4  = 0.25,  P(A plays EW) = 0.75
```

Thus the mixed Nash equilibrium is

```text
sigma_A = {"NS": 0.25, "EW": 0.75}
sigma_B = {"NS": 0.40, "EW": 0.60}
```

with expected payoffs

```text
U_A = 0.25 * (0.4 * 10 + 0.6 * 0) + 0.75 * (0.4 * 4 + 0.6 * 4) = 4.0
U_B = 0.4 * (0.25 * 8 + 0.75 * 4) + 0.6 * (0.25 * 5 + 0.75 * 5) = 5.0.
```

Both players are indifferent between their two actions against the opponent's
mix, confirming the profile is a Nash equilibrium. The game also has two pure
Nash equilibria, `(NS, NS)` and `(EW, EW)`, which are reported alongside the
mixed equilibrium in `pure_equilibria`.

### 2.3 No-interior cases

The implementation handles cases without a fully mixed equilibrium without
dividing by zero:

- **Strictly dominant actions.** For example, with
  `payoff_A = [[3, 4], [0, 1]]` and `payoff_B = [[2, 1], [2, 1]]`, `"NS"`
  strictly dominates `"EW"` for both players. The unique equilibrium is the
  pure profile `(NS, NS)`; `mixed_nash` returns `type == "pure"`,
  `interior == False`, pure supports `["NS"]`/`["NS"]`, and the expected pure
  payoffs.
- **Zero denominator.** On the dominance test state from issue #2
  (`A = {"NS": 0, "EW": 5}`, `B = {"NS": 2, "EW": 5}`,
  `road_occupancy = 0`, `road_capacity = 4`, `B_queue_capacity = 4`), both
  indifference denominators are zero. `mixed_nash` detects this and reports
  the unique pure equilibrium `(EW, EW)` with a note naming the zero
  denominators instead of attempting a division.
- **Boundary probabilities.** If a computed probability falls outside
  `(0, 1)`, the profile is not interior; the pure equilibrium/equilibria are
  reported with a note explaining the boundary case.
- **No pure equilibrium.** When neither player has a pure equilibrium (for
  example matching pennies with `payoff_A = [[1, -1], [-1, 1]]` and
  `payoff_B = [[-1, 1], [1, -1]]`), the interior mixed equilibrium
  `p = q = 0.5` is returned and verified with `is_mixed_nash`.

`interior_mixed_nash(...)` returns the result only when an interior
equilibrium exists and `None` otherwise; aliases `mixed_nash_equilibrium` and
`solve_mixed_nash` are also provided.

## 3. Simulation Results

### 3.1 Controllers

All controllers implement `controller.choose(state) -> {"A": ..., "B": ...}`
and only ever return `"NS"` or `"EW"`:

- **Fixed-time** (`FixedTimeController`): deterministic configured schedule
  repeated with a configurable phase length. By default both intersections
  alternate `NS` for 5 steps and `EW` for 5 steps, so a run is fully
  deterministic and independent of the seed.
- **Random** (`RandomController`): samples each intersection's action
  uniformly and independently from `{"NS", "EW"}` using a seeded NumPy RNG,
  so the same seed reproduces the exact action sequence.
- **Game-theory** (`GameTheoryController`): builds the state-dependent 2×2
  payoffs with `build_payoffs(state)` and selects a pure Nash equilibrium
  (highest joint payoff when several exist), with a queue-pressure fallback
  when no pure equilibrium exists.
- **Learning** (`LearningController`): keeps independent beliefs about the
  neighbour's action over `{"NS", "EW"}`, chooses a best response to those
  beliefs (ties broken by queue pressure), and updates beliefs after each
  observed step using exponential smoothing
  `p_new(NS) = (1 - alpha) * p_old(NS) + alpha * 1[observed == NS]`.

### 3.2 Experimental setup

`traffic/simulation/experiments.py` runs all four controllers on the Light
(NS 1.0, EW 1.0), Heavy (NS 2.5, EW 2.5) and Uneven (NS 4.0, EW 1.0)
scenarios with 20 fixed seeds and 500 steps per run, and writes:

- `results/data/baseline_results.csv` — fixed-time and random controllers
- `results/data/game_theory_results.csv` — game-theory controller
- `results/data/learning_results.csv` — learning controller

Each row contains `scenario`, `controller`, `seed`, total network exits,
average queue length, average waiting time (blank because individual vehicle
waiting times are not tracked), successful A→B transfers, blocked vehicles,
spillback events, coordination events/reward, receipts, overflow, steps and
average exits per step. Transfers and receipts are never counted as network
exits. Fixed seeds reproduce identical CSV files; actions are validated to be
only `"NS"`/`"EW"`.

The environment, traffic generator and agent modules owned by Refaat and
Kareem are still placeholders on `develop`. The experiment runner therefore
includes a `ReferenceEnvironment` implementing the agreed two-action physical
model and seeded Poisson arrivals, and accepts an optional
`environment_factory` so the real environment can be injected when available.
The results below were generated with this reference fallback via
`python main.py --steps 500 --seeds 20`; they should be regenerated after the
teammate modules are merged.

### 3.3 Results

All values are means over 20 seeds (500 steps each).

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

**Average waiting time:** unavailable — individual vehicle waiting times are
not tracked by the environment, so the CSV column is blank and no estimate is
fabricated.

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

- **Baselines versus game-theoretic/learning control.** On Light and Uneven,
  the game-theory and learning controllers clearly outperform both baselines:
  they achieve higher network exits (1977–1979 vs 1866–1871 on Light;
  3280–3306 vs 2390–2492 on Uneven), higher coordination (343/302 and
  412/383 vs about 119–250), and fewer blocked vehicles/spillback events.
  Random control performs worst overall because uncoordinated actions fill the
  connecting road and trigger spillback (roughly 500 blocked vehicles and
  83–84 spillback steps on Heavy and Uneven).
- **Scenario effects.** Heavy traffic stresses both directions and exposes the
  myopic game-theoretic controller's weakness: it repeatedly selects `(NS, NS)`
  (the higher joint-payoff pure equilibrium), which starves EW queues and
  produces a large average queue (365.44) compared with fixed-time's
  alternating schedule (24.26). Fixed-time therefore has the best Heavy
  composite score (95.88). On Uneven traffic the NS direction dominates, and
  the game-theoretic/learning controllers adapt and roughly halve the queue
  relative to fixed-time while increasing exits by about 32%.
- **Coordination versus local service.** The +4 coordination bonus rewards
  actual NS progression, so both game-theoretic and learning controllers
  coordinate frequently. EW/EW never earns coordination; random control
  matches actions only about half the time and often without successful NS
  progression, hence its much lower coordination counts.
- **Learning.** The belief-based learning controller is competitive with the
  static game-theoretic controller: it has lower average queues on Heavy
  (324.43 vs 365.44) and Uneven (175.18 vs 213.19) and slightly higher exits
  on Uneven, though it incurs a small number of spillback events and slightly
  lower coordination on Heavy/Light. Its exponential belief update adapts to
  the neighbour's observed actions over time.
- **Equilibrium interpretation.** On the shared example the pure equilibria
  are `(NS, NS)` and `(EW, EW)` and the mixed equilibrium is
  `P(A NS) = 0.25`, `P(B NS) = 0.4`. In the simulation, game-theoretic and
  learning controllers mostly coordinate on NS when NS queues/progression are
  valuable, while fixed-time alternates and random mixes approximately
  uniformly. Because payoffs are state-dependent and the environment adds
  arrivals and capacity constraints, realized action frequencies are not
  expected to equal the static shared-example mixed equilibrium.

### 3.5 Limitations

- Individual vehicle waiting times are not tracked, so average waiting time is
  unavailable rather than estimated.
- `build_payoffs` is a myopic one-step deterministic game without random
  arrivals; the controllers do not solve the full dynamic stochastic game.
- The results reported here use the built-in reference environment while
  teammate environment/agent modules are placeholders; regenerate them after
  those modules are merged.
- Capacities are fixed (`GREEN_CAPACITY = 6`); no yellow/clearance intervals,
  turning movements, B→A traffic or other connections are modelled.
- Results are averaged over 20 seeds; more seeds would tighten confidence
  intervals.

### 3.6 Tests

`tests/test_simulation.py` covers the shared-example mixed probabilities
(`P(A NS) = 0.25`, `P(B NS) = 0.4`), probability validation and rejection of
`"RED"`/3×3 inputs, no-interior cases (dominant actions, zero denominators,
boundary probabilities), matching pennies, fixed-time determinism, seeded
random reproducibility and uniformity, only two actions returned, controller
validation/factory, reference-environment transfer/receipt accounting and
EW/EW zero coordination, experiment smoke tests, fixed-seed CSV determinism,
required CSV columns including the new metrics, saved CSV files, 20-seed row
counts and end-to-end pipeline execution.
