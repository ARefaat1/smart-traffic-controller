# Methodology

Owner: Motassem

This document describes the two-action traffic game and the game-theoretic
methods implemented for **dominance**, **iterated elimination of strictly
dominated strategies (IESDS)**, and **best response**. All analysis is
state-dependent: payoff matrices are built from the current traffic state, so
dominance and best-response results can change from one state to another.

## 1. Two-action traffic model

Two neighbouring intersections are modelled: **A (upstream)** and **B
(downstream)**. Each is controlled by an independent agent. At every discrete
step both agents choose their signal **simultaneously** from exactly two
actions:

- `"NS"` — North–South green (East–West red),
- `"EW"` — East–West green (North–South red).

There is no `"RED"` / "all red" action and no 3×3 game. Every module rejects
`"RED"` and any matrix that is not 2×2 over `("NS", "EW")`.

### State contract

```python
state = {
    "A": {"NS": int, "EW": int},
    "B": {"NS": int, "EW": int},
    "road_occupancy": int,     # vehicles currently on the A -> B road
    "road_capacity": int,      # maximum occupancy of the connecting road
    "B_queue_capacity": int,   # maximum occupancy of B's NS receiving queue
}
```

Queues and capacities are non-negative integers with
`road_occupancy <= road_capacity` and `B.NS <= B_queue_capacity`.

### Physical model and constants

- Four intersection queues: `A.NS`, `A.EW`, `B.NS`, `B.EW`.
- One-way connecting road A → B along the NS direction with capacity
  `road_capacity` and current occupancy `road_occupancy`.
- Separate receiving-queue capacity `B_queue_capacity` for `B.NS`.
- No B → A traffic, turning movements, or other connections.
- Constants:

| Constant | Value | Meaning |
|----------|-------|---------|
| `GREEN_CAPACITY` | 6 | Maximum vehicles served/transferred/received per step by one green phase |
| `COORDINATION_BONUS` | 4 | Bonus when both choose `"NS"` and actual NS progression occurs |
| `SPILLBACK_PENALTY` | 2 | Penalty per blocked A NS vehicle |

The deterministic one-step evaluation used by `build_payoffs(state)` follows
the traffic-bookkeeping order below. The order is bookkeeping only; both
agents still choose their actions simultaneously and do not observe each
other's current action.

1. **B service and receiving.** If B chooses `"NS"`:
   - `served_B_NS = min(B.NS, 6)`;
   - free space after service is
     `max(0, B_queue_capacity - (B.NS - served_B_NS))`;
   - `received_B = min(road_occupancy, 6, free_space)`.
   If B chooses `"EW"`, then `served_B_EW = min(B.EW, 6)` and
   `received_B = 0`.
2. **A action.** Let `road_after_B = road_occupancy - received_B`.
   - If A chooses `"NS"`, A requests `min(A.NS, 6)` vehicles and transfers
     `transferred_A = min(requested_A, max(0, road_capacity - road_after_B))`.
     The remainder, `blocked_A = requested_A - transferred_A`, stays in
     `A.NS` as spillback.
   - If A chooses `"EW"`, then `served_A_EW = min(A.EW, 6)`, with no NS
     transfer or blocking.
3. **Coordination.** `coordination = 4` only when A and B both choose `"NS"`
   **and** there is actual successful NS progression:
   `transferred_A > 0 or received_B > 0`. Otherwise `coordination = 0`.
   In particular, `(EW, EW)` never receives coordination, even if vehicles are
   waiting on the connecting road.

### Spillback and backpressure mechanisms

- **Spillback:** A chooses `"NS"`, but the connecting road does not have enough
  free space for all requested vehicles. The blocked vehicles remain in
  `A.NS`; each blocked vehicle reduces A's payoff by `SPILLBACK_PENALTY = 2`.
- **Backpressure:** B's NS queue can fill up to `B_queue_capacity`. Because B
  must serve `min(B.NS, 6)` before receiving, a full queue may still free
  space and receive vehicles. If B chooses `"EW"`, B receives nothing, so a
  full road can block A's transfers.
- **Actual-progression coordination:** the bonus rewards successful NS flow
  from A to B, not merely matching actions.

## 2. Payoff construction

`traffic/game_theory/normal_form.py` implements `build_payoffs(state)`, which
returns two 2×2 NumPy arrays `(payoff_A, payoff_B)` with rows = A's action and
columns = B's action in `("NS", "EW")` order. The payoff rules are:

```text
payoff_A = served_A_EW + transferred_A + coordination - 2 * blocked_A
payoff_B = served_B_NS + served_B_EW + received_B + coordination
```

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

For example, under `(NS, NS)` B serves 2 NS vehicles and receives 2 from the
road; A transfers 6 vehicles and earns the +4 coordination bonus, so
`payoff_A = 6 + 4 = 10` and `payoff_B = 2 + 2 + 4 = 8`. Under `(NS, EW)` B
serves 5 EW vehicles and receives nothing; the road still holds 2 of its 6
spaces, so A transfers 4, blocks 2, pays `2 × 2 = 4` spillback penalty, and
earns `4 - 4 = 0`.

## 3. Strict dominance

### Definition

For player A, pure action `a` is **strictly dominated** by pure action `b` if
`b` yields a strictly higher payoff than `a` against **every** pure action of
B:

```text
payoff_A[b, j] > payoff_A[a, j]   for all j in {"NS", "EW"}.
```

For player B, pure action `a` is strictly dominated by pure action `b` if `b`
yields a strictly higher payoff than `a` against every pure action of A:

```text
payoff_B[i, b] > payoff_B[i, a]   for all i in {"NS", "EW"}.
```

The inequality must be strict for every opponent action. Equal payoffs on any
opponent action mean the dominance is not strict (weak dominance is not
reported). A small tolerance `tol = 1e-9` is used so floating-point noise does
not create false strict dominance.

### Algorithm and API

`traffic/game_theory/dominance.py` compares each player's two actions across
all opponent actions. For player A it compares rows of `payoff_A`; for player
B it compares columns of `payoff_B`.

- `strictly_dominated_actions(payoff, player, actions=("NS", "EW"), tol=1e-9)`
  returns `{dominated_action: dominator}` (empty dict if none).
- `analyze_dominance(payoff_A, payoff_B, ...)` returns
  `{"A": {...}, "B": {...}}` (alias: `dominance_analysis`).
- `strictly_dominates(payoff, player, dominator, dominated, ...)` checks a
  specific pair of actions.
- `find_strict_dominator(...)` / `is_strictly_dominated(...)` query one
  action.

### Shared example result

No action is strictly dominated for either player:

```python
analyze_dominance(payoff_A, payoff_B) == {"A": {}, "B": {}}
```

### Additional dominance test state

```python
dominance_state = {
    "A": {"NS": 0, "EW": 5},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 0,
    "road_capacity": 4,
    "B_queue_capacity": 4,
}
```

The payoff matrices are `payoff_A = [[0, 0], [5, 5]]` and
`payoff_B = [[2, 5], [2, 5]]`. A's `"NS"` row is strictly dominated by `"EW"`
(5 > 0 against both B actions), and B's `"NS"` column is strictly dominated
by `"EW"` (5 > 2 against both A actions):

```python
analyze_dominance(payoff_A, payoff_B) == {
    "A": {"NS": "EW"},
    "B": {"NS": "EW"},
}
```

The analysis does not special-case `"RED"` and does not assume any action is
always dominated. For example, in a state with only EW queues non-empty,
`"NS"` is strictly dominated by `"EW"`; in a state with only NS queues
non-empty, `"EW"` is strictly dominated by `"NS"`.

## 4. Iterated elimination of strictly dominated strategies (IESDS)

### Algorithm

`traffic/game_theory/iesds.py` implements IESDS on the two-action game:

1. Start with surviving actions `A = ["NS", "EW"]`,
   `B = ["NS", "EW"]` and the full 2×2 matrices.
2. On the current reduced game, find every action strictly dominated by
   another surviving pure action for each player.
3. If none exist, stop.
4. Otherwise remove all actions found in that round simultaneously (updating
   both players' matrices by deleting the corresponding rows for A's actions
   and columns for B's actions), record each elimination, and return to step 2.
5. Continue until no strictly dominated action remains. In the two-action game
   this can terminate with the original 2×2 game, a reduced game, or a 1×1
   game.

The routine is dynamic: it recomputes dominance on the reduced matrices after
each round and works for arbitrary states/payoff matrices, not only the shared
example.

### Return value

`iesds(payoff_A, payoff_B, actions=("NS", "EW"), tol=1e-9)` returns a dict:

| Key | Meaning |
|-----|---------|
| `surviving_actions` | `{"A": [...], "B": [...]}` in original action order |
| `payoff_A`, `payoff_B` | Reduced NumPy matrices over surviving actions |
| `elimination_order` | Ordered records `{"round", "player", "action", "dominated_by"}` |
| `eliminated_actions` | `{"A": [...], "B": [...]}` removed actions |

An alias `iterated_elimination` is also provided.

### Examples

**Shared example (no elimination):**

```python
result = iesds(payoff_A, payoff_B)
result["surviving_actions"] == {"A": ["NS", "EW"], "B": ["NS", "EW"]}
result["elimination_order"] == []
# reduced matrices are identical to the original 2x2 matrices
```

**Dominance test state (both players eliminated in round 1):**

```python
result = iesds(payoff_A, payoff_B)
result["surviving_actions"] == {"A": ["EW"], "B": ["EW"]}
result["elimination_order"] == [
    {"round": 1, "player": "A", "action": "NS", "dominated_by": "EW"},
    {"round": 1, "player": "B", "action": "NS", "dominated_by": "EW"},
]
result["payoff_A"]  # [[5.]]  (1x1 reduced matrix)
result["payoff_B"]  # [[5.]]  (1x1 reduced matrix)
```

**Multi-round example:** with `payoff_A = [[0, 0], [5, 5]]` and
`payoff_B = [[5, 0], [0, 5]]`, A's `"NS"` is eliminated in round 1; after
that reduction, B's `"NS"` becomes strictly dominated by `"EW"` and is
eliminated in round 2, leaving `(EW, EW)`.

## 5. Best response

### Definition

Against a fixed pure action of the opponent, a player's **best response** is
any action that achieves the maximum payoff. If multiple actions tie for the
maximum (within `tol`), **all** tied best responses are returned in
`("NS", "EW")` order.

For player A against B action `j`:

```text
BR_A(j) = argmax_{i in {"NS", "EW"}} payoff_A[i, j]
```

For player B against A action `i`:

```text
BR_B(i) = argmax_{j in {"NS", "EW"}} payoff_B[i, j]
```

### Algorithm and API

`traffic/game_theory/best_response.py` computes best responses on the 2×2
matrices:

- `best_response(payoff, player, opponent_action, actions=("NS", "EW"), tol=1e-9)`
  returns the list of best-response actions for one player against one
  opponent action. For A it scans a column of `payoff_A`; for B it scans a
  row of `payoff_B`.
- `best_responses(payoff_A, payoff_B, ...)` returns best responses for both
  players against every opponent action:
  `{"A": {opponent_action: [...]}, "B": {opponent_action: [...]}}`
  (aliases: `find_best_responses`, `calculate_best_responses`).

### Shared example result

| Player | Opponent plays | Best response(s) |
|--------|----------------|------------------|
| A | NS | `["NS"]` (10 vs 4) |
| A | EW | `["EW"]` (4 vs 0) |
| B | NS | `["NS"]` (8 vs 5) |
| B | EW | `["EW"]` (5 vs 4) |

In dict form:

```python
best_responses(payoff_A, payoff_B) == {
    "A": {"NS": ["NS"], "EW": ["EW"]},
    "B": {"NS": ["NS"], "EW": ["EW"]},
}
```

On the dominance test state every best response is `"EW"` for both players.
On a state with only NS queues non-empty every best response is `"NS"`.

## 6. State dependence and relationship to equilibrium

Dominance, IESDS, and best response all depend on the current traffic state
because the payoff matrices depend on queues, road occupancy, road capacity,
and B's queue capacity. They must be recomputed for each state rather than
hard-coded.

These tools connect directly to the rest of the game-theoretic analysis:

- A pure Nash equilibrium `(a*, b*)` is a profile where `a*` is a best
  response to `b*` and `b*` is a best response to `a*`. On the shared example,
  best responses confirm the two pure Nash equilibria `(NS, NS)` and
  `(EW, EW)`.
- IESDS preserves all pure Nash equilibria. On the shared example it removes
  nothing; on the dominance test state it leaves the unique 1×1 game
  `(EW, EW)`.
- Dominance and best responses can change with the state: a state can have no
  dominated action (shared example), a strictly dominated action for both
  players (dominance state, EW-only state), or the reverse dominance
  (NS-only state).

## 7. Validation and tests

All three modules reject `"RED"` and 3×3 matrices, validate that payoff
matrices are finite 2×2 arrays, reject non-negative tolerance violations, and
raise `ValueError` for invalid players/actions. `tests/test_game_theory.py`
covers the shared example, the additional dominance state, EW-only and
NS-only states, strict-vs-equal payoff checks, ties in best responses,
multi-round IESDS with 1×1 termination, and validation/rejection of
`"RED"`/3×3 assumptions.

Run the tests with:

```bash
pytest tests/test_game_theory.py
```

## 8. Mixed strategies and mixed Nash equilibrium

### 8.1 Representation and validation

Actions are exactly `("NS", "EW")`. A mixed strategy is a probability
distribution over those actions, represented as `{"NS": p_NS, "EW": p_EW}`
with `p_NS + p_EW = 1`, or equivalently by a single probability `p_NS`
(`p_EW = 1 - p_NS`). `traffic/game_theory/mixed_nash.py` validates that
probabilities are finite numbers in `[0, 1]`, that distributions sum to 1
within tolerance, and that only `"NS"`/`"EW"` actions and 2×2 payoff matrices
are used. `"RED"` and 3×3 matrices raise `ValueError`.

Expected payoffs for a profile `(sigma_A, sigma_B)` are

```text
U_A = sigma_A^T payoff_A sigma_B
U_B = sigma_A^T payoff_B sigma_B
```

where rows of both matrices are A's actions and columns are B's actions in
`("NS", "EW")` order. `is_mixed_nash(payoff_A, payoff_B, sigma_A, sigma_B)`
checks that neither player can improve by deviating to either pure action
against the opponent's mixed strategy (sufficient in a finite game).

### 8.2 Interior mixed equilibrium

For

```text
payoff_A = [[a, b], [c, d]]       payoff_B = [[e, f], [g, h]]
```

indifference of A between rows gives B's equilibrium probability of NS:

```text
q = P(B plays NS) = (d - b) / ((a - b) - (c - d))
```

and indifference of B between columns gives A's equilibrium probability of NS:

```text
p = P(A plays NS) = (h - g) / ((e - g) - (f - h)).
```

If both denominators are non-zero and `0 < p, q < 1` within tolerance,
`mixed_nash` returns `type == "interior"`, both strategy dictionaries,
expected payoffs, full supports, the denominators, all pure equilibria and a
note. On the shared example (`payoff_A = [[10, 0], [4, 4]]`,
`payoff_B = [[8, 5], [4, 5]]`), the result is `p = 0.25`, `q = 0.4`, i.e.
`A = {"NS": 0.25, "EW": 0.75}` and `B = {"NS": 0.4, "EW": 0.6}`, with expected
payoffs `U_A = 4`, `U_B = 5`.

### 8.3 No-interior cases

When no fully mixed equilibrium exists, the implementation never divides by
zero:

- If either denominator is within tolerance of zero, that probability is not
  computed; the result reports the pure equilibrium/equilibria (if any) with a
  note naming the zero denominator(s). For the dominance test state both
  denominators are zero and the unique pure equilibrium `(EW, EW)` is
  returned.
- If a computed probability lies outside the strict interior `(0, 1)`, the
  result reports the pure equilibrium/equilibria and a boundary-case note.
- Strictly dominant actions therefore resolve to the dominant pure profile.
- If no pure equilibrium exists (e.g. matching pennies), the interior mixed
  equilibrium is found by the same formulas and verified with
  `is_mixed_nash`.
- A final `type == "edge"` result is available for a no-interior/no-pure case,
  with an explanatory note and empty supports.

`interior_mixed_nash` returns the result only when `interior` is true and
`None` otherwise. Aliases `mixed_nash_equilibrium` and `solve_mixed_nash` point
to `mixed_nash`.

## 9. Simulation controllers

All controllers expose `choose(state) -> {"A": action_A, "B": action_B}` and
return only `"NS"`/`"EW"`.

- **Fixed-time (`FixedTimeController`)**: repeats a configured schedule
  (default `("NS", "EW")` with phase length 5), returning the same action for
  both intersections on each call. It is deterministic and has `reset()` to
  restart from `start_step`.
- **Random (`RandomController`)**: draws each intersection's action
  independently and uniformly from `{"NS", "EW"}` using
  `numpy.random.default_rng(seed)`. `reset(seed=None)` restarts the stream so
  fixed seeds reproduce identical sequences.
- **Game theory (`GameTheoryController`)**: computes `build_payoffs(state)`
  dynamically, finds pure Nash equilibria with `pure_nash`, and selects the
  pure equilibrium with the highest joint payoff (first in row-major order on
  ties). If no pure equilibrium exists, it falls back to the mixed analysis
  and queue-pressure tie-breaking.
- **Learning (`LearningController`)**: maintains beliefs
  `p_A(NS about B)` and `p_B(NS about A)` over the neighbour's action. It
  chooses the action with higher expected payoff against its current belief
  (ties broken by queue pressure, with road occupancy counted as extra NS
  pressure for B) and updates beliefs only after the simultaneous step:

  ```text
  p_new(NS) = (1 - alpha) * p_old(NS) + alpha * 1[observed == NS]
  p_new(EW) = 1 - p_new(NS)
  ```

  `alpha` is validated in `(0, 1]`, initial probabilities in `[0, 1]`, and
  `observe(actions, info=None)` rejects invalid action labels. `choose` never
  updates beliefs before the environment step, preserving simultaneity.

`create_controller(name, seed=None)` constructs any of `fixed_time`, `random`,
`game_theory` or `learning`; unknown names raise `ValueError`.

## 10. Experiment runner and simulation outputs

`traffic/simulation/experiments.py` defines the scenarios

| Scenario | NS mean arrivals | EW mean arrivals |
|----------|------------------|------------------|
| Light    | 1.0 | 1.0 |
| Heavy    | 2.5 | 2.5 |
| Uneven   | 4.0 | 1.0 |

and runs all four controllers on all three scenarios with fixed seeds
(default: 20 seeds `1..20`, 500 steps). Fixed seeds reproduce identical CSV
files; controller actions are validated to be only `"NS"`/`"EW"` at every
step.

`run_single_run` and `run_experiments` use
:class:`traffic.environment.environment.TrafficEnvironment` by default and
accept an optional `environment_factory` for tests or dependency injection
without changing the runner or CSV schema. `ReferenceEnvironment` remains only
as a deprecated compatibility wrapper around `TrafficEnvironment` for older
callers; there is no second environment implementation.

Each run records per-step total intersection queue length and the environment
`info` dict, then aggregates via
`metrics.compute_run_metrics(total_queues, step_infos, waiting_times=None)`:

- total network exits (only A.EW, B.EW and B.NS local service; transfers and
  receipts excluded),
- average total queue length across the four intersection queues,
- average waiting time (blank/unavailable when not tracked),
- successful A→road transfers, road→B receipts, blocked vehicles, spillback
  events and overflow,
- coordination events and rewards (only actual successful NS progression;
  EW/EW is always zero).

`run_experiments(steps=500, seeds=20, output_dir=...)` writes
`baseline_results.csv` (fixed-time, random), `game_theory_results.csv`
(game-theory) and `learning_results.csv` (learning) with columns:

```text
scenario, controller, seed, total_network_exits, avg_queue_length,
avg_waiting_time, total_transfers, total_blocked, spillback_events,
coordination_events, coordination_reward, total_received, total_overflow,
steps, avg_network_exits_per_step
```

The required columns from `metrics.REQUIRED_COLUMNS` are a subset of these.
`tests/test_simulation.py` verifies mixed Nash probabilities and edge cases,
probability validation and `"RED"`/3×3 rejection, fixed-time determinism,
seeded random reproducibility and uniformity, two-action outputs, controller
validation, environment transfer/receipt accounting and EW/EW zero
coordination, experiment smoke tests, required CSV columns, saved CSV files,
20-seed row counts, fixed-seed determinism and the end-to-end `main.py`
pipeline.

## 11. Extensive form and backward induction

The live simulation remains simultaneous: both agents choose from the same
pre-step state. As a separate game-theory analysis,
`traffic/agents/sequential.py` represents the sequential version of the same
two-action 2×2 normal-form game, where one intersection moves first and the
other observes. Actions are exactly `("NS", "EW")`; `"RED"` and 3×3 matrices
are rejected.

`build_extensive_form(payoff_A, payoff_B, actions=("NS", "EW"),
first_mover="A")` constructs the game tree. Decision nodes have
`type == "decision"`, `player` and `children` keyed by action; terminal nodes
have `type == "terminal"`, `actions == (action_A, action_B)`, a `profile` dict
and both payoffs. With A first, the root is A's decision, each child is B's
decision node after observing A's action, and leaves are the four action
profiles.

`backward_induction(payoff_A, payoff_B, actions=("NS", "EW"), tol=1e-9,
first_mover="A")` solves from the leaves upward:

1. At each B node after A's action `a_A`, B chooses `argmax_{a_B} payoff_B[a_A,
   a_B]` within tolerance. Ties are reported in full in `best_responses` and
   resolved deterministically in `("NS", "EW")` order.
2. A compares the resulting payoff `payoff_A[a_A, BR_B(a_A)]` for each `a_A`
   and chooses the maximizing action (same tie rule).
3. For `first_mover="B"` the roles are reversed: A chooses a best response at
   each B node and B chooses the best resulting branch.

The result dict contains `first_mover`, `second_mover`, `outcome`,
`actions`/`profile`, `path` (`[(player, action), ...]`), `action_path`,
`payoff_A`/`payoff_B`/`payoffs`, `best_responses` (the second mover's full
best-response list at each first-mover action), `first_mover_best_actions`,
the `tree` and an explanatory `note`. `backward_induction_from_state(state)`
builds the matrices with `build_payoffs(state)` first, so outcomes are
state-dependent rather than hard-coded. Aliases include `solve_sequential_game`,
`sequential_nash`, `extensive_form`, `extensive_form_game`, `game_tree` and
`solve_extensive_form`.

Shared example with A first: after A `"NS"`, B's best response is `"NS"`
(8 > 5); after A `"EW"`, B's best response is `"EW"` (5 > 4). A compares 10
from `"NS"` with 4 from `"EW"` and chooses `"NS"`, so backward induction gives
`(NS, NS)` with payoffs `(10, 8)`.

## 12. Beliefs over `{"NS", "EW"}`

`traffic/agents/beliefs.py` represents beliefs as probability distributions
over exactly `{"NS", "EW"}` (`p_EW = 1 - p_NS`), with no `"RED"` key.
`validate_probability` enforces finite probabilities in `[0, 1]`,
`validate_alpha` enforces a learning rate in `(0, 1]`, `validate_action`
accepts only `"NS"`/`"EW"`, and `validate_distribution` requires a
`{"NS", "EW"}` dict whose probabilities sum to 1.

After observing the neighbour's action, a belief updates by exponential
smoothing (a recursive Bayesian-style update with forgetting):

```text
p_new(NS) = (1 - alpha) * p_old(NS) + alpha * 1[observed == "NS"]
p_new(EW) = 1 - p_new(NS)
```

The convex combination stays in `[0, 1]` automatically and never divides by
zero. `Belief(prob_ns=0.5, alpha=0.2)` stores one distribution, exposes
`probabilities`/`as_dict()`/`prob_ns`/`prob_ew`, updates via
`update(observed_action, alpha=None)`/`observe`, increments `updates` each
time and supports `reset()`. `update_probability(prob_ns, observed_action,
alpha=0.2)` is the standalone helper.

`Beliefs(initial_prob_ns=0.5, alpha=0.2)` manages independent beliefs for the
two intersections: `A` is A's belief about B's action and `B` is B's belief
about A's action (aliases `A_about_B`, `B_about_A`). Calling
`update(actions)`/`observe(actions, info=None)` with simultaneous actions
`{"A": action_A, "B": action_B}` makes A observe B's action and B observe A's
action after the step, updates both distributions and increments `steps`.
Properties `belief_A_about_B`, `belief_B_about_A` and `beliefs` return copies
as `{"NS": p, "EW": 1 - p}` dicts. Invalid actions, missing/extra keys and
invalid probabilities raise `ValueError`.

## 13. Intelligent agents and learning

`traffic/agents/agents.py` implements `IntelligentAgent(intersection,
alpha=0.2, initial_prob_ns=0.5, seed=None, epsilon=0.0)` for intersection A
or B. Each agent:

- owns a `Belief` about the neighbour's action over `{"NS", "EW"}`;
- computes `expected_payoffs(state)` from the state-dependent matrices returned
  by `build_payoffs(state)`: for A, expected row payoffs of `payoff_A`
  against A's belief about B; for B, expected column payoffs of `payoff_B`
  against B's belief about A. Because `build_payoffs` includes the spillback
  penalty for blocked A NS vehicles and the coordination bonus for actual
  successful NS progression, those contexts are reflected in decisions;
- chooses `"NS"` or `"EW"` via `choose(state)`/`choose_action(state)`:
  higher expected payoff wins, ties break by queue pressure (A.NS vs A.EW;
  B.NS plus road occupancy vs B.EW), and with probability `epsilon` (default
  0) a uniform random action is drawn from a seeded NumPy RNG so fixed seeds
  reproduce identical sequences;
- never reads the neighbour's same-step action and never updates beliefs
  inside `choose`, preserving simultaneous decision-making;
- updates its belief only after the step via `observe(neighbour_action_or_actions,
  info=None)`/`update`/`learn`, accepting either the neighbour's action string
  or the simultaneous `{"A": ..., "B": ...}` dict, and increments its update
  count each step.

`SimultaneousAgents(alpha=0.2, initial_prob_ns=0.5, seed=None, epsilon=0.0)`
wraps independent A and B agents, exposing `choose(state) -> {"A": ...,
"B": ...}`, `observe(actions, info=None)`, `update`, `learn`, `reset` and
`beliefs`. With a single seed it derives two independent child seeds via
`numpy.random.SeedSequence`, so randomized decisions are reproducible.
Module helpers `choose_simultaneously(agent_A, agent_B, state)` and
`update_agents(agent_A, agent_B, actions, info=None)` perform the same
simultaneous choice/update with intersection validation. Aliases include
`Agent`, `SimultaneousAgentSystem` and `AgentPair`.

`tests/test_agents.py` covers the shared-example tree and `(NS, NS)` outcome,
state-dependent and arbitrary matrices, B-first backward induction, ties,
`"RED"`/3×3 rejection, belief update formulas and validity, independent A/B
beliefs, reset behaviour, agent expected payoffs and choices, simultaneous
independence, learning changing decisions, seeded reproducibility and
validation.


## 14. Queue environment and traffic generator

`traffic/environment/traffic_generator.py` defines the three scenario means
(Light `NS=1.0, EW=1.0`, Heavy `NS=2.5, EW=2.5`, Uneven `NS=4.0, EW=1.0`)
plus the zero-arrival default. `PoissonArrivalGenerator(scenario, seed)` holds
one persistent `numpy.random.default_rng` instance and samples
`A.NS`, `A.EW`, `B.NS`, `B.EW` in that fixed order, so the same scenario and
seed reproduce the same arrival stream. Rates are validated as finite,
non-negative, non-boolean numbers; malformed rate dictionaries and unknown
scenarios raise `ValueError`. `sample_poisson_arrivals(rng, rates)` is the
lower-level helper for an existing RNG, avoiding accidental stream resets.

`traffic/environment/environment.py` implements `TrafficEnvironment(state,
scenario=None, seed=None, *, arrival_rates=None, arrival_generator=None)`.
It validates and defensively copies the state using the public
`normal_form.validate_state`; `env.state` returns a copy. At most one arrival
source may be supplied (scenario, custom rates, or an injected generator with
`sample()`, otherwise arrivals are zero). Custom generator samples are
validated as `{A: {NS, EW}, B: {NS, EW}}` non-negative integer counts before
the state changes.

Each `step(actions)` validates the simultaneous action dict (`"NS"`/`"EW"`
only, `"RED"` rejected before sampling or state changes), then follows the
seven-step bookkeeping order:

1. generate external arrivals;
2. add arrivals, accepting B.NS only up to `B_queue_capacity` and recording
   excess as `overflow` (`unaccepted`);
3. apply B's local service (`NS`: serve B.NS; `EW`: serve B.EW) up to
   `GREEN_CAPACITY`;
4. if B plays `NS`, receive from the connecting road up to
   `min(road_occupancy, GREEN_CAPACITY, free B.NS space)`; newly received
   vehicles cannot be served again in the same step;
5. apply A's action using the post-receipt road occupancy: `NS` transfers what
   fits on the road and records blocked vehicles remaining in `A.NS`, while
   `EW` serves `A.EW` and transfers no NS vehicles;
6. validate the updated state and capacity bounds;
7. build `(next_state, arrivals, info)`.

Vehicle conservation holds every step:

```text
initial queues + road occupancy + arrivals
    = next queues + road occupancy + network exits + overflow
```

where network exits are exactly `served_A_EW + served_B_NS + served_B_EW`;
transfers and receipts are internal movements, not exits. `info` includes
`actions`, `arrivals`, `arrivals_total`, `served_A_EW`, `served_B_NS`,
`served_B_EW`, `local_service`, `transfers`, `received`, `blocked`,
`spillback_events`, `network_exits`, `coordination_events`,
`coordination_reward`, `overflow`, `unaccepted` and `road_occupancy`.
Coordination is awarded only when both intersections choose `NS` and at least
one of `transfers > 0` or `received > 0`; EW/EW never earns it. The environment
is an aggregate queue model and does not track individual waiting times, so
`avg_waiting_time` remains unavailable rather than estimated.

`tests/test_environment.py` covers shared-example payoffs, state/action
validation, no side effects on invalid actions, 300-step conservation and
bounds, road-full spillback, B-queue backpressure, overflow accounting, EW
and NS receiving behaviour, coordination rules, shared-example bookkeeping,
arrival shape/order, malformed generator samples and 500-step seeded
reproducibility for all three scenarios. `tests/test_integration.py` uses the
real `TrafficEnvironment`, and `tests/test_simulation.py` verifies that
`run_single_run` defaults to it (with optional factory injection) and that a
direct real-environment run matches the runner's metrics.
