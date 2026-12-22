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
