# Report Sections — Motassem (Member 2)

Draft sections for the final report: **Dominance**, **Iterated Elimination of
Strictly Dominated Strategies**, and **Best Response**, aligned with the
updated two-action design (actions `"NS"` and `"EW"` only; no `"RED"` action).

## 1. Dominance

### 1.1 Definition

The normal-form traffic game has two players, A (upstream) and B
(downstream), each choosing simultaneously from the action set
`S_A = S_B = {"NS", "EW"}`. For player A, pure action `a` is **strictly
dominated** by pure action `b` if `b` gives A a strictly higher payoff
against every pure action of B:

```text
u_A(b, j) > u_A(a, j)   for all j in {"NS", "EW"}.
```

For player B, pure action `a` is strictly dominated by pure action `b` if `b`
gives B a strictly higher payoff against every pure action of A:

```text
u_B(i, b) > u_B(i, a)   for all i in {"NS", "EW"}.
```

The comparison must be strict for every opponent action; equal payoffs on any
opponent action are not strict dominance (weak dominance is not reported).
There is no `"RED"` action and no 3×3 case.

### 1.2 Payoff matrices

The payoff matrices are built from the current traffic state by
`build_payoffs(state)` using the physical model: B serves its NS or EW queue
(and receives from the A→B road only under NS), A serves its EW queue or
requests NS transfers onto the road, blocked NS vehicles remain in `A.NS` and
incur `SPILLBACK_PENALTY = 2` each, and `COORDINATION_BONUS = 4` is awarded
only when both choose NS and actual NS progression occurs (never for EW/EW).
With `GREEN_CAPACITY = 6`, the shared example state

```python
shared_state = {
    "A": {"NS": 6, "EW": 4},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 2,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}
```

gives:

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

### 1.3 Shared example: no dominance

For A, `"NS"` gives 10 against B's `"NS"` but 0 against B's `"EW"`, while
`"EW"` gives 4 against both. Neither row is strictly better against every
column. For B, `"NS"` gives 8 against A's `"NS"` but 4 against A's `"EW"`,
while `"EW"` gives 5 against both; again neither column strictly dominates the
other. Therefore:

```text
A: no strictly dominated pure action
B: no strictly dominated pure action
```

### 1.4 Additional dominance state

The issue's additional state

```python
dominance_state = {
    "A": {"NS": 0, "EW": 5},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 0,
    "road_capacity": 4,
    "B_queue_capacity": 4,
}
```

produces `payoff_A = [[0, 0], [5, 5]]` and
`payoff_B = [[2, 5], [2, 5]]`. Here A's `"NS"` row is strictly dominated by
`"EW"` (5 > 0 against both B actions), and B's `"NS"` column is strictly
dominated by `"EW"` (5 > 2 against both A actions):

| Player | Strictly dominated action | Dominated by |
|--------|---------------------------|--------------|
| A | `"NS"` | `"EW"` |
| B | `"NS"` | `"EW"` |

### 1.5 State dependence

Dominance is not a property of the game alone; it depends on the current
queue and road state. The shared example has no strictly dominated action,
whereas the dominance state has `"NS"` strictly dominated for both players.
If only EW queues are non-empty, `"NS"` is strictly dominated by `"EW"` for
both players; if only NS queues are non-empty, the reverse holds and `"EW"` is
strictly dominated by `"NS"`. The implementation therefore computes dominance
dynamically for each state and does not special-case `"RED"` or assume a
permanently dominated action.

## 2. Iterated Elimination of Strictly Dominated Strategies (IESDS)

### 2.1 Algorithm

IESDS repeatedly removes strictly dominated strategies for both players until
none remain. For the two-action game the procedure is:

1. Begin with surviving actions `A = ["NS", "EW"]`,
   `B = ["NS", "EW"]` and the full 2×2 payoff matrices.
2. On the current reduced game, identify every action strictly dominated by
   another surviving pure action for each player.
3. If no dominated action exists, stop.
4. Otherwise remove all actions identified in that round simultaneously,
   deleting the corresponding rows (A's actions) and columns (B's actions)
   from both payoff matrices, and record the eliminations.
5. Repeat on the reduced matrices until no strictly dominated action remains.

Because the game has two actions per player, the process can terminate with
the original 2×2 game, a 1×2 or 2×1 reduced game, or a 1×1 game.

### 2.2 Shared example: no elimination

On the shared example neither player has a strictly dominated action, so
IESDS removes nothing:

```text
Surviving actions: A = {NS, EW}, B = {NS, EW}
Elimination order: none
Reduced payoff matrices: unchanged (2x2)
```

### 2.3 Dominance test state: termination at 1×1

On the dominance state both players' `"NS"` is strictly dominated by `"EW"`.
IESDS removes both in the first round:

| Round | Player | Eliminated | Dominated by |
|-------|--------|------------|--------------|
| 1 | A | `"NS"` | `"EW"` |
| 1 | B | `"NS"` | `"EW"` |

The surviving actions are `A = {"EW"}`, `B = {"EW"}` and the reduced payoff
matrices are the 1×1 games `[[5]]` for A and `[[5]]` for B, i.e. the unique
surviving profile `(EW, EW)`.

### 2.4 Multi-round elimination

Elimination can require more than one round. For example, with
`payoff_A = [[0, 0], [5, 5]]` and `payoff_B = [[5, 0], [0, 5]]`, A's `"NS"`
is strictly dominated by `"EW"` in round 1 and is removed. In the reduced
1×2 game B's `"NS"` then becomes strictly dominated by `"EW"`, so it is
removed in round 2. The process terminates at the 1×1 profile `(EW, EW)`.
The implementation returns the surviving actions, reduced payoff matrices,
and elimination order for every state dynamically.

## 3. Best Response

### 3.1 Definition and algorithm

Against a fixed pure action of the opponent, a player's **best response** is
any action attaining the maximum payoff. For A against B's action `j`:

```text
BR_A(j) = argmax_{a in {"NS", "EW"}} u_A(a, j),
```

and for B against A's action `i`:

```text
BR_B(i) = argmax_{b in {"NS", "EW"}} u_B(i, b).
```

All actions that tie for the maximum (within numerical tolerance) are returned
as best responses, in the order `("NS", "EW")`.

### 3.2 Shared example best responses

From A's matrix `[[10, 0], [4, 4]]` and B's matrix `[[8, 5], [4, 5]]`:

| Player | Opponent action | Best response | Payoff comparison |
|--------|-----------------|---------------|-------------------|
| A | `"NS"` | `"NS"` | 10 vs 4 |
| A | `"EW"` | `"EW"` | 4 vs 0 |
| B | `"NS"` | `"NS"` | 8 vs 5 |
| B | `"EW"` | `"EW"` | 5 vs 4 |

Thus:

```python
best_responses(payoff_A, payoff_B) == {
    "A": {"NS": ["NS"], "EW": ["EW"]},
    "B": {"NS": ["NS"], "EW": ["EW"]},
}
```

### 3.3 Ties and state dependence

If two actions give the same maximum payoff against an opponent action, both
are returned; for example, with constant payoff matrices every action is a
best response. On the dominance test state, both players' best response is
`"EW"` against every opponent action. On an NS-only state, both players' best
response is `"NS"`. As with dominance, best responses are computed dynamically
from the state-dependent payoff matrices.

### 3.4 Relationship to Nash equilibrium

A pure Nash equilibrium is exactly a profile `(a*, b*)` in which `a*` is a
best response to `b*` and `b*` is a best response to `a*`. On the shared
example the best-response table confirms the two pure Nash equilibria
`(NS, NS)` and `(EW, EW)`: against `"NS"`, both players best-respond with
`"NS"`; against `"EW"`, both best-respond with `"EW"`. The dominance and IESDS
analysis likewise leaves both actions in the shared example but reduces the
dominance test state to `(EW, EW)`.

### 3.5 Implementation and tests

The three modules are implemented in `traffic/game_theory/dominance.py`,
`traffic/game_theory/iesds.py`, and
`traffic/game_theory/best_response.py`, with detailed methodology in
`docs/methodology.md`. Tests in `tests/test_game_theory.py` cover the shared
example, the additional dominance state, EW-only and NS-only states,
strict-vs-equal payoffs, best-response ties, multi-round IESDS ending at 1×1,
and rejection of `"RED"`/3×3 assumptions.
