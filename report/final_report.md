# Smart Traffic Controller — Final Report

> **Status:** complete Markdown report assembled from the owner section files
> (`report/sections/`). It reflects the implemented two-action design and the
> 500-step, 20-seed simulation results produced with `TrafficEnvironment`.



## 1. Introduction

This project studies co-ordination between two neighbouring traffic
intersections using game theory. Intersection **A** is upstream and
intersection **B** is downstream. Each intersection is controlled by an
independent agent that observes the current traffic state and chooses a signal
phase. The two agents act simultaneously rather than taking turns.

Each agent has exactly two actions:

- **`NS`**: give green to the North–South movement.
- **`EW`**: give green to the East–West movement.

There is no all-red action. Choosing one phase means the other phase is stopped
for that step. The two intersections are connected only by a one-way
North–South road from A to B. Vehicles that leave A towards B use this road
before entering B's North–South queue; there is no traffic from B to A, no
turning movement and no other connection between the intersections.

The project compares four types of control: fixed-time signalling, random
signalling, game-theoretic control and learning agents. The game-theoretic
analysis uses the normal form of the one-step traffic game, while the
simulation uses an explicit queue environment so that the physical effect of
each signal choice can be measured. The main quantities of interest are the
number of vehicles that leave the network, the queues at both intersections,
successful transfers from A to B, spillback when the connecting road is full,
and co-ordination when both intersections choose `NS`.

The work in these sections covers three parts:

1. The queue environment, including the connecting road, capacities, spillback,
   backpressure and unaccepted arrivals.
2. Seeded Poisson arrival generation for the Light, Heavy and Uneven scenarios.
3. The two-action normal-form payoff model and the shared numerical example.


## 2. Environment and Traffic Generation

### 2.1 State and actions

The environment uses the following state contract everywhere:

```python
state = {
    "A": {"NS": int, "EW": int},
    "B": {"NS": int, "EW": int},
    "road_occupancy": int,     # vehicles currently on the A->B road
    "road_capacity": int,      # maximum occupancy of the road
    "B_queue_capacity": int,   # maximum occupancy of B.NS
}
```

All queue lengths and capacities are non-negative integers. The connecting
road must satisfy `road_occupancy <= road_capacity`, and B's North–South queue
must satisfy `B.NS <= B_queue_capacity`. The environment rejects malformed
states rather than repairing them silently.

At every step both intersections choose simultaneously from `{"NS", "EW"}`.
The actions are supplied as a dictionary such as
`{"A": "NS", "B": "EW"}`. Any other action, including `"RED"`, is rejected
before arrivals are generated or the state changes.

### 2.2 Physical model

The model has four intersection queues: `A.NS`, `A.EW`, `B.NS` and `B.EW`.
The connecting road is an additional storage location between A and B. Its
capacity is separate from the capacity of B's North–South receiving queue.

A green phase serves at most six vehicles per step, using the named constant
`GREEN_CAPACITY = 6`. The important interactions are:

- When A chooses `NS`, up to six vehicles from `A.NS` are requested for
  transfer onto the connecting road. Only vehicles that fit on the road are
  transferred. The rest stay in `A.NS` and are counted as blocked (spillback).
- When B chooses `NS`, B first serves up to six vehicles from `B.NS`. It can
  then receive vehicles from the connecting road, up to the green capacity,
  the number of vehicles currently on the road, and the free space in `B.NS`.
- When B chooses `EW`, B serves up to six vehicles from `B.EW` and receives no
  vehicles from the road. Traffic already on the road simply remains there.
- When A chooses `EW`, A serves up to six vehicles from `A.EW` and transfers no
  North–South vehicles onto the road.

B's receiving queue is a hard cap during a run. A configuration may provide a
larger `B_queue_capacity`, but when the queue is actually full, further B.NS
arrivals are not accepted and vehicles cannot enter B from the road. This
creates backpressure on the connecting road. When the road itself becomes
full, A experiences spillback even if B is serving its own queue.

### 2.3 External arrivals

External arrivals are generated independently at each step from Poisson
distributions. For each scenario the same per-direction mean is used at both
intersections, giving four arrival counts: `A.NS`, `A.EW`, `B.NS` and `B.EW`.

| Scenario | NS mean per step | EW mean per step |
|----------|------------------|------------------|
| Light    | 1.0              | 1.0              |
| Heavy    | 2.5              | 2.5              |
| Uneven   | 4.0              | 1.0              |

The generator keeps one NumPy random-number generator for its lifetime and
samples the four counts in a fixed order: `A.NS`, `A.EW`, `B.NS`, `B.EW`.
Consequently, the same scenario and seed produce the same arrival stream and
the same 500-step run. The environment accepts either a scenario name and seed,
custom rates or an explicit generator. With no arrival configuration, all
arrival counts are zero, which makes deterministic unit tests possible.

### 2.4 Step order

The environment applies the following traffic-bookkeeping order. This order is
not a model of sequential decision-making: both signal choices are made
simultaneously from the same observed state.

1. **Generate external arrivals** for A.NS, A.EW, B.NS and B.EW.
2. **Add arrivals to the queues.** Arrivals to A.NS, A.EW and B.EW are added
   directly. B.NS accepts only as many arrivals as fit in its remaining
   capacity; any excess is recorded as `overflow` (unaccepted arrivals).
3. **Apply B's local service.** If B chooses `NS`, it serves up to six
   vehicles from B.NS. If B chooses `EW`, it serves up to six vehicles from
   B.EW.
4. **Apply B's receiving from the road.** If and only if B chooses `NS`, up to
   `min(road_occupancy, 6, free B.NS space)` vehicles leave the road and join
   B.NS. Vehicles received in this step cannot also be served in this step;
   they wait until the next step.
5. **Apply A's action** using the road occupancy after step 4. If A chooses
   `NS`, it requests up to six vehicles from A.NS and transfers as many as fit
   on the road. The remaining requested vehicles stay in A.NS and are counted
   as `blocked`. If A chooses `EW`, it serves up to six vehicles from A.EW and
   transfers no NS vehicles.
6. **Validate the updated state.** Queues and road occupancy remain
   non-negative, the road capacity is not exceeded, and `B.NS` does not exceed
   `B_queue_capacity`.
7. **Record and return event counts.** The environment returns the next state,
   the generated arrivals and an information dictionary for metrics.

The order explains two subtle cases. First, a full B.NS queue rejects new
arrivals at step 2 even if B will serve vehicles later in the same step.
Second, if B frees road space in step 4, A can use that space in step 5 even
though both actions were chosen simultaneously.

### 2.5 Vehicle conservation

The environment accounts for every vehicle. Queues and road occupancy hold
vehicles inside the network; only local service exits the network. Transfers
from A.NS to the road and receipts from the road into B.NS are internal
movements and are not counted as exits. Unaccepted arrivals are the only
vehicles that leave the accounting system without being served.

For every step:

```text
initial queues + initial road occupancy + arrivals
    = next queues + next road occupancy + network exits + overflow
```

Here `network exits` is exactly:

```text
served_A_EW + served_B_NS + served_B_EW
```

Keeping transfers and receipts separate from exits prevents double-counting a
vehicle as both moved and served in the same step.

### 2.6 Event information and metrics

The object returned by `env.step(actions)` is
`(next_state, arrivals, info)`. The `info` dictionary provides the detailed
counts consumed by the metrics module:

| Field | Meaning |
|-------|---------|
| `arrivals` | Generated external arrivals for A.NS, A.EW, B.NS and B.EW |
| `served_A_EW`, `served_B_NS`, `served_B_EW` | Local service counts that exit the network |
| `local_service` | The same exit counts grouped for metrics |
| `transfers` | Successful A.NS to road transfers |
| `received` | Successful road to B.NS receipts |
| `blocked` | A.NS vehicles requested but blocked by road capacity |
| `spillback_events` | 1 if `blocked > 0`, otherwise 0 |
| `network_exits` | Total vehicles exiting the network |
| `overflow` | B.NS arrivals rejected because the queue was full |
| `coordination_events` | 1 when both choose NS and actual NS progression occurs |
| `coordination_reward` | `COORDINATION_BONUS` times the coordination event |
| `road_occupancy` | Road occupancy after the step |

A coordination event requires both intersections to choose `NS` and at least
one of `transfers > 0` or `received > 0`. Simply matching actions without NS
progression earns nothing, and `EW`/`EW` can never earn the bonus.

The environment is an aggregate queue model. It does not track individual
vehicles, so average waiting time is reported as unavailable rather than
estimated. This limitation is carried through to the metrics and charts.


## 3. Normal-Form Game

### 3.1 Payoffs and constants

The normal-form model evaluates the deterministic one-step consequence of each
of the four action profiles from the current state, without random external
arrivals. The named constants are:

```python
GREEN_CAPACITY = 6
COORDINATION_BONUS = 4
SPILLBACK_PENALTY = 2
```

`build_payoffs(state)` returns `(payoff_A, payoff_B)`. Each is a 2x2 NumPy
array whose rows are A's action and whose columns are B's action, both ordered
`("NS", "EW")`.

For a profile `(a_A, a_B)`:

1. B acts first in the deterministic accounting. If `a_B = NS`,
   `served_B_NS = min(B.NS, 6)`. B can then receive
   `received_B = min(road_occupancy, 6, max(0, B_queue_capacity - (B.NS - served_B_NS)))`
   vehicles from the road. If `a_B = EW`, `served_B_EW = min(B.EW, 6)` and
   `received_B = 0`.
2. Let `road_after_B = road_occupancy - received_B`. If `a_A = NS`, A requests
   `requested_A = min(A.NS, 6)` and transfers
   `transferred_A = min(requested_A, max(0, road_capacity - road_after_B))`.
   The blocked vehicles are `blocked_A = requested_A - transferred_A`, and they
   remain in A.NS as spillback. If `a_A = EW`, A serves
   `served_A_EW = min(A.EW, 6)` and transfers nothing.
3. Coordination is `4` when both actions are `NS` and
   `(transferred_A > 0 or received_B > 0)`. Otherwise it is `0`.
4. The payoffs are:

```text
payoff_A = served_A_EW + transferred_A + coordination - 2 * blocked_A
payoff_B = served_B_NS + served_B_EW + received_B + coordination
```

A is credited for local EW service, successful NS transfers and coordination,
and is penalised for blocked NS vehicles. B is credited for local service,
vehicles received from the road and coordination. Only vehicle movements that
actually happen in the modelled step contribute to the payoff.

### 3.2 Shared example

The agreed shared state is:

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

**Combined payoffs `(A, B)`**

| A \ B | NS       | EW      |
|-------|----------|---------|
| NS    | (10, 8)  | (0, 5)  |
| EW    | (4, 4)   | (4, 5)  |

The three main profiles check as follows:

- **`(NS, NS)`:** B serves 2 vehicles from B.NS and receives 2 from the road.
  A transfers all 6 requested vehicles. Because actual NS progression occurs,
  coordination is 4. Thus A earns `6 + 4 = 10` and B earns `2 + 2 + 4 = 8`.
- **`(NS, EW)`:** B serves 5 vehicles from B.EW and receives nothing from the
  road. The road still holds 2 vehicles, leaving space for only 4 of A's 6
  requested transfers. Two vehicles are blocked, so A earns
  `4 - 2 * 2 = 0`, while B earns 5.
- **`(EW, EW)`:** A serves 4 and B serves 5. No NS vehicle progresses, so
  coordination is 0 and the payoffs are `4` and `5`.

The remaining profile completes the matrices:

- `(EW, NS)`: B receives 2 and earns `2 + 2 = 4` without coordination, while
  A serves 4 EW vehicles and earns 4.

### 3.3 Game-theoretic interpretation

For this shared state, neither action is strictly dominated. The pure Nash
equilibria are `(NS, NS)` and `(EW, EW)`. The mixed Nash equilibrium has
`P(A plays NS) = 0.25` and `P(B plays NS) = 0.4`. If A moves first and B
observes, backward induction selects `(NS, NS)`.

These conclusions belong to the shared state only. Other queue and road
configurations can change the payoff matrices and the equilibria. The
controller therefore computes the matrices and equilibrium dynamically from
the current state instead of reusing the shared-example solution.


## 4. Dominance, Iterated Elimination and Best Response

### 4.1 Dominance

#### 4.1.1 Definition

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

#### 4.1.2 Payoff matrices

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

#### 4.1.3 Shared example: no dominance

For A, `"NS"` gives 10 against B's `"NS"` but 0 against B's `"EW"`, while
`"EW"` gives 4 against both. Neither row is strictly better against every
column. For B, `"NS"` gives 8 against A's `"NS"` but 4 against A's `"EW"`,
while `"EW"` gives 5 against both; again neither column strictly dominates the
other. Therefore:

```text
A: no strictly dominated pure action
B: no strictly dominated pure action
```

#### 4.1.4 Additional dominance state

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

#### 4.1.5 State dependence

Dominance is not a property of the game alone; it depends on the current
queue and road state. The shared example has no strictly dominated action,
whereas the dominance state has `"NS"` strictly dominated for both players.
If only EW queues are non-empty, `"NS"` is strictly dominated by `"EW"` for
both players; if only NS queues are non-empty, the reverse holds and `"EW"` is
strictly dominated by `"NS"`. The implementation therefore computes dominance
dynamically for each state and does not special-case `"RED"` or assume a
permanently dominated action.

### 4.2 Iterated Elimination of Strictly Dominated Strategies (IESDS)

#### 4.2.1 Algorithm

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

#### 4.2.2 Shared example: no elimination

On the shared example neither player has a strictly dominated action, so
IESDS removes nothing:

```text
Surviving actions: A = {NS, EW}, B = {NS, EW}
Elimination order: none
Reduced payoff matrices: unchanged (2x2)
```

#### 4.2.3 Dominance test state: termination at 1×1

On the dominance state both players' `"NS"` is strictly dominated by `"EW"`.
IESDS removes both in the first round:

| Round | Player | Eliminated | Dominated by |
|-------|--------|------------|--------------|
| 1 | A | `"NS"` | `"EW"` |
| 1 | B | `"NS"` | `"EW"` |

The surviving actions are `A = {"EW"}`, `B = {"EW"}` and the reduced payoff
matrices are the 1×1 games `[[5]]` for A and `[[5]]` for B, i.e. the unique
surviving profile `(EW, EW)`.

#### 4.2.4 Multi-round elimination

Elimination can require more than one round. For example, with
`payoff_A = [[0, 0], [5, 5]]` and `payoff_B = [[5, 0], [0, 5]]`, A's `"NS"`
is strictly dominated by `"EW"` in round 1 and is removed. In the reduced
1×2 game B's `"NS"` then becomes strictly dominated by `"EW"`, so it is
removed in round 2. The process terminates at the 1×1 profile `(EW, EW)`.
The implementation returns the surviving actions, reduced payoff matrices,
and elimination order for every state dynamically.

### 4.3 Best Response

#### 4.3.1 Definition and algorithm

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

#### 4.3.2 Shared example best responses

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

#### 4.3.3 Ties and state dependence

If two actions give the same maximum payoff against an opponent action, both
are returned; for example, with constant payoff matrices every action is a
best response. On the dominance test state, both players' best response is
`"EW"` against every opponent action. On an NS-only state, both players' best
response is `"NS"`. As with dominance, best responses are computed dynamically
from the state-dependent payoff matrices.

#### 4.3.4 Relationship to Nash equilibrium

A pure Nash equilibrium is exactly a profile `(a*, b*)` in which `a*` is a
best response to `b*` and `b*` is a best response to `a*`. On the shared
example the best-response table confirms the two pure Nash equilibria
`(NS, NS)` and `(EW, EW)`: against `"NS"`, both players best-respond with
`"NS"`; against `"EW"`, both best-respond with `"EW"`. The dominance and IESDS
analysis likewise leaves both actions in the shared example but reduces the
dominance test state to `(EW, EW)`.

#### 4.3.5 Implementation and tests

The three modules are implemented in `traffic/game_theory/dominance.py`,
`traffic/game_theory/iesds.py`, and
`traffic/game_theory/best_response.py`, with detailed methodology in
`docs/methodology.md`. Tests in `tests/test_game_theory.py` cover the shared
example, the additional dominance state, EW-only and NS-only states,
strict-vs-equal payoffs, best-response ties, multi-round IESDS ending at 1×1,
and rejection of `"RED"`/3×3 assumptions.


## 5. System Design and Pure Nash Equilibrium

### 5.1 System Design

#### 5.1.1 Overview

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

#### 5.1.2 State, actions and physical model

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

#### 5.1.3 Payoff structure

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

#### 5.1.4 Agreed interfaces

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

#### 5.1.5 Experiment design and reproducibility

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

### 5.2 Pure Nash Equilibrium

#### 5.2.1 Definition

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

#### 5.2.2 Computation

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

#### 5.2.3 Shared example (updated two-action design)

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

#### 5.2.4 State dependence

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

#### 5.2.5 Implementation and verification

The implementation is in `traffic/game_theory/pure_nash.py`, with the aligned
two-action payoff builder and profile evaluator in
`traffic/game_theory/normal_form.py`. Tests in `tests/test_pure_nash.py` verify
the shared-example matrices and profile outcomes, coordination only on actual
NS progression (never EW/EW), spillback/backpressure cases, the dominance state
matrices, both pure equilibria, state-dependent equilibria, a game with no pure
equilibrium, tolerance handling, validation, and rejection of `"RED"`/3×3
inputs.


## 6. Mixed Strategies and Mixed Nash Equilibrium

### 6.1 Mixed Strategies

#### 6.1.1 Definition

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

#### 6.1.2 Expected payoff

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

#### 6.1.3 Validation and two-action assumptions

Only 2×2 matrices and actions exactly `("NS", "EW")` are accepted. Passing
`"RED"`, a 3×3 matrix, a non-finite payoff or a negative tolerance raises
`ValueError`. Because both actions remain available at every state, the mixed
analysis does not special-case `"RED"` or assume a permanently dominated
action; probabilities and payoffs are computed dynamically.

### 6.2 Mixed Nash Equilibrium

#### 6.2.1 Indifference conditions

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

#### 6.2.2 Shared example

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

#### 6.2.3 No-interior cases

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


## 7. Extensive Form, Beliefs and Learning Agents

### 7.1 Extensive Form

#### 7.1.1 From normal form to extensive form

The live simulation is a simultaneous-move game: both intersections observe
the current state and choose `"NS"` or `"EW"` at the same time. To analyse the
strategic effect of moving first, `traffic/agents/sequential.py` represents
the *sequential* version of the same two-action normal-form game. It uses the
state-dependent 2×2 payoff matrices from `build_payoffs(state)` rather than
hard-coding the shared example, and actions are exactly `("NS", "EW")` — no
`"RED"` and no 3×3 game.

By default A (upstream) moves first and B (downstream) observes A's action
before choosing. The extensive-form tree is built as follows:

- Root: a decision node for the first mover (A) with two branches, `"NS"` and
  `"EW"`.
- After each first-mover action: a decision node for the second mover (B)
  with two branches, `"NS"` and `"EW"`.
- Leaves: the four terminal action profiles `(a_A, a_B)` with both players'
  payoffs from the normal-form matrices.

In code, decision nodes have `type == "decision"`, `player` and `children`
keyed by action; terminal nodes have `type == "terminal"`, `actions ==
(action_A, action_B)`, `profile` and both payoffs. `build_extensive_form`
returns this tree, and `backward_induction` solves it. Both accept
`first_mover="A"` (default) or `first_mover="B"` for the reversed order.

#### 7.1.2 Backward induction

Backward induction solves each subgame from the leaves upward:

1. At every second-mover decision node, the second mover chooses the action
   maximizing its payoff given the first mover's action:
   `BR_B(a_A) = argmax_{a_B} payoff_B[a_A, a_B]`.
   All tied best responses within tolerance are reported, with deterministic
   selection in `("NS", "EW")` order.
2. The first mover compares the resulting payoff from each branch,
   `payoff_A[a_A, BR_B(a_A)]`, and chooses the maximizing action (same tie
   rule).
3. For `first_mover="B"` the roles are reversed: A best-responds at each B
   node and B chooses the best resulting branch.

The result of `backward_induction(payoff_A, payoff_B, actions=("NS", "EW"),
tol=1e-9, first_mover="A")` contains:

- `first_mover`, `second_mover`;
- `outcome` as `(action_A, action_B)`, plus `actions`/`profile` dicts;
- `path` as `[(player, action), ...]` and `action_path` in move order;
- `payoff_A`, `payoff_B` and `payoffs` dict;
- `best_responses` giving the second mover's full best-response list at each
  first-mover action node;
- `first_mover_best_actions`, the extensive-form `tree`, and an explanatory
  `note`.

`backward_induction_from_state(state)` calls `build_payoffs(state)` and then
runs backward induction, so outcomes adapt to queues, road occupancy and
capacities. Aliases include `solve_sequential_game`, `sequential_nash`,
`extensive_form`, `extensive_form_game`, `game_tree` and
`solve_extensive_form`.

#### 7.1.3 Shared example (A moves first, B observes)

From the shared state

```python
shared_state = {
    "A": {"NS": 6, "EW": 4},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 2,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}
```

the payoff matrices are

```text
payoff_A = [[10, 0], [4, 4]]      payoff_B = [[8, 5], [4, 5]].
```

**B's subgames:**

| A's action | B's payoff from NS | B's payoff from EW | B's best response |
|------------|--------------------|--------------------|-------------------|
| `NS`       | 8                  | 5                  | `NS`              |
| `EW`       | 4                  | 5                  | `EW`              |

**A's root decision:**

| A's action | B's best response | A's resulting payoff |
|------------|-------------------|----------------------|
| `NS`       | `NS`              | 10                   |
| `EW`       | `EW`              | 4                    |

A compares 10 from `"NS"` with 4 from `"EW"` and chooses `"NS"`. Backward
induction therefore gives:

```text
outcome   = ("NS", "NS")
path      = [("A", "NS"), ("B", "NS")]
payoffs   = {"A": 10, "B": 8}
best_responses = {"B": {"NS": ["NS"], "EW": ["EW"]}}
```

This is the same profile as the highest-joint-payoff pure Nash equilibrium of
the simultaneous game, but the reasoning is sequential: B's credible response
after each A action determines A's incentive. With B moving first on the same
state, A best-responds with `"NS"` after `"NS"` and `"EW"` after `"EW"`; B
prefers `"NS"` (8 vs 5), so the outcome is still `(NS, NS)`.

#### 7.1.4 State dependence, arbitrary matrices and ties

Because the tree is built from `build_payoffs(state)`, the sequential outcome
changes with the traffic state. On the dominance test state
(`A = {"NS": 0, "EW": 5}`, `B = {"NS": 2, "EW": 5}`,
`road_occupancy = 0`, `road_capacity = 4`, `B_queue_capacity = 4`), both
players' `"NS"` is strictly dominated and backward induction gives
`(EW, EW)` with payoffs `(5, 5)`. When only EW queues are non-empty the
outcome is `(EW, EW)`; when only NS queues are non-empty it is `(NS, NS)`.

`backward_induction` also accepts arbitrary valid 2×2 matrices. For example,
with `payoff_A = [[0, 1], [5, 4]]` and `payoff_B = [[1, 0], [0, 1]]`, B chooses
`"NS"` after A `"NS"` and `"EW"` after A `"EW"`; A gets 0 from `"NS"` and 4
from `"EW"`, so the outcome is `(EW, EW)`. When multiple best responses tie
within `tol`, all are listed in `best_responses`/`first_mover_best_actions`
and the first action in `("NS", "EW")` order is selected deterministically;
the note states that the player is indifferent. `"RED"`, 3×3 matrices,
non-finite payoffs and negative tolerances raise `ValueError`.

### 7.2 Beliefs

#### 7.2.1 Distribution over `{"NS", "EW"}`

An agent's belief about its neighbour's action is a probability distribution
over exactly two actions:

```text
b = {"NS": p_NS, "EW": p_EW},   p_NS + p_EW = 1,   0 <= p_NS, p_EW <= 1.
```

Internally the belief stores `p_NS` and derives `p_EW = 1 - p_NS`, so every
update remains a valid distribution. There is no `"RED"` key. Validation
functions enforce finite probabilities in `[0, 1]`, distributions summing to
1, and actions in `{"NS", "EW"}`.

`traffic/agents/beliefs.py` provides `Belief` for one distribution and
`Beliefs` for the two independent beliefs in the system:

- `Beliefs.A` / `Beliefs.A_about_B`: A's belief about B's action.
- `Beliefs.B` / `Beliefs.B_about_A`: B's belief about A's action.

The two beliefs are independent objects: updating or resetting one does not
alter the other, and the manager updates both every step after observing the
simultaneous actions `{"A": action_A, "B": action_B}`.

#### 7.2.2 Update rule

After observing the neighbour's action, the agent updates its belief using
exponential smoothing (a recursive Bayesian-style update with forgetting):

```text
p_new(NS) = (1 - alpha) * p_old(NS) + alpha * 1[observed == "NS"]
p_new(EW) = 1 - p_new(NS)
```

where `alpha` in `(0, 1]` is the learning rate. Larger `alpha` reacts faster
to the latest observation; smaller `alpha` gives more weight to history. The
convex combination stays in `[0, 1]` automatically, never divides by zero and
keeps the distribution summing to 1. For example, with `alpha = 0.25` and
initial belief `{"NS": 0.5, "EW": 0.5}`, observing `"NS"` gives
`{"NS": 0.625, "EW": 0.375}`, and observing `"EW"` gives
`{"NS": 0.375, "EW": 0.625}`. With `alpha = 1` the belief jumps directly to
the observed action.

`Belief.update(observed_action, alpha=None)` (alias `observe`) returns the new
distribution and increments the `updates` counter every call;
`Beliefs.update(actions, info=None)` (aliases `observe`, `update_from_step`)
validates the simultaneous action dict, updates A from B's action and B from
A's action, increments `steps`, and returns both updated distributions. `info`
is accepted for environment interface compatibility. `reset()` restores the
initial prior and counters.

#### 7.2.3 Independence and per-step updates

`Beliefs.update({"A": "NS", "B": "EW"})` with `alpha = 0.2` and prior 0.5
produces:

- A observes B `"EW"`: `p_NS = 0.8 * 0.5 + 0.2 * 0 = 0.4`, so A's belief is
  `{"NS": 0.4, "EW": 0.6}`.
- B observes A `"NS"`: `p_NS = 0.8 * 0.5 + 0.2 * 1 = 0.6`, so B's belief is
  `{"NS": 0.6, "EW": 0.4}`.

A second identical step gives A `p_NS = 0.32` and B `p_NS = 0.68`, showing
that both beliefs update on every step and remain valid distributions.
Invalid probabilities, invalid `alpha`, `"RED"` actions, missing/extra action
keys and non-dict info raise `ValueError`.

### 7.3 Agents and Learning

#### 7.3.1 Intelligent agent design

`traffic/agents/agents.py` implements `IntelligentAgent(intersection,
alpha=0.2, initial_prob_ns=0.5, seed=None, epsilon=0.0)` for intersection A
or B. Each agent owns a `Belief` about its neighbour's action and makes a
decision from the current state and that belief only.

For the current state, `build_payoffs(state)` returns `payoff_A` and
`payoff_B`. The agent computes expected action values:

- For A, against its belief `q = P(B plays NS)`:

```text
V_A(NS) = q * payoff_A[NS, NS] + (1 - q) * payoff_A[NS, EW]
V_A(EW) = q * payoff_A[EW, NS] + (1 - q) * payoff_A[EW, EW]
```

- For B, against its belief `p = P(A plays NS)`:

```text
V_B(NS) = p * payoff_B[NS, NS] + (1 - p) * payoff_B[EW, NS]
V_B(EW) = p * payoff_B[NS, EW] + (1 - p) * payoff_B[EW, EW]
```

These matrices already include the spillback penalty (`-2` per blocked A NS
vehicle) and the coordination bonus (`+4` only for actual successful NS
progression), so the agent accounts for both contexts when evaluating actions.
The agent chooses the action with the higher expected payoff. Ties are broken
by queue pressure: A compares `A.NS` with `A.EW`; B compares `B.NS` plus
`road_occupancy` (extra NS pressure from vehicles on the connecting road) with
`B.EW`.

On the shared example with uniform beliefs, A's values are `NS = 5`,
`EW = 4` and B's values are `NS = 6`, `EW = 5`, so both agents choose `"NS"`.
On the dominance state both choose `"EW"`; on an EW-only state both choose
`"EW"`; on an NS-only state both choose `"NS"`.

#### 7.3.2 Simultaneous and independent decisions

The live simulation is simultaneous. `IntelligentAgent.choose(state)` (aliases
`choose_action`, `act`) uses only the current state and the agent's own
belief. It never reads the neighbour's same-step action and never modifies
beliefs. Belief updates happen only afterwards in `observe(...)`, once the
environment step's simultaneous actions are available.

`SimultaneousAgents(alpha=0.2, initial_prob_ns=0.5, seed=None,
epsilon=0.0)` wraps one A agent and one B agent and exposes the agreed
controller interface `choose(state) -> {"A": action_A, "B": action_B}` plus
`observe(actions, info=None)` for post-step learning. Both agents receive the
same pre-step state and their own beliefs; calling A's `choose` does not
affect B's belief or choice, and reversing the order of independent choices
produces the same actions. Module helpers `choose_simultaneously(agent_A,
agent_B, state)` and `update_agents(agent_A, agent_B, actions, info=None)`
provide the same validated behaviour.

#### 7.3.3 Seeded mixed/randomized decisions

`epsilon` in `[0, 1]` is an optional exploration rate. With probability
`epsilon` the agent samples uniformly from `{"NS", "EW"}` using a seeded
NumPy RNG (`numpy.random.default_rng(seed)`); otherwise it follows the
expected-payoff best response. Fixed seeds reproduce identical action
sequences, and `reset()` restores the initial belief and RNG stream. The
default `epsilon = 0.0` gives deterministic best-response behaviour. In
`SimultaneousAgents`, a single seed is split into two independent child seeds
via `numpy.random.SeedSequence` so both agents' randomized streams are
reproducible.

#### 7.3.4 Learning

After each step, the agent updates its belief about the neighbour's action
using the smoothing rule from Section 7.2. `IntelligentAgent.observe(...)`
(aliases `update`, `learn`) accepts either the neighbour's action string or
the simultaneous `{"A": ..., "B": ...}` dict and optional `info` dict, updates
the belief and increments the update counter. Learning changes decisions in
the expected direction: on the shared example A chooses `"NS"` while
`P(B NS) > 0.4` and switches to `"EW"` after repeatedly observing B play
`"EW"`; B chooses `"NS"` while `P(A NS) > 0.25` and switches to `"EW"` after
repeatedly observing A play `"EW"`.

The simulation's `LearningController` in
`traffic/simulation/controllers.py` uses the same independent belief-smoothing
logic for the learning baseline, with beliefs updated only after the
simultaneous environment step. In the current reference-environment results
(500 steps, 20 seeds; see the simulation-results section), learning is
competitive with the static game-theoretic controller: it has lower average
queues on Heavy (324.43 vs 365.44) and Uneven (175.18 vs 213.19), slightly
higher exits on Uneven (3305.6 vs 3280.4), and a small number of spillback
events on Heavy/Uneven. Because payoffs are state-dependent and arrivals are
random, realized action frequencies differ from the static shared-example
mixed equilibrium; the learning controller adapts to the neighbour's observed
behaviour over time.


## 8. Simulation Results and Performance Analysis

### 8.1 Controllers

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

### 8.2 Experimental setup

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

The experiment runner uses the implemented `TrafficEnvironment` and seeded
`PoissonArrivalGenerator` by default, and still accepts an optional
`environment_factory` for tests or dependency injection. The results below
were generated with the real environment via
`python main.py --steps 500 --seeds 20` and stored in `results/data/`.

### 8.3 Results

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

Figures are generated under `results/figures/`:

![Average waiting time (not tracked)](../results/figures/average_waiting_time.png)

![Average queue length by scenario and controller](../results/figures/queue_length.png)

![Total network exits by scenario and controller](../results/figures/throughput.png)

![Composite performance comparison](../results/figures/performance_comparison.png)

Additional game-theory concept visualizations are generated by
`traffic/game_theory/plots.py` under `results/figures/`:

![Normal form payoff matrix and pure Nash equilibria](../results/figures/normal_form_pure_nash.png)

![Extensive form game tree and backward induction SPNE](../results/figures/extensive_form_tree.png)

![Best responses and mixed-strategy Nash equilibrium](../results/figures/best_response_mixed_nash.png)

![Dominance and IESDS elimination](../results/figures/dominance_iesds.png)

![Belief evolution and learning dynamics](../results/figures/beliefs_learning_dynamics.png)

![Strategic regime map across upstream queue states](../results/figures/game_theory_regimes.png)

### 8.4 Discussion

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

### 8.5 Limitations

- Individual vehicle waiting times are not tracked, so average waiting time is
  unavailable rather than estimated.
- `build_payoffs` is a myopic one-step deterministic game without random
  arrivals; the controllers do not solve the full dynamic stochastic game.
- The results reported here were generated with `TrafficEnvironment` and the
  fixed 20 seeds; re-running `python main.py` reproduces them.
- Capacities are fixed (`GREEN_CAPACITY = 6`); no yellow/clearance intervals,
  turning movements, B→A traffic or other connections are modelled.
- Results are averaged over 20 seeds; more seeds would tighten confidence
  intervals.

### 8.6 Tests

`tests/test_simulation.py` covers the shared-example mixed probabilities
(`P(A NS) = 0.25`, `P(B NS) = 0.4`), probability validation and rejection of
`"RED"`/3×3 inputs, no-interior cases (dominant actions, zero denominators,
boundary probabilities), matching pennies, fixed-time determinism, seeded
random reproducibility and uniformity, only two actions returned, controller
validation/factory, environment transfer/receipt accounting and EW/EW zero
coordination, default real-environment integration and factory injection,
experiment smoke tests, fixed-seed CSV determinism, required CSV columns
including the new metrics, saved CSV files, 20-seed row counts and end-to-end
pipeline execution.


## 9. Conclusion

This project modelled two neighbouring intersections, A (upstream) and B
(downstream), as independent agents choosing simultaneously between `"NS"`
and `"EW"` in a state-dependent two-action game. The updated two-action design
removed `"RED"` and 3×3 assumptions everywhere, and the physical model
captures queues at both intersections, a limited-capacity A→B NS connecting
road, separate B NS queue capacity, Poisson arrivals, spillback, backpressure
and coordination only for actual successful NS progression (never for EW/EW).

On the game-theory side, the shared example illustrates the complete analysis
chain:

- **Normal form:** `payoff_A = [[10, 0], [4, 4]]`,
  `payoff_B = [[8, 5], [4, 5]]`.
- **Dominance/IESDS/best response:** no action is strictly dominated on the
  shared example; best responses are `NS` after `NS` and `EW` after `EW` for
  both players.
- **Pure Nash:** `(NS, NS)` and `(EW, EW)`.
- **Mixed Nash:** `P(A plays NS) = 0.25` (`EW = 0.75`) and
  `P(B plays NS) = 0.4` (`EW = 0.6`), with no-interior cases handled safely.
- **Sequential play:** with A moving first and B observing, backward
  induction gives `(NS, NS)` with payoffs `(10, 8)`; with B first the outcome
  is also `(NS, NS)`.
- **Beliefs and learning:** independent beliefs over `{"NS", "EW"}` update
  every step with a documented smoothing rule, and agents make independent
  simultaneous choices with optional seeded exploration.

On the simulation side, all four controllers were compared on Light, Heavy
and Uneven scenarios over 20 fixed seeds. Game-theoretic and learning
controllers outperform fixed-time and random baselines on Light and Uneven
(higher exits and coordination, lower queues, near-zero spillback), while
fixed-time wins Heavy because the myopic game-theoretic controller repeatedly
selects `(NS, NS)` and starves EW queues. Random control performs worst with
substantial spillback. Average waiting time remains unavailable because
individual vehicle waiting times are not tracked.

The main limitations are the myopic one-step payoff model, fixed capacity, and
absence of individual vehicle tracking. Future work could wire the standalone
agent classes directly into the experiment runner (which uses the implemented
`TrafficEnvironment` and learning controller), add per-vehicle waiting times
and richer signal phases (e.g. clearance intervals), and extend the analysis to
dynamic or repeated stochastic games with learned strategies.
Overall, the project demonstrates how normal-form, mixed, sequential and
belief-based game theory can be combined with a reproducible traffic
simulation to compare intelligent control against fixed-time and random
baselines.


## Appendix A. Implementation and Verification

The implementation is split across the following modules:

- `traffic/game_theory/normal_form.py`: state validation, deterministic
  profile evaluation and `build_payoffs`.
- `traffic/environment/traffic_generator.py`: seeded Poisson arrival
  generation for Light, Heavy and Uneven.
- `traffic/environment/environment.py`: queue and road dynamics, simultaneous
  actions, spillback, backpressure, overflow and event accounting.
- `tests/test_environment.py`: tests for the shared payoffs, validation,
  conservation, capacities, spillback, backpressure, coordination, arrival
  scenarios, generator sample validation and seeded 500-step reproducibility.

`traffic/simulation/experiments.py` and `main.py` use `TrafficEnvironment`
and `PoissonArrivalGenerator` by default.
`tests/test_integration.py` exercises the real environment, and
`tests/test_simulation.py` checks that the experiment runner defaults to it
and that a direct real-environment run matches the runner's metrics.

The tests cover the following specific behaviours:

- Road-full spillback leaves blocked vehicles in A.NS and reports the correct
  blocked and spillback counts.
- A full B.NS queue prevents road receipts and causes backpressure.
- A larger configured B queue capacity still acts as a hard cap.
- B.EW never receives from the road, and A.EW never transfers NS vehicles.
- Newly received B.NS vehicles cannot be served again in the same step.
- Invalid actions, including `"RED"`, are rejected without changing state or
  consuming random arrivals.
- Identical seeds reproduce identical arrival streams and complete 500-step
  runs for each scenario.
