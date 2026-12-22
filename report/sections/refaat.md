# Report Sections — Refaat (Member 1)

Draft sections for the final report: **Introduction**, **Environment and
Traffic Generation**, and **Normal-Form Game**, updated for the two-action
design.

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

## 4. Implementation and Verification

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
and `PoissonArrivalGenerator` by default; `ReferenceEnvironment` remains only
as a deprecated compatibility wrapper around `TrafficEnvironment`.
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
