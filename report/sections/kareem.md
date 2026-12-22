# Report Sections — Kareem Balbaa (Member 5)

Draft sections for the final report: **Extensive Form**, **Beliefs**,
**Agents and Learning**, and **Conclusion**, aligned with the updated
two-action design (actions `"NS"` and `"EW"` only; no `"RED"` action).

## 1. Extensive Form

### 1.1 From normal form to extensive form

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

### 1.2 Backward induction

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

### 1.3 Shared example (A moves first, B observes)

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

### 1.4 State dependence, arbitrary matrices and ties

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

## 2. Beliefs

### 2.1 Distribution over `{"NS", "EW"}`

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

### 2.2 Update rule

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

### 2.3 Independence and per-step updates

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

## 3. Agents and Learning

### 3.1 Intelligent agent design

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

### 3.2 Simultaneous and independent decisions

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

### 3.3 Seeded mixed/randomized decisions

`epsilon` in `[0, 1]` is an optional exploration rate. With probability
`epsilon` the agent samples uniformly from `{"NS", "EW"}` using a seeded
NumPy RNG (`numpy.random.default_rng(seed)`); otherwise it follows the
expected-payoff best response. Fixed seeds reproduce identical action
sequences, and `reset()` restores the initial belief and RNG stream. The
default `epsilon = 0.0` gives deterministic best-response behaviour. In
`SimultaneousAgents`, a single seed is split into two independent child seeds
via `numpy.random.SeedSequence` so both agents' randomized streams are
reproducible.

### 3.4 Learning

After each step, the agent updates its belief about the neighbour's action
using the smoothing rule from Section 2. `IntelligentAgent.observe(...)`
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

## 4. Conclusion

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

The main limitations are the myopic one-step payoff model, fixed capacity,
absence of individual vehicle tracking, and the use of a reference
environment fallback while the dedicated environment/generator module is
still pending. Future work could integrate the real environment module and
wire the agent classes directly into the experiment runner, add per-vehicle
waiting times and richer signal phases (e.g. clearance intervals), and extend
the analysis to dynamic or repeated stochastic games with learned strategies.
Overall, the project demonstrates how normal-form, mixed, sequential and
belief-based game theory can be combined with a reproducible traffic
simulation to compare intelligent control against fixed-time and random
baselines.
