# Implementation Plan — Environment, Traffic Generator, Tests and Report Draft

Owner: Refaat

> **Status:** implemented. `TrafficEnvironment` and `PoissonArrivalGenerator`
> are integrated into `experiments.py`/`main.py`, the real environment is used
> in integration tests, results/charts are regenerated, and the assembled
> Markdown report and `report/final_report.pdf` are complete. The plan below is
> kept as the original working plan.

This plan covers the remaining two-action work after reviewing `develop`. At
planning time the normal-form module was already implemented, while the
environment, arrival generator and their tests were still placeholders.

## 1. Keep `normal_form.py` unchanged

`traffic/game_theory/normal_form.py` already follows the agreed two-action
contract and reproduces the shared example exactly:

- A's payoffs: `[[10, 0], [4, 4]]`
- B's payoffs: `[[8, 5], [4, 5]]`
- `"RED"` is rejected.

No production changes are planned for this file. `tests/test_environment.py`
will add coverage for the shared matrices, constants, validation and
coordination rules.

## 2. Implement `traffic/environment/traffic_generator.py`

- Define `SCENARIO_MEANS` using the agreed per-intersection, per-direction
  means:

  | Scenario | NS mean | EW mean |
  |----------|---------|---------|
  | Light    | 1.0     | 1.0     |
  | Heavy    | 2.5     | 2.5     |
  | Uneven   | 4.0     | 1.0     |

- Provide `PoissonArrivalGenerator(scenario, seed)` backed by a persistent
  `numpy.random.default_rng` instance.
- Sample in the fixed order `A.NS`, `A.EW`, `B.NS`, `B.EW`.
- Return nested integer arrivals:

  ```python
  {
      "A": {"NS": int, "EW": int},
      "B": {"NS": int, "EW": int},
  }
  ```

- Provide a lower-level function that accepts an existing RNG, so a caller
  cannot accidentally reset the random stream between steps by passing the
  same integer seed repeatedly.
- Validate scenario names and non-negative finite arrival rates.

## 3. Implement `traffic/environment/environment.py`

### Constructor and state handling

- Implement `TrafficEnvironment`.
- Accept the initial state, plus a scenario name and seed.
- Also allow custom arrival rates or an injected arrival generator for
  deterministic tests. If no arrival configuration is supplied, use zero
  arrivals.
- Validate and defensively copy the initial state. `step()` must not mutate
  the caller's previous state.
- Validate both actions before sampling arrivals or changing state, so an
  invalid action such as `"RED"` consumes no RNG and has no side effects.
- Accept actions only as `{"A": "NS" | "EW", "B": "NS" | "EW"}`.

### Step order

Each call to `step(actions)` follows the agreed seven-step traffic-bookkeeping
order:

1. **Generate external arrivals** for A.NS, A.EW, B.NS and B.EW.
2. **Add arrivals to queues.** A.NS, A.EW and B.EW are unbounded. Accept B.NS
   arrivals only into currently free space in B.NS and record excess arrivals
   as `overflow`.
3. **Process B's local service.** If B chooses `"NS"`, serve up to
   `GREEN_CAPACITY = 6` from B.NS. If B chooses `"EW"`, serve up to 6 from
   B.EW.
4. **Receive vehicles from the connecting road.** Only if B chooses `"NS"`,
   move up to `min(road_occupancy, 6, free B.NS space)` from the road into
   B.NS. Newly received vehicles cannot be served again during the same step.
5. **Apply A's action** using road occupancy after step 4:
   - If A chooses `"NS"`, request up to 6 from A.NS, transfer what fits in the
     remaining road capacity, and leave blocked vehicles in A.NS.
   - If A chooses `"EW"`, serve up to 6 from A.EW, transfer no NS vehicles and
     record zero blocked vehicles.
6. **Update and validate the state.** Enforce non-negativity,
   `road_occupancy <= road_capacity` and `B.NS <= B_queue_capacity`.
7. **Return `next_state`, `arrivals` and `info`** with detailed event counts.

The internal ordering is bookkeeping only; the two actions are still chosen
simultaneously.

### Capacity and overflow policy

- `B_queue_capacity` is a hard, fixed cap during a run.
- When B.NS is already full at step 2, new B.NS arrivals are rejected as
  `overflow`, even if B chooses NS and would serve vehicles later in the same
  step. This follows the seven-step order literally.
- Experiments may configure a larger `B_queue_capacity` in the initial state,
  but a genuinely full queue still produces overflow and blocks road receipts.
- `blocked` is reserved for A.NS vehicles that cannot transfer because the
  road is full (spillback). Rejected B.NS arrivals are reported separately as
  `overflow`.
- B.EW service never receives vehicles from the road.

### Conservation

Every step must satisfy:

```text
initial queues + initial road occupancy + arrivals
    = next queues + next road occupancy + network exits + overflow
```

Only local service counts as network exits:

- A.EW service
- B.EW service
- B.NS service

Transfers from A.NS to the road and receipts from the road into B.NS are
internal movements and are not exits.

### `info` fields

Return the counts required by `traffic/simulation/metrics.py`, including:

- `actions`
- `arrivals` and `arrivals_total`
- `served_A_EW`, `served_B_NS`, `served_B_EW`
- `local_service`
- `transfers`
- `received`
- `blocked`
- `spillback_events`
- `network_exits`
- `coordination_events`
- `coordination_reward`
- `overflow`
- `road_occupancy`

Coordination is awarded only when both intersections choose NS and at least
one NS vehicle actually progresses (`transfers > 0` or `received > 0`).

### Waiting-time policy

The environment remains an aggregate queue model and does not track individual
vehicle waiting times. Metrics continue to report waiting time as unavailable
rather than approximating it.

## 4. Implement `tests/test_environment.py`

Test the real environment and traffic generator against:

- The shared-example payoff matrices and rejection of `"RED"`.
- State and action validation, including no state or RNG changes after invalid
  actions.
- Per-step vehicle conservation and all capacity/non-negativity bounds.
- Road-full spillback, with blocked vehicles remaining in A.NS.
- B-queue-full backpressure and overflow accounting.
- Larger configured capacities still acting as hard caps.
- B.EW receiving zero from the road.
- A.EW serving locally and transferring zero NS vehicles.
- B.NS serving, receiving, and not re-serving newly received vehicles in the
  same step.
- Coordination events only for actual NS progression.
- Simultaneous action handling.
- All three arrival scenario definitions.
- Identical arrival streams and full traces across repeated 500-step runs with
  the same seed and scenario.
- Different seeds producing different traces.



## 5. Report drafts

Create two Markdown files:

- `report/sections/refaat.md`
  - Introduction
  - Environment and traffic-generator design
  - Normal-form game, payoff rules, shared example and verification

- `report/final_report.md`
  - Overall report scaffold
  - Links or summaries of completed owner material
  - Clearly marked placeholders for other owners' sections and pending
    simulation results

Do not create `report/final_report.pdf` until teammate sections and real
500-step simulation results are available. No results or conclusions should be
fabricated.

## 6. Verification

1. Run the environment tests directly:
   ```bash
   python -m pytest tests/test_environment.py -q
   ```
2. Install project dependencies and run the full suite:
   ```bash
   python -m pip install -r requirements.txt
   python -m pytest -q
   ```
3. Re-run `main.py` after the remaining owner modules and results exist, then
   replace report placeholders with real results and assemble the final PDF.
