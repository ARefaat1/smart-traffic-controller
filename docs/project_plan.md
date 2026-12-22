# Smart Traffic Control — Project Plan (Updated Two-Action Design)

Five members · Plan updated Tuesday 22 December for the two-action design · Final submission Wednesday 23 December

> This document mirrors the updated GitHub issues #1–#5. The old 3×3 design with
> `"RED"` is superseded: actions are only `"NS"` and `"EW"` everywhere.

## What we are building

Two neighbouring intersections, **A (upstream)** and **B (downstream)**, each
controlled by an independent intelligent agent. Both agents choose
**simultaneously** between exactly two actions: **`NS`** and **`EW`**. There is
no `"RED"` action.

The physical model has four queues (`A.NS`, `A.EW`, `B.NS`, `B.EW`), a
limited-capacity connecting road A→B along NS, a separate B NS receiving-queue
capacity, external Poisson arrivals, one-way A→B NS progression, spillback when
the road is full, and backpressure when B's NS queue is full. There is no B→A
traffic, turning movements, or other connections.

We compare game-theoretic and learning controllers with a fixed-time light and
a random light across three scenarios.

## Payoff rules

Named constants: `GREEN_CAPACITY = 6`, `COORDINATION_BONUS = 4`,
`SPILLBACK_PENALTY = 2`. `build_payoffs(state)` evaluates the deterministic
one-step outcome from the current state without random external arrivals.

For each action profile `(a_A, a_B) in {"NS", "EW"} × {"NS", "EW"}`:

1. **B service and receiving:** if `a_B == "NS"`, serve
   `served_B_NS = min(B.NS, 6)` vehicles from B's NS queue, then receive
   `received_B = min(road_occupancy, 6, max(0, B_queue_capacity - (B.NS - served_B_NS)))`
   from the road into `B.NS`. If `a_B == "EW"`, serve
   `served_B_EW = min(B.EW, 6)` and receive 0.
2. **A action:** let `road_after_B = road_occupancy - received_B`. If
   `a_A == "NS"`, request `requested_A = min(A.NS, 6)`, transfer
   `transferred_A = min(requested_A, max(0, road_capacity - road_after_B))`,
   and `blocked_A = requested_A - transferred_A` remain in `A.NS` as spillback.
   If `a_A == "EW"`, serve `served_A_EW = min(A.EW, 6)` with no NS transfer.
3. **Coordination:** `4` if `a_A == "NS"`, `a_B == "NS"` and
   `(transferred_A > 0 or received_B > 0)`, otherwise `0`. EW/EW never earns
   coordination.
4. **Payoffs:**
   - `payoff_A = served_A_EW + transferred_A + coordination - 2 * blocked_A`
   - `payoff_B = served_B_NS + served_B_EW + received_B + coordination`

## Shared example (two actions)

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

Expected results:

- No action is strictly dominated on the shared example.
- Pure Nash equilibria: `(NS, NS)` and `(EW, EW)`.
- Mixed Nash equilibrium: `P(A plays NS) = 0.25`, `P(B plays NS) = 0.4`.
- Sequential play (A first, B observes): backward induction gives `(NS, NS)`.
- Other queue/road states can produce different results and must be computed
  dynamically.

### Additional dominance test state (issue #2)

```python
dominance_state = {
    "A": {"NS": 0, "EW": 5},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 0,
    "road_capacity": 4,
    "B_queue_capacity": 4,
}
```

Payoffs: A = `[[0, 0], [5, 5]]`, B = `[[2, 5], [2, 5]]`. A's `NS` is strictly
dominated by `EW`, B's `NS` is strictly dominated by `EW`, and IESDS leaves
`(EW, EW)`.

## Traffic scenarios

| Scenario | NS mean arrivals | EW mean arrivals |
|----------|------------------|------------------|
| Light    | 1.0 | 1.0 |
| Heavy    | 2.5 | 2.5 |
| Uneven   | 4.0 | 1.0 |

Arrivals are Poisson-distributed at both intersections by direction and seeded
so the same seed reproduces identical arrival streams and 500-step runs.

## Agreed interfaces

```python
state = {
    "A": {"NS": int, "EW": int},
    "B": {"NS": int, "EW": int},
    "road_occupancy": int,
    "road_capacity": int,
    "B_queue_capacity": int,
}
```

- Validate non-negative integer queues/capacities, `road_occupancy <= road_capacity`,
  `B.NS <= B_queue_capacity`.
- **Actions:** only `"NS"` and `"EW"`, chosen simultaneously for
  `{"A": ..., "B": ...}`; `"RED"` is rejected.
- `build_payoffs(state)` → `(payoff_A, payoff_B)`, two 2×2 arrays in
  `("NS", "EW")` order.
- `controller.choose(state)` → one action per intersection, e.g.
  `{"A": "NS", "B": "EW"}`.
- `env.step(actions)` → `(next_state, arrivals, info)` with event counts for
  arrivals, local service, A→road transfers, road→B receipts, blocked vehicles,
  spillback events, network exits, coordination events/rewards, overflow and
  updated road occupancy. Ordering inside `env.step` is traffic bookkeeping
  only; simultaneous actions are not sequential decisions.
- `experiments.run_experiments(steps=..., seeds=..., output_dir=...)` writes
  `baseline_results.csv`, `game_theory_results.csv`, `learning_results.csv`.
- `metrics.compute_run_metrics(total_queues, step_infos, waiting_times=None)`
  and `metrics.generate_charts(data_dir, figures_dir)`.

### Metrics

- **Total network exits:** only vehicles leaving the network (A.EW service,
  B.EW service, B.NS service); transfers/receipts are not exits.
- **Average queue length:** mean total across the four intersection queues.
- **Average waiting time:** only if individual vehicle waiting times are
  tracked; otherwise reported as unavailable, never fabricated.
- **Successful A→B transfers**, **blocked vehicles**, **spillback events**
  (steps with blocked > 0), and **coordination events/rewards** for actual NS
  progression (EW/EW coordination always zero).
- **Composite performance score** includes exits, transfers, coordination,
  queue length, blocked vehicles, spillback events and waiting time when
  available.

## Tasks for the five members

| Member | Game theory topics | Software tasks |
|--------|--------------------|----------------|
| 1 Refaat | Normal form (`normal_form.py`) | Two-action 2×2 payoff builder; `environment.py` with the seven-step bookkeeping order and conservation; `traffic_generator.py` for the three seeded Poisson scenarios; `tests/test_environment.py`; assemble final report. |
| 2 Motassem | Dominance (`dominance.py`), IESDS (`iesds.py`), best response (`best_response.py`) | Two-action game theory analysis, `tests/test_game_theory.py`, `docs/methodology.md`. |
| 3 Seif (technical lead) | Pure Nash equilibrium (`pure_nash.py`) | Own interfaces and code reviews; integrate `main.py`; build `metrics.py` and all charts for the updated metrics; `tests/test_integration.py`; `README.md`; `docs/results_analysis.md`. |
| 4 Mazen | Mixed strategies and mixed Nash (`mixed_nash.py`) | Two-action mixed Nash; fixed-time and random `controllers.py`; `experiments.py` across all controllers/scenarios/20 seeds; `tests/test_simulation.py`. |
| 5 Kareem Balbaa | Extensive form (`sequential.py`) and beliefs (`beliefs.py`) | Two-action backward induction, beliefs over `{"NS","EW"}`, `agents.py` with independent simultaneous choices and learning, `tests/test_agents.py`. |

Seif leads integration and performance analysis. Each member still writes and
tests their own modules.

## Folder structure

```
smart-traffic-controller/
├── main.py                      # Seif
├── requirements.txt
├── README.md                    # Seif
├── .gitignore
├── traffic/
│   ├── __init__.py
│   ├── environment/
│   │   ├── __init__.py
│   │   ├── environment.py       # Refaat
│   │   └── traffic_generator.py # Refaat
│   ├── game_theory/
│   │   ├── __init__.py
│   │   ├── normal_form.py       # Refaat
│   │   ├── dominance.py         # Motassem
│   │   ├── best_response.py     # Motassem
│   │   ├── iesds.py             # Motassem
│   │   ├── pure_nash.py         # Seif
│   │   └── mixed_nash.py        # Mazen
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── agents.py            # Kareem
│   │   ├── beliefs.py           # Kareem
│   │   └── sequential.py        # Kareem
│   └── simulation/
│       ├── __init__.py
│       ├── controllers.py       # Mazen
│       ├── experiments.py       # Mazen
│       └── metrics.py           # Seif
├── tests/
│   ├── test_environment.py      # Refaat
│   ├── test_game_theory.py      # Motassem (others add cases)
│   ├── test_agents.py           # Kareem
│   ├── test_simulation.py       # Mazen
│   └── test_integration.py      # Seif
├── results/
│   ├── data/
│   │   ├── baseline_results.csv
│   │   ├── game_theory_results.csv
│   │   └── learning_results.csv
│   └── figures/
│       ├── average_waiting_time.png
│       ├── queue_length.png
│       ├── throughput.png
│       └── performance_comparison.png
├── report/
│   ├── final_report.pdf
│   └── figures/
└── docs/
    ├── project_plan.md
    ├── methodology.md
    └── results_analysis.md
```

## Report and submission

| Report section | Owner |
|----------------|-------|
| Introduction, environment, normal form | Refaat |
| Dominance, iterated elimination, best response | Motassem |
| System design, pure Nash equilibrium, performance analysis | Seif |
| Mixed strategies, mixed Nash equilibrium, simulation results | Mazen |
| Extensive form, beliefs, agents and learning, conclusion | Kareem |

The performance analysis compares total network exits, average queue length,
average waiting time where tracked, successful A→B transfers, blocked vehicles,
spillback events and coordination performance. Report what the results show,
even if the game-theory controller does not win every scenario.

Deliverables:

- Project report (PDF)
- Python implementation, with a short README on how to run it
- Simulation results (tables and charts)
- Performance analysis

Every member can explain their part and the updated shared example.
