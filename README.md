# Smart Traffic Controller

Game Theory Applications in Intelligent Systems Using Python — two neighbouring
intersections **A** and **B** are controlled by intelligent agents that choose a
signal at every time step, observe queues, and learn how their neighbour tends
to behave. The project compares game-theoretic and learning controllers against
fixed-time and random baselines.

## Game model

Each intersection has three actions: **`NS` green**, **`EW` green**, or
**`RED`** (all red).

- Queue update: `Q_{t+1} = max(0, Q_t + A_t - C_t)`
  - `A_t`: Poisson arrivals for the step
  - `C_t`: clearing capacity — `6` for the green direction, `0` for red
  - Cars actually cleared: `min(Q_t + A_t, C_t)`
- Payoff: cars cleared from the current queue (`min(Q_t, 6)`) plus a
  coordination bonus of `4` if both agents choose the same green direction.
  All red always pays `-2`, so it is strictly dominated.

### Shared example

State: `{"A": {"NS": 6, "EW": 4}, "B": {"NS": 3, "EW": 5}}`

| A \ B    | NS       | EW      | All red  |
|----------|----------|---------|----------|
| NS       | 10, 7    | 6, 5    | 6, −2    |
| EW       | 4, 3     | 8, 9    | 4, −2    |
| All red  | −2, 3    | −2, 5   | −2, −2   |

Expected results: IESDS removes All red; pure Nash equilibria are `(NS, NS)`
and `(EW, EW)`; mixed equilibrium has A playing NS with probability `0.75` and
B playing NS with probability `0.25`; sequential play gives `(NS, NS)`.

### Traffic scenarios

| Scenario | NS  | EW  |
|----------|-----|-----|
| Light    | 1.0 | 1.0 |
| Heavy    | 2.5 | 2.5 |
| Uneven   | 4.0 | 1.0 |

Arrivals are Poisson-distributed and seeded so the same seed reproduces the
same run.

## Game theory topics

| Topic | Module | Owner |
|-------|--------|-------|
| Normal form | `traffic/game_theory/normal_form.py` | Refaat |
| Dominance, IESDS, best response | `dominance.py`, `iesds.py`, `best_response.py` | Motassem |
| Pure Nash equilibrium | `traffic/game_theory/pure_nash.py` | Seif |
| Mixed strategies & mixed Nash | `traffic/game_theory/mixed_nash.py` | Mazen |
| Extensive form & beliefs | `sequential.py`, `beliefs.py` | Kareem Balbaa |
| Intelligent agents & learning | `traffic/agents/agents.py` | Kareem Balbaa |

See `docs/project_plan.md` for the full role breakdown and report ownership.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

With `uv` (optional):

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Dependencies: `numpy`, `matplotlib`, `pytest`.

## Usage

Run the complete pipeline (default: 500 steps, 20 seeds, outputs in
`results/`):

```bash
python main.py
```

Custom run:

```bash
python main.py --steps 500 --seeds 20 --output results
```

Run the tests:

```bash
pytest
```

`main.py` first prints the shared-example payoff matrices and pure Nash
equilibria, then calls the experiment runner to write the three result CSV
files, aggregates them, and generates all four charts. If a teammate module is
still a placeholder, the command stops with a clear error naming the missing
function.

### Implementation status

| Area | Files | Status |
|------|-------|--------|
| Normal form (3×3 shared example) | `traffic/game_theory/normal_form.py` | Implemented |
| Pure Nash equilibrium | `traffic/game_theory/pure_nash.py` | Implemented |
| Metrics & charts | `traffic/simulation/metrics.py` | Implemented |
| Entry-point integration | `main.py` | Implemented |
| Tests (pure Nash, metrics, integration) | `tests/test_pure_nash.py`, `tests/test_metrics.py`, `tests/test_integration.py` | Implemented |
| Environment, generator, controllers, experiments, agents, remaining game theory modules | see `docs/project_plan.md` | Pending teammate branches |

## Agreed module interfaces

- **State:** `{"A": {"NS": 6, "EW": 4}, "B": {"NS": 3, "EW": 5}}`
- **Actions:** `"NS"`, `"EW"`, `"RED"`
- `build_payoffs(state)` → `(payoff_A, payoff_B)`, two 3×3 NumPy arrays in
  `("NS", "EW", "RED")` order.
- `pure_nash(payoff_A, payoff_B, actions=ACTIONS, tol=1e-9)` → list of
  `(action_A, action_B)` tuples.
- `controller.choose(state)` → one action for each intersection.
- `env.step(actions)` → new state, arrivals, and cars cleared.
- `experiments.run_experiments(steps=..., seeds=..., output_dir=...)` → writes
  `baseline_results.csv`, `game_theory_results.csv` and
  `learning_results.csv` into `output_dir`.
- `metrics.generate_charts(data_dir, figures_dir)` → writes the four charts.

### Results CSV schema

Each CSV row represents one simulation run and must contain:

```text
scenario, controller, seed, avg_waiting_time, avg_queue_length, total_cars_cleared
```

- `baseline_results.csv`: fixed-time and random controllers
- `game_theory_results.csv`: game-theory controller(s)
- `learning_results.csv`: learning agent controller

### Metric definitions

- **Average waiting time** = `sum(total queue length over all steps) / total cars cleared`
  (average vehicle-steps waited per cleared car; lower is better).
- **Average queue length** = mean total queue length per step across all four
  queues (lower is better).
- **Cars cleared** = total cars cleared over the run (higher is better).

## Outputs

- `results/data/baseline_results.csv`
- `results/data/game_theory_results.csv`
- `results/data/learning_results.csv`
- `results/figures/average_waiting_time.png`
- `results/figures/queue_length.png`
- `results/figures/throughput.png`
- `results/figures/performance_comparison.png`
- `docs/results_analysis.md` — performance analysis write-up
- `report/sections/seif.md` — draft of Seif's report sections

## Team workflow

Work happens on feature branches created from `develop` and merged through pull
requests; `main` is only updated for releases. Branch naming follows
`issue-<number>/<topic>` (for example `issue-1/normal_form`,
`issue-3/integration`).
