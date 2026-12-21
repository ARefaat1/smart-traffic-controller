# Smart Traffic Control — Project Plan

Five members · Plan written Monday 21 December · Final submission Wednesday 23 December

## What we are building

Two neighbouring intersections, A and B, each controlled by an intelligent agent. At every
time step, cars arrive, each agent chooses a signal, queues shrink or grow, and each agent
learns how its neighbour tends to behave. We compare this system with a fixed-time light
and a random light.

Each agent has three actions: **NS green**, **EW green**, or **All red**. An agent's payoff
is the number of cars it clears, plus a coordination bonus of 4 if both agents choose the
same direction (a "green wave"). All red always pays −2, so it is a strictly dominated
strategy.

## Queue model

Each of the four queues (NS and EW at A and B) is updated once per time step:

```
Q_{t+1} = max(0, Q_t + A_t - C_t)
```

- `Q_t` is the current queue and `A_t` is the number of newly arriving cars.
- `C_t` is the clearing capacity: 6 cars for the green direction and 0 for a red one.
- The cars actually cleared are `min(Q_t + A_t, C_t)`, so an almost empty queue is not
  over-counted.

For example, a queue of 10 with 3 arrivals and capacity 6 becomes
`max(0, 10 + 3 - 6) = 7`.

Arrivals are random (Poisson) and capacities are fixed. Starting average arrivals per step,
to be tuned in testing:

| Scenario | NS  | EW  |
|----------|-----|-----|
| Light    | 1   | 1   |
| Heavy    | 2.5 | 2.5 |
| Uneven   | 4   | 1   |

Agents choose before they see the new arrivals, so payoffs use `min(Q_t, 6)` from the
current queue. Add more complex traffic behaviour only if time permits.

## Shared example

Everyone tests their code on this case. Cars that can be cleared: A has 6 (NS) and 4 (EW);
B has 3 (NS) and 5 (EW). Payoffs are (A, B).

| A \ B    | NS       | EW      | All red  |
|----------|----------|---------|----------|
| NS       | 10, 7    | 6, 5    | 6, −2    |
| EW       | 4, 3     | 8, 9    | 4, −2    |
| All red  | −2, 3    | −2, 5   | −2, −2   |

Expected results:

- Iterated elimination removes All red for both agents.
- The pure Nash equilibria are (NS, NS) and (EW, EW).
- In the mixed equilibrium, A plays NS with probability 0.75 and B plays NS with
  probability 0.25.
- If A moves first and B observes, backward induction gives (NS, NS).

These results belong to this example. Other queue sizes can give different equilibria, so
the code must calculate them each time.

## Agreed interfaces

Agree on these first — fixing how the files talk to each other:

- A **state** is the queue lengths, for example
  `{"A": {"NS": 6, "EW": 4}, "B": {"NS": 3, "EW": 5}}`.
- **Actions** are the strings `"NS"`, `"EW"` and `"RED"`.
- `build_payoffs(state)` returns two 3×3 arrays, one for A and one for B.
- `controller.choose(state)` returns one action for each intersection.
- `env.step(actions)` applies the queue update and returns the new state, arrivals and
  cars cleared.

With these fixed, nobody has to wait for anyone else. Use the shared example until the
real modules are ready.

## Tasks for the five members

All nine required topics are shared out below. Each member applies their own topics in
code, explains them in the report, and takes a share of the software work.

| Member | Game theory topics | Software tasks | Done when |
|--------|--------------------|----------------|-----------|
| 1 Refaat | Normal form (`normal_form.py`) | `environment.py` with the queue update, and `traffic_generator.py` for the three scenarios. Assemble the final report. | The example matrix is reproduced, the queue example gives 7, and the same seed gives the same 500-step run. |
| 2 Motassem | Dominance (`dominance.py`), iterated elimination of strictly dominated strategies (`iesds.py`) and best response (`best_response.py`) | Game theory tests for these modules (`test_game_theory.py`) and `methodology.md` | All red is removed and the best responses match the shared example. |
| 3 Seif (technical lead) | Pure Nash equilibrium (`pure_nash.py`) | Own the module interfaces and code reviews, manage the repository, integrate everything (`main.py`), build `metrics.py` and all charts, add `test_integration.py`, write the README and `results_analysis.md` | Both pure equilibria are found, and one command runs the simulation and produces every metric and chart. |
| 4 Mazen | Mixed strategies and mixed Nash equilibrium (`mixed_nash.py`) | `controllers.py` (fixed-time and random) and `experiments.py` (all controllers, all scenarios, 20 seeds), with `test_simulation.py` | The probabilities 0.75 and 0.25 are reproduced, cases with no interior mixed equilibrium are handled, and the result CSV files are saved. |
| 5 Kareem Balbaa | Extensive form (`sequential.py`) and beliefs (`beliefs.py`) | Intelligent agent class with decision-making and learning (`agents.py`), with `test_agents.py` | The example tree gives (NS, NS), and beliefs update every step. |

Seif leads integration and performance analysis. Each member still writes and tests their
own modules.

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
│   ├── test_game_theory.py      # Motassem (others add their cases)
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

The performance analysis compares average waiting time, average queue length and cars
cleared. Report what the results show, even if the game theory controller does not win
every scenario.

Deliverables:

- Project report (PDF)
- Python implementation, with a short README on how to run it
- Simulation results (tables and charts)
- Performance analysis

Every member can explain their part and the shared example.
