"""Queue environment for the two neighbouring intersections A and B.

Owner: Refaat

Agreed interface (docs/project_plan.md):
    env.step(actions) applies the queue update and returns
    the new state, arrivals and cars cleared.

Queue model:
    Q_{t+1} = max(0, Q_t + A_t - C_t)
    C_t = 6 for the green direction, 0 for a red direction.
    Cars cleared = min(Q_t + A_t, C_t).
"""

# TODO(Refaat): implement the environment with the queue update.
