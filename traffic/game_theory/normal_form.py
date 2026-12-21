"""Normal-form game construction.

Owner: Refaat

Agreed interface (docs/project_plan.md):
    build_payoffs(state) returns two 3x3 arrays, one for A and one for B.

Actions: "NS", "EW", "RED" (All red).
Payoff = cars cleared + 4 coordination bonus if both agents choose the
same direction; All red always pays -2.
Payoffs use min(Q_t, 6) from the current queue (agents choose before
seeing new arrivals).

Shared example (clearable cars: A NS=6, EW=4; B NS=3, EW=5):
    A \\ B      NS      EW      RED
    NS      10, 7    6, 5    6, -2
    EW       4, 3    8, 9    4, -2
    RED     -2, 3   -2, 5   -2, -2
"""

# TODO(Refaat): implement build_payoffs(state).
