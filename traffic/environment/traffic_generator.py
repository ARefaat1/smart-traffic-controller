"""Poisson arrival generator for the three traffic scenarios.

Owner: Refaat

Scenarios (starting average arrivals per step, to be tuned in testing):
    Light  : NS 1.0, EW 1.0
    Heavy  : NS 2.5, EW 2.5
    Uneven : NS 4.0, EW 1.0

Arrivals are random (Poisson) and capacities are fixed.
The same seed must give the same 500-step run.
"""

# TODO(Refaat): implement seeded Poisson arrival generation for all scenarios.
