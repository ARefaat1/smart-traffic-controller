"""Seeded Poisson arrivals for the Light, Heavy and Uneven scenarios.

The same per-direction mean is used at both intersections. One NumPy RNG is
kept per generator, so repeated samples reproduce a fixed scenario/seed stream.
"""

from __future__ import annotations

from numbers import Real

import numpy as np

SCENARIO_MEANS = {
    "Light": {"NS": 1.0, "EW": 1.0},
    "Heavy": {"NS": 2.5, "EW": 2.5},
    "Uneven": {"NS": 4.0, "EW": 1.0},
}
DEFAULT_RATES = {"NS": 0.0, "EW": 0.0}


def _validate_rates(rates):
    if not isinstance(rates, dict) or set(rates) != {"NS", "EW"}:
        raise ValueError("Arrival rates must contain exactly 'NS' and 'EW'.")

    cleaned = {}
    for direction in ("NS", "EW"):
        value = rates[direction]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"Arrival rate for {direction} must be numeric.")
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError(
                f"Arrival rate for {direction} must be finite and non-negative."
            )
        cleaned[direction] = value
    return cleaned


def _sample_poisson(rng, rates):
    ns, ew = rates["NS"], rates["EW"]
    return {
        "A": {"NS": int(rng.poisson(ns)), "EW": int(rng.poisson(ew))},
        "B": {"NS": int(rng.poisson(ns)), "EW": int(rng.poisson(ew))},
    }


def sample_poisson_arrivals(rng, rates):
    """Validate rates and sample A.NS, A.EW, B.NS, B.EW in that order."""
    return _sample_poisson(rng, _validate_rates(rates))


class PoissonArrivalGenerator:
    """Repeatable arrivals for a scenario or for custom rates."""

    def __init__(self, scenario=None, seed=None, *, rates=None):
        if (scenario is None) == (rates is None):
            raise ValueError("Provide exactly one of scenario or rates.")
        if scenario is not None:
            if not isinstance(scenario, str) or scenario not in SCENARIO_MEANS:
                choices = ", ".join(SCENARIO_MEANS)
                raise ValueError(
                    f"Unknown scenario {scenario!r}; expected one of: {choices}."
                )
            rates = SCENARIO_MEANS[scenario]
        self.scenario = scenario
        self.rates = _validate_rates(rates)
        self._rng = np.random.default_rng(seed)

    def sample(self):
        """Return one step of arrivals for A.NS, A.EW, B.NS and B.EW."""
        return _sample_poisson(self._rng, self.rates)
