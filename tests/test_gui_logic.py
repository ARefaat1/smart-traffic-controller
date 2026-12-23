"""Tests for the interactive GUI simulation engine and flowchart exporter."""

from __future__ import annotations

import pytest

from traffic.gui.engine import (
    SIMULTANEOUS_STRATEGY_KEYS,
    STRATEGY_SPECS,
    SimulationConfig,
    SimulationEngine,
    compare_strategies,
)
from traffic.gui.flowchart_export import export_flowchart_png


@pytest.mark.parametrize("strategy", tuple(STRATEGY_SPECS.keys()))
@pytest.mark.parametrize("start_mode", ("empty", "shared_example"))
def test_engine_init_and_step_all_strategies(strategy, start_mode):
    cfg = SimulationConfig(
        strategy=strategy,
        scenario="Light",
        seed=42,
        start_mode=start_mode,
    )
    engine = SimulationEngine(cfg)
    init_snap = engine.last_snapshot
    assert init_snap is not None
    assert init_snap.step == 0
    assert init_snap.payoff_A.shape == (2, 2)
    assert init_snap.payoff_B.shape == (2, 2)

    snap1 = engine.step()
    assert snap1.step == 1
    assert set(snap1.actions) == {"A", "B"}
    assert snap1.actions["A"] in ("NS", "EW")
    assert snap1.actions["B"] in ("NS", "EW")
    assert snap1.explanation
    assert len(engine.queue_history) == 2

    snap5 = engine.step_many(4)
    assert snap5.step == 5
    assert len(engine.queue_history) == 6
    assert snap5.avg_queue_length >= 0.0


def test_engine_clamps_shared_example_when_capacity_reduced():
    cfg = SimulationConfig(
        strategy="nash_equilibrium",
        start_mode="shared_example",
        road_capacity=1,
        b_queue_capacity=1,
    )
    engine = SimulationEngine(cfg)
    assert engine.state["road_occupancy"] <= 1
    assert engine.state["B"]["NS"] <= 1
    snap = engine.step()
    assert snap.post_state["road_occupancy"] <= 1
    assert snap.post_state["B"]["NS"] <= 1


def test_beliefs_strategy_updates_beliefs_and_expected_payoffs():
    cfg = SimulationConfig(
        strategy="beliefs",
        scenario="Light",
        seed=1,
        start_mode="shared_example",
        alpha=0.2,
        initial_prob_ns=0.5,
    )
    engine = SimulationEngine(cfg)
    snap = engine.step()
    assert snap.beliefs_before is not None
    assert snap.beliefs_after is not None
    assert snap.expected_payoffs is not None
    assert set(snap.expected_payoffs) == {"A", "B"}
    # First step on shared example with uniform prior chooses (NS, NS),
    # so both P(NS) move from 0.5 -> 0.8*0.5 + 0.2*1 = 0.6.
    assert snap.beliefs_after["A"]["NS"] == pytest.approx(0.6)
    assert snap.beliefs_after["B"]["NS"] == pytest.approx(0.6)
    assert len(engine.belief_a_history) == 2
    assert len(engine.belief_b_history) == 2


def test_compare_strategies_returns_valid_summary_and_scores():
    rows = compare_strategies("Light", seed=1, steps=30)
    assert len(rows) == len(SIMULTANEOUS_STRATEGY_KEYS)
    assert [r["strategy"] for r in rows] == list(SIMULTANEOUS_STRATEGY_KEYS)
    for row in rows:
        assert 0.0 <= row["composite_score"] <= 100.0
        assert len(row["queue_history"]) == 30
        assert len(row["exits_history"]) == 30
        assert row["total_network_exits"] >= 0
        assert row["avg_queue_length"] >= 0.0


def test_export_flowchart_png_creates_valid_file(tmp_path):
    out = tmp_path / "flowchart.png"
    result = export_flowchart_png(out)
    assert result.is_file()
    data = result.read_bytes()
    assert len(data) > 10_000
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
