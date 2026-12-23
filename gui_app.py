"""Entry point for the Smart Traffic Controller interactive GUI app.

Usage::

    python gui_app.py
    python gui_app.py --self-test
"""

from __future__ import annotations

import argparse
import sys
import tkinter as tk

from traffic.gui.app import SmartTrafficGUI
from traffic.gui.engine import SimulationConfig, SimulationEngine, compare_strategies


def run_self_test() -> int:
    """Verify GUI engine, comparison runner, and Tkinter rendering cleanly."""
    # Headless engine check
    engine = SimulationEngine(SimulationConfig(strategy="beliefs", start_mode="shared_example"))
    engine.step_many(3)
    cmp_rows = compare_strategies("Light", seed=1, steps=20)
    assert len(cmp_rows) == 4

    # Try instantiating the actual Tk window and running through all tabs.
    try:
        app = SmartTrafficGUI()
    except tk.TclError as exc:
        print(f"Display unavailable ({exc}); headless engine self-test passed.")
        return 0

    try:
        app.update_idletasks()
        app._step_many(2)
        app._switch_tab("cmp")
        app.var_cmp_steps.set(100)
        app._run_comparison()
        app.update_idletasks()
        app._switch_tab("flow")
        app.update_idletasks()
        app._switch_tab("sim")
        app.update_idletasks()
    finally:
        app.destroy()

    print("GUI self-test passed (all 3 tabs, live simulation, and comparison verified).")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Launch the Smart Traffic Controller GUI.")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a quick automated smoke test of the GUI and exit.",
    )
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    app = SmartTrafficGUI()
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
