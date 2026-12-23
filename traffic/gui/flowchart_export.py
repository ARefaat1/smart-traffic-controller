"""Offline Matplotlib PNG exporter for a classic CS-101 project flowchart.

Uses the ``Agg`` backend so it never conflicts with Tkinter GUI windows.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

BG = "#FFFFFF"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
ARROW_COLOR = "#334155"

SHAPES = {
    "start": ("#DCFCE7", "#16A34A"),
    "end": ("#FEE2E2", "#DC2626"),
    "io": ("#DBEAFE", "#2563EB"),
    "process": ("#F1F5F9", "#475569"),
    "decision": ("#FEF3C7", "#D97706"),
    "update": ("#EDE9FE", "#7C3AED"),
}


def _oval(ax, cx, cy, w, h, text, kind="start"):
    face, edge = SHAPES[kind]
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={h * 0.48}",
        linewidth=2.0,
        edgecolor=edge,
        facecolor=face,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        cx, cy, text, color=TEXT_DARK, fontsize=10.5, fontweight="bold",
        ha="center", va="center", zorder=4,
    )


def _rect(ax, cx, cy, w, h, text, kind="process", fontsize=9.2):
    face, edge = SHAPES[kind]
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        linewidth=1.8,
        edgecolor=edge,
        facecolor=face,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        cx, cy, text, color=TEXT_DARK, fontsize=fontsize, fontweight="semibold",
        ha="center", va="center", zorder=4,
    )


def _parallelogram(ax, cx, cy, w, h, text, skew=0.38):
    face, edge = SHAPES["io"]
    hw, hh = w / 2, h / 2
    pts = [
        (cx - hw + skew, cy + hh),
        (cx + hw + skew, cy + hh),
        (cx + hw - skew, cy - hh),
        (cx - hw - skew, cy - hh),
    ]
    patch = Polygon(
        pts, closed=True, linewidth=1.8, edgecolor=edge, facecolor=face, zorder=3
    )
    ax.add_patch(patch)
    ax.text(
        cx, cy, text, color=TEXT_DARK, fontsize=9.2, fontweight="semibold",
        ha="center", va="center", zorder=4,
    )


def _diamond(ax, cx, cy, w, h, text):
    face, edge = SHAPES["decision"]
    hw, hh = w / 2, h / 2
    pts = [(cx, cy + hh), (cx + hw, cy), (cx, cy - hh), (cx - hw, cy)]
    patch = Polygon(
        pts, closed=True, linewidth=1.9, edgecolor=edge, facecolor=face, zorder=3
    )
    ax.add_patch(patch)
    ax.text(
        cx, cy, text, color=TEXT_DARK, fontsize=9.0, fontweight="bold",
        ha="center", va="center", zorder=4,
    )


def _arrow(ax, x1, y1, x2, y2, color=ARROW_COLOR):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6.5,head_width=4.2",
        mutation_scale=1.0,
        linewidth=1.8,
        color=color,
        zorder=2,
    )
    ax.add_patch(arr)


def _line(ax, pts, color=ARROW_COLOR):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=color, linewidth=1.8, solid_capstyle="round", zorder=2)


def _tag(ax, x, y, text, color="#0F172A", bg="#FFFFFF"):
    ax.text(
        x, y, text, color=color, fontsize=8.4, fontweight="bold",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor=bg, edgecolor="none"),
        zorder=5,
    )


def export_flowchart_png(output_path: str | Path = "docs/project_flowchart.png") -> Path:
    """Render a clean, report-ready CS-101 flowchart PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.2, 13.0), dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 13.8)
    ax.axis("off")

    # Title
    ax.text(
        5.3, 13.30,
        "Smart Traffic Controller — Simple Flowchart",
        color=TEXT_DARK, fontsize=16, fontweight="bold", ha="center", va="center",
    )
    ax.text(
        5.3, 12.90,
        "How one simulation run works step by step",
        color=TEXT_MUTED, fontsize=10, ha="center", va="center",
    )

    cx = 4.45
    # Vertical centers for the 11 steps
    y_start = 12.15
    y_input = 11.15
    y_init = 10.05
    y_pay = 8.95
    y_choose = 7.85
    y_arrive = 6.75
    y_move = 5.65
    y_learn = 4.30
    y_more = 2.85
    y_output = 1.65
    y_end = 0.72

    # 1. START
    _oval(ax, cx, y_start, 2.3, 0.62, "START", kind="start")
    # 2. Input
    _parallelogram(
        ax, cx, y_input, 5.2, 0.74,
        "Input: Choose Traffic Scenario,\nStrategy & Total Steps",
    )
    # 3. Initialize
    _rect(ax, cx, y_init, 5.0, 0.68, "Initialize Queues (A, B) and Connecting Road")
    # 4. Calculate Payoffs
    _rect(ax, cx, y_pay, 5.0, 0.68, "Calculate 2×2 Payoffs from Current Queues")
    # 5. Choose simultaneously
    _rect(ax, cx, y_choose, 5.0, 0.68, "A & B Choose Traffic Light\nSimultaneously (NS or EW)")
    # 6. Arrivals
    _rect(ax, cx, y_arrive, 5.0, 0.68, "New Random Cars Arrive (Poisson)")
    # 7. Move cars
    _rect(ax, cx, y_move, 5.0, 0.68, "Move Cars: Clear Green Lights,\nUpdate Queues & Road")
    # 8. Decision: Learning Strategy?
    _diamond(ax, cx, y_learn, 3.0, 1.15, "Learning\nStrategy?")
    # 8b. Update Beliefs (Yes branch)
    ux = 8.35
    _rect(ax, ux, y_learn, 2.9, 0.78, "Update Beliefs\nAbout Neighbour", kind="update", fontsize=9.0)
    # 9. Decision: More Steps Left?
    _diamond(ax, cx, y_more, 3.0, 1.15, "More Steps\nLeft?")
    # 10. Output
    _parallelogram(
        ax, cx, y_output, 5.2, 0.74,
        "Output: Total Exits, Avg Queue,\nSpillback & Charts",
    )
    # 11. END
    _oval(ax, cx, y_end, 2.3, 0.62, "END", kind="end")

    # Main vertical arrows
    _arrow(ax, cx, y_start - 0.31, cx, y_input + 0.37)
    _arrow(ax, cx, y_input - 0.37, cx, y_init + 0.34)
    _arrow(ax, cx, y_init - 0.34, cx, y_pay + 0.34)
    _arrow(ax, cx, y_pay - 0.34, cx, y_choose + 0.34)
    _arrow(ax, cx, y_choose - 0.34, cx, y_arrive + 0.34)
    _arrow(ax, cx, y_arrive - 0.34, cx, y_move + 0.34)
    _arrow(ax, cx, y_move - 0.34, cx, y_learn + 0.575)

    # Learning Strategy? -> Yes -> Update Beliefs -> rejoin above More Steps Left?
    _arrow(ax, cx + 1.50, y_learn, ux - 1.45, y_learn, color="#7C3AED")
    _tag(ax, 6.40, y_learn + 0.20, "Yes", color="#7C3AED")
    y_rejoin = (y_learn - 0.575 + y_more + 0.575) / 2
    _line(ax, [(ux, y_learn - 0.39), (ux, y_rejoin)], color="#7C3AED")
    _arrow(ax, ux, y_rejoin, cx + 0.04, y_rejoin, color="#7C3AED")

    # Learning Strategy? -> No -> More Steps Left?
    _arrow(ax, cx, y_learn - 0.575, cx, y_more + 0.575)
    _tag(ax, cx - 0.36, y_rejoin + 0.14, "No", color="#475569")

    # More Steps Left? -> Yes -> loop back to Calculate 2x2 Payoffs
    loop_x = 0.85
    _line(ax, [(cx - 1.50, y_more), (loop_x, y_more), (loop_x, y_pay)], color="#2563EB")
    _arrow(ax, loop_x, y_pay, cx - 2.50, y_pay, color="#2563EB")
    _tag(ax, 2.02, y_more + 0.20, "Yes", color="#2563EB")
    _tag(ax, loop_x, (y_more + y_pay) / 2, "Next\nStep", color="#2563EB")

    # More Steps Left? -> No -> Output -> END
    _arrow(ax, cx, y_more - 0.575, cx, y_output + 0.37)
    _tag(ax, cx + 0.36, (y_more - 0.575 + y_output + 0.37) / 2, "No", color="#475569")
    _arrow(ax, cx, y_output - 0.37, cx, y_end + 0.31)

    # Compact 4-shape legend strip at very bottom
    ly = 0.18
    ax.plot([0.55, 10.05], [0.40, 0.40], color="#E2E8F0", linewidth=1.2)

    _oval(ax, 1.35, ly, 0.62, 0.24, "", kind="start")
    ax.text(1.78, ly, "Oval = Start / End", color=TEXT_MUTED, fontsize=8.0, va="center", ha="left")

    _parallelogram(ax, 3.85, ly, 0.56, 0.24, "", skew=0.10)
    ax.text(4.30, ly, "Parallelogram = Input / Output", color=TEXT_MUTED, fontsize=8.0, va="center", ha="left")

    _rect(ax, 6.95, ly, 0.54, 0.24, "", kind="process", fontsize=7)
    ax.text(7.35, ly, "Rectangle = Process", color=TEXT_MUTED, fontsize=8.0, va="center", ha="left")

    _diamond(ax, 9.10, ly, 0.42, 0.26, "")
    ax.text(9.42, ly, "Decision", color=TEXT_MUTED, fontsize=8.0, va="center", ha="left")

    plt.tight_layout(pad=0.25)
    fig.savefig(out, dpi=180, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    path = export_flowchart_png()
    print(f"Exported simple flowchart to {path}")
