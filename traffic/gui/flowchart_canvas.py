"""Simple first-year college (CS-101) interactive flowchart tab for the GUI."""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass

BG = "#0B1120"
CARD_BG = "#111827"
PANEL_BG = "#1E293B"
BORDER = "#334155"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
ARROW = "#94A3B8"

SHAPE_STYLE = {
    "start": ("#064E3B", "#22C55E"),
    "end": ("#7F1D1D", "#EF4444"),
    "io": ("#1E3A8A", "#38BDF8"),
    "process": ("#1E293B", "#94A3B8"),
    "decision": ("#451A03", "#F59E0B"),
    "update": ("#2E1065", "#A78BFA"),
}


@dataclass(frozen=True)
class SimpleNode:
    id: str
    shape: str  # "oval", "parallelogram", "rect", "diamond"
    kind: str   # key in SHAPE_STYLE
    cx: int
    cy: int
    w: int
    h: int
    label: str
    title: str
    explanation: str


CX = 410
NODES: tuple[SimpleNode, ...] = (
    SimpleNode(
        "start", "oval", "start", CX, 46, 150, 42, "START",
        "Start Simulation",
        "The program begins a new simulation run.",
    ),
    SimpleNode(
        "input", "parallelogram", "io", CX, 114, 340, 48,
        "Input: Scenario, Strategy & Total Steps",
        "User Input",
        "Choose a traffic level (Light, Heavy, or Uneven), a strategy (Fixed-Time, Random, Nash, or Learning), and how many steps to simulate.",
    ),
    SimpleNode(
        "init", "rect", "process", CX, 186, 330, 46,
        "Initialize Queues (A, B) & Connecting Road",
        "Setup Roads & Queues",
        "Create the starting car counts at Intersection A, Intersection B, and the one-way connecting road (capacity 6).",
    ),
    SimpleNode(
        "payoffs", "rect", "process", CX, 258, 330, 46,
        "Calculate 2×2 Payoffs from Current Queues",
        "Calculate Payoffs",
        "Score all four (NS/EW, NS/EW) choices using the current queues: +1 per car moved, +4 for a green wave, and -2 per blocked car.",
    ),
    SimpleNode(
        "choose", "rect", "process", CX, 330, 330, 46,
        "A & B Choose Light Simultaneously (NS / EW)",
        "Choose Traffic Lights",
        "Both intersections pick NS green or EW green at the exact same time without seeing the other's current move.",
    ),
    SimpleNode(
        "arrive", "rect", "process", CX, 402, 330, 46,
        "New Random Cars Arrive (Poisson)",
        "Random Car Arrivals",
        "Add newly arriving cars to the four queues using a random Poisson distribution (seeded so runs are repeatable).",
    ),
    SimpleNode(
        "move", "rect", "process", CX, 474, 330, 46,
        "Move Cars: Clear Green Lights & Update Road",
        "Update Traffic State",
        "Clear up to 6 cars from green lanes, drain the connecting road into B, move A's NS cars onto the road, and check for spillback.",
    ),
    SimpleNode(
        "learn", "diamond", "decision", CX, 566, 200, 82,
        "Learning\nStrategy?",
        "Decision: Learning Strategy?",
        "If the Learning (Beliefs) strategy is active, go right to update beliefs. Otherwise, skip straight to the step counter check.",
    ),
    SimpleNode(
        "update", "rect", "update", 715, 566, 210, 56,
        "Update Beliefs\nAbout Neighbour",
        "Update Agent Beliefs",
        "After seeing what the neighbour actually chose, each agent updates its guess P(NS) using: new = (1 - α) × old + α × observed.",
    ),
    SimpleNode(
        "more", "diamond", "decision", CX, 676, 200, 82,
        "More Steps\nLeft?",
        "Decision: More Steps Left?",
        "If there are steps remaining, loop back up to 'Calculate 2×2 Payoffs'. When all steps finish, move down to Output.",
    ),
    SimpleNode(
        "output", "parallelogram", "io", CX, 764, 340, 48,
        "Output: Exits, Avg Queue, Spillback & Charts",
        "Results Output",
        "Report total cars that exited the network, average queue length, spillback events, coordination bonus, and comparison charts.",
    ),
    SimpleNode(
        "end", "oval", "end", CX, 834, 150, 42, "END",
        "End Simulation",
        "The simulation run is complete.",
    ),
)


class FlowchartTab(tk.Frame):
    """Interactive classic CS-101 flowchart built on native Tkinter Canvas."""

    def __init__(self, parent: tk.Misc):
        super().__init__(parent, bg=BG)
        self._node_map = {n.id: n for n in NODES}
        self._selected_id = "payoffs"
        self._build_ui()
        self._draw()
        self._show_details("payoffs")

    def _build_ui(self) -> None:
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=18, pady=(12, 6))

        tk.Label(
            header,
            text="Simple Project Flowchart (CS-101)",
            font=("Segoe UI", 13, "bold"),
            fg=TEXT,
            bg=BG,
        ).pack(side="left")

        tk.Label(
            header,
            text="Click any shape for a plain-English explanation",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG,
        ).pack(side="right")

        wrap = tk.Frame(self, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1)
        wrap.pack(fill="both", expand=True, padx=18, pady=4)

        self.canvas = tk.Canvas(
            wrap,
            bg=BG,
            highlightthickness=0,
            scrollregion=(0, 0, 920, 905),
        )
        vbar = tk.Scrollbar(wrap, orient="vertical", command=self.canvas.yview)
        hbar = tk.Scrollbar(wrap, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")
        wrap.grid_rowconfigure(0, weight=1)
        wrap.grid_columnconfigure(0, weight=1)

        # Mouse wheel scrolling when hovering canvas
        self.canvas.bind(
            "<MouseWheel>",
            lambda e: self.canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"),
        )

        # Detail card
        card = tk.Frame(
            self, bg=PANEL_BG, highlightbackground=BORDER, highlightthickness=1,
            padx=16, pady=10,
        )
        card.pack(fill="x", padx=18, pady=(6, 14))

        self.detail_title = tk.Label(
            card, text="", font=("Segoe UI", 11, "bold"), fg="#38BDF8", bg=PANEL_BG, anchor="w"
        )
        self.detail_title.pack(fill="x")
        self.detail_body = tk.Label(
            card, text="", font=("Segoe UI", 9), fg="#E2E8F0", bg=PANEL_BG,
            justify="left", anchor="w", wraplength=920,
        )
        self.detail_body.pack(fill="x", pady=(3, 0))

    def _draw_node(self, node: SimpleNode) -> None:
        fill, edge = SHAPE_STYLE[node.kind]
        is_sel = node.id == self._selected_id
        outline = "#FFFFFF" if is_sel else edge
        width = 2.8 if is_sel else 1.8
        tag = f"node:{node.id}"
        hw, hh = node.w / 2, node.h / 2
        x1, y1 = node.cx - hw, node.cy - hh
        x2, y2 = node.cx + hw, node.cy + hh

        if node.shape == "oval":
            self.canvas.create_oval(x1, y1, x2, y2, fill=fill, outline=outline, width=width, tags=(tag,))
        elif node.shape == "rect":
            self.canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline=outline, width=width, tags=(tag,))
        elif node.shape == "parallelogram":
            skew = 22
            pts = [x1 + skew, y1, x2 + skew, y1, x2 - skew, y2, x1 - skew, y2]
            self.canvas.create_polygon(pts, fill=fill, outline=outline, width=width, tags=(tag,))
        elif node.shape == "diamond":
            pts = [node.cx, y1, x2, node.cy, node.cx, y2, x1, node.cy]
            self.canvas.create_polygon(pts, fill=fill, outline=outline, width=width, tags=(tag,))

        self.canvas.create_text(
            node.cx,
            node.cy,
            text=node.label,
            fill=TEXT,
            font=("Segoe UI", 9, "bold" if node.shape in ("oval", "diamond") else "normal"),
            justify="center",
            tags=(tag,),
        )
        self.canvas.tag_bind(tag, "<Button-1>", lambda _e, nid=node.id: self._select(nid))
        self.canvas.tag_bind(tag, "<Enter>", lambda _e: self.canvas.configure(cursor="hand2"))
        self.canvas.tag_bind(tag, "<Leave>", lambda _e: self.canvas.configure(cursor=""))

    def _draw_arrow(self, *coords, color: str = ARROW) -> None:
        self.canvas.create_line(
            *coords,
            fill=color,
            width=2.0,
            arrow=tk.LAST,
            arrowshape=(8, 10, 4),
        )

    def _draw(self) -> None:
        self.canvas.delete("all")

        # Main straight vertical arrows
        self._draw_arrow(CX, 67, CX, 90)
        self._draw_arrow(CX, 138, CX, 163)
        self._draw_arrow(CX, 209, CX, 235)
        self._draw_arrow(CX, 281, CX, 307)
        self._draw_arrow(CX, 353, CX, 379)
        self._draw_arrow(CX, 425, CX, 451)
        self._draw_arrow(CX, 497, CX, 525)

        # Learning Strategy? -> Yes -> Update Beliefs -> rejoin
        self._draw_arrow(CX + 100, 566, 610, 566, color="#A78BFA")
        self.canvas.create_text(558, 553, text="Yes", fill="#C4B5FD", font=("Segoe UI", 8, "bold"))
        self.canvas.create_line(715, 594, 715, 622, fill="#A78BFA", width=2.0)
        self._draw_arrow(715, 622, CX + 3, 622, color="#A78BFA")

        # Learning Strategy? -> No -> More Steps Left?
        self._draw_arrow(CX, 607, CX, 635)
        self.canvas.create_text(CX - 20, 621, text="No", fill=MUTED, font=("Segoe UI", 8, "bold"))

        # More Steps Left? -> Yes -> Loop back to Payoffs
        loop_x = 128
        self.canvas.create_line(CX - 100, 676, loop_x, 676, loop_x, 258, fill="#38BDF8", width=2.0)
        self._draw_arrow(loop_x, 258, CX - 165, 258, color="#38BDF8")
        self.canvas.create_text(215, 663, text="Yes", fill="#7DD3FC", font=("Segoe UI", 8, "bold"))
        self.canvas.create_text(
            loop_x, 468, text="Next\nStep", fill="#7DD3FC",
            font=("Segoe UI", 8, "bold"), justify="center",
        )

        # More Steps Left? -> No -> Output -> END
        self._draw_arrow(CX, 717, CX, 740)
        self.canvas.create_text(CX + 22, 728, text="No", fill=MUTED, font=("Segoe UI", 8, "bold"))
        self._draw_arrow(CX, 788, CX, 813)

        # Draw all flowchart shapes
        for node in NODES:
            self._draw_node(node)

        # 4-shape legend strip at bottom
        ly = 882
        self.canvas.create_line(40, 864, 880, 864, fill=BORDER, width=1)

        self.canvas.create_oval(72, ly - 9, 108, ly + 9, fill="#064E3B", outline="#22C55E", width=1.6)
        self.canvas.create_text(118, ly, text="Oval = Start / End", fill=MUTED, font=("Segoe UI", 8), anchor="w")

        self.canvas.create_polygon(266, ly - 9, 298, ly - 9, 290, ly + 9, 258, ly + 9, fill="#1E3A8A", outline="#38BDF8", width=1.6)
        self.canvas.create_text(308, ly, text="Parallelogram = Input / Output", fill=MUTED, font=("Segoe UI", 8), anchor="w")

        self.canvas.create_rectangle(522, ly - 9, 554, ly + 9, fill="#1E293B", outline="#94A3B8", width=1.6)
        self.canvas.create_text(564, ly, text="Rectangle = Process", fill=MUTED, font=("Segoe UI", 8), anchor="w")

        self.canvas.create_polygon(726, ly - 10, 742, ly, 726, ly + 10, 710, ly, fill="#451A03", outline="#F59E0B", width=1.6)
        self.canvas.create_text(752, ly, text="Diamond = Decision", fill=MUTED, font=("Segoe UI", 8), anchor="w")

    def _select(self, node_id: str) -> None:
        self._selected_id = node_id
        self._draw()
        self._show_details(node_id)

    def _show_details(self, node_id: str) -> None:
        node = self._node_map[node_id]
        self.detail_title.configure(text=node.title)
        self.detail_body.configure(text=node.explanation)
