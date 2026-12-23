"""Modern dark-mode Tkinter GUI for Smart Traffic Controller."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from traffic.environment.traffic_generator import SCENARIO_MEANS
from traffic.gui.engine import (
    STRATEGY_SPECS,
    SimulationConfig,
    SimulationEngine,
    StepSnapshot,
    compare_strategies,
)
from traffic.gui.flowchart_canvas import FlowchartTab

# ── Palette ──────────────────────────────────────────────────────────────────
BG = "#0B1120"
SURFACE = "#111827"
CARD = "#1E293B"
CARD_ALT = "#0F172A"
BORDER = "#334155"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
DIM = "#64748B"

GREEN = "#22C55E"
GREEN_DARK = "#14532D"
RED = "#EF4444"
RED_DARK = "#7F1D1D"
AMBER = "#F59E0B"
AMBER_DARK = "#451A03"
SKY = "#38BDF8"
VIOLET = "#A78BFA"
TEAL = "#14B8A6"
ORANGE = "#F97316"
ROAD = "#1F2937"
LANE_LINE = "#475569"

FONT_UI = ("Segoe UI", 9)
FONT_BOLD = ("Segoe UI", 9, "bold")
FONT_TITLE = ("Segoe UI", 14, "bold")
FONT_SECTION = ("Segoe UI", 9, "bold")
FONT_MONO = ("Consolas", 9)
FONT_KPI = ("Segoe UI", 13, "bold")


def _card(parent: tk.Misc, bg: str = CARD, pad_x: int = 10, pad_y: int = 8) -> tk.Frame:
    return tk.Frame(
        parent,
        bg=bg,
        highlightbackground=BORDER,
        highlightthickness=1,
        padx=pad_x,
        pady=pad_y,
    )


def _section_label(parent: tk.Misc, text: str, bg: str = CARD, color: str = SKY) -> tk.Label:
    return tk.Label(
        parent,
        text=text.upper(),
        font=("Segoe UI", 8, "bold"),
        fg=color,
        bg=bg,
        anchor="w",
    )


def _style_button(
    parent: tk.Misc,
    text: str,
    command,
    *,
    bg: str = "#2563EB",
    fg: str = "#FFFFFF",
    active_bg: str = "#1D4ED8",
    padx: int = 10,
    pady: int = 6,
    font=FONT_BOLD,
) -> tk.Button:
    return tk.Button(
        parent,
        text=text,
        command=command,
        bg=bg,
        fg=fg,
        activebackground=active_bg,
        activeforeground=fg,
        relief="flat",
        bd=0,
        cursor="hand2",
        padx=padx,
        pady=pady,
        font=font,
    )


def _draw_rounded(canvas: tk.Canvas, x1, y1, x2, y2, r, **kwargs):
    pts = [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]
    return canvas.create_polygon(pts, smooth=True, **kwargs)


class SmartTrafficGUI(tk.Tk):
    """Interactive strategy simulator for Smart Traffic Controller."""

    def __init__(self):
        super().__init__()
        self.title("Smart Traffic Controller — Strategy Simulator")
        self.geometry("1360x820")
        self.minsize(1160, 700)
        self.configure(bg=BG)

        self._playing = False
        self._after_id: str | None = None
        self._active_tab = "sim"
        self._compare_results: list[dict[str, Any]] = []

        # Control variables
        self.var_strategy = tk.StringVar(value="beliefs")
        self.var_scenario = tk.StringVar(value="Light")
        self.var_start_mode = tk.StringVar(value="shared_example")
        self.var_seed = tk.IntVar(value=1)
        self.var_alpha = tk.DoubleVar(value=0.2)
        self.var_epsilon = tk.DoubleVar(value=0.0)
        self.var_init_p = tk.DoubleVar(value=0.5)
        self.var_phase = tk.IntVar(value=5)
        self.var_road_cap = tk.IntVar(value=6)
        self.var_b_cap = tk.IntVar(value=6)
        self.var_speed = tk.IntVar(value=480)

        # Comparison tab variables
        self.var_cmp_scenario = tk.StringVar(value="Heavy")
        self.var_cmp_seed = tk.IntVar(value=1)
        self.var_cmp_steps = tk.IntVar(value=250)

        self.engine = SimulationEngine(self._read_config())
        self._configure_ttk()
        self._build_header()
        self._build_tabs()
        self._switch_tab("sim")
        self._refresh_all(self.engine.last_snapshot)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_ttk(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=CARD_ALT,
            background=CARD,
            foreground=TEXT,
            arrowcolor=TEXT,
            bordercolor=BORDER,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", CARD_ALT)],
            foreground=[("readonly", TEXT)],
        )

    # ── Header & Tabs ────────────────────────────────────────────────────────
    def _build_header(self) -> None:
        header = tk.Frame(self, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1)
        header.pack(fill="x")

        title_wrap = tk.Frame(header, bg=SURFACE)
        title_wrap.pack(side="left", padx=18, pady=10)

        tk.Label(
            title_wrap,
            text="Smart Traffic Controller",
            font=FONT_TITLE,
            fg=TEXT,
            bg=SURFACE,
        ).pack(side="left")

        tk.Label(
            title_wrap,
            text="   •   Two-Action Game Theory & Learning Simulator",
            font=("Segoe UI", 10),
            fg=MUTED,
            bg=SURFACE,
        ).pack(side="left", pady=(3, 0))

        nav = tk.Frame(header, bg=SURFACE)
        nav.pack(side="right", padx=16, pady=8)

        self._tab_buttons: dict[str, tk.Button] = {}
        for key, label in (
            ("sim", "Live Simulation"),
            ("cmp", "Compare Strategies"),
            ("flow", "Project Flowchart"),
        ):
            btn = _style_button(
                nav,
                label,
                lambda k=key: self._switch_tab(k),
                bg=CARD,
                fg=MUTED,
                active_bg="#334155",
                padx=14,
                pady=7,
            )
            btn.pack(side="left", padx=4)
            self._tab_buttons[key] = btn

    def _build_tabs(self) -> None:
        self._tab_container = tk.Frame(self, bg=BG)
        self._tab_container.pack(fill="both", expand=True)

        self._sim_tab = tk.Frame(self._tab_container, bg=BG)
        self._cmp_tab = tk.Frame(self._tab_container, bg=BG)
        self._flow_tab = FlowchartTab(self._tab_container)

        self._build_sim_tab()
        self._build_cmp_tab()

    def _switch_tab(self, tab_key: str) -> None:
        if tab_key != "sim" and self._playing:
            self._pause()
        self._active_tab = tab_key
        for frame in (self._sim_tab, self._cmp_tab, self._flow_tab):
            frame.pack_forget()

        if tab_key == "sim":
            self._sim_tab.pack(fill="both", expand=True)
        elif tab_key == "cmp":
            self._cmp_tab.pack(fill="both", expand=True)
            if not self._compare_results:
                self._run_comparison()
        else:
            self._flow_tab.pack(fill="both", expand=True)

        for key, btn in self._tab_buttons.items():
            if key == tab_key:
                btn.configure(bg="#2563EB", fg="#FFFFFF")
            else:
                btn.configure(bg=CARD, fg=MUTED)

    # ── Tab 1: Live Simulation ───────────────────────────────────────────────
    def _build_sim_tab(self) -> None:
        # 3-column layout: left controls | center canvas + explainer | right inspector
        left_shell = tk.Frame(self._sim_tab, bg=SURFACE, width=282, highlightbackground=BORDER, highlightthickness=1)
        left_shell.pack(side="left", fill="y", padx=(10, 6), pady=10)
        left_shell.pack_propagate(False)

        left_canvas = tk.Canvas(left_shell, bg=SURFACE, highlightthickness=0)
        left_scroll = tk.Scrollbar(left_shell, orient="vertical", command=left_canvas.yview)
        self._left_inner = tk.Frame(left_canvas, bg=SURFACE, padx=10, pady=10)
        self._left_inner.bind(
            "<Configure>",
            lambda _e: left_canvas.configure(scrollregion=left_canvas.bbox("all")),
        )
        left_win = left_canvas.create_window((0, 0), window=self._left_inner, anchor="nw")
        left_canvas.bind(
            "<Configure>",
            lambda e: left_canvas.itemconfigure(left_win, width=e.width),
        )
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_canvas.pack(side="left", fill="both", expand=True)
        left_scroll.pack(side="right", fill="y")

        self._build_controls(self._left_inner)

        # Center column
        center = tk.Frame(self._sim_tab, bg=BG)
        center.pack(side="left", fill="both", expand=True, padx=4, pady=10)

        canvas_card = _card(center, bg=CARD_ALT, pad_x=6, pad_y=6)
        canvas_card.pack(fill="both", expand=True)

        self.traffic_canvas = tk.Canvas(canvas_card, bg="#0F172A", highlightthickness=0)
        self.traffic_canvas.pack(fill="both", expand=True)
        self.traffic_canvas.bind("<Configure>", lambda _e: self._draw_traffic(self.engine.last_snapshot))

        explainer = _card(center, bg=CARD, pad_x=12, pad_y=8)
        explainer.pack(fill="x", pady=(8, 0))
        _section_label(explainer, "Latest Step Decision & Outcome", bg=CARD, color=AMBER).pack(fill="x")
        self.lbl_explanation = tk.Label(
            explainer,
            text="",
            font=FONT_UI,
            fg=TEXT,
            bg=CARD,
            justify="left",
            anchor="w",
            wraplength=540,
        )
        self.lbl_explanation.pack(fill="x", pady=(3, 0))
        explainer.bind(
            "<Configure>",
            lambda e: self.lbl_explanation.configure(wraplength=max(260, e.width - 28)),
        )

        # Right inspector column (scrollable)
        right_shell = tk.Frame(self._sim_tab, bg=BG, width=372)
        right_shell.pack(side="right", fill="y", padx=(6, 10), pady=10)
        right_shell.pack_propagate(False)

        right_canvas = tk.Canvas(right_shell, bg=BG, highlightthickness=0)
        right_scroll = tk.Scrollbar(right_shell, orient="vertical", command=right_canvas.yview)
        self._right_inner = tk.Frame(right_canvas, bg=BG)
        self._right_inner.bind(
            "<Configure>",
            lambda _e: right_canvas.configure(scrollregion=right_canvas.bbox("all")),
        )
        right_win = right_canvas.create_window((0, 0), window=self._right_inner, anchor="nw")
        right_canvas.bind(
            "<Configure>",
            lambda e: right_canvas.itemconfigure(right_win, width=e.width),
        )
        right_canvas.configure(yscrollcommand=right_scroll.set)
        right_canvas.pack(side="left", fill="both", expand=True)
        right_scroll.pack(side="right", fill="y")

        self._build_inspector(self._right_inner)

    def _build_controls(self, parent: tk.Frame) -> None:
        _section_label(parent, "Strategy", bg=SURFACE, color=VIOLET).pack(fill="x", pady=(0, 5))

        self._strategy_btns: dict[str, tk.Frame] = {}
        self._strategy_titles: dict[str, tk.Label] = {}
        for key, spec in STRATEGY_SPECS.items():
            box = tk.Frame(
                parent,
                bg=CARD_ALT,
                highlightbackground=BORDER,
                highlightthickness=1,
                padx=8,
                pady=6,
                cursor="hand2",
            )
            box.pack(fill="x", pady=2)
            row = tk.Frame(box, bg=CARD_ALT)
            row.pack(fill="x")
            dot = tk.Label(row, text="●", fg=spec["color"], bg=CARD_ALT, font=("Segoe UI", 9))
            dot.pack(side="left")
            lbl = tk.Label(
                row, text=f" {spec['short']}", fg=TEXT, bg=CARD_ALT, font=FONT_BOLD
            )
            lbl.pack(side="left")
            tag = tk.Label(
                row, text=spec["tag"], fg=MUTED, bg=CARD_ALT, font=("Segoe UI", 7, "bold")
            )
            tag.pack(side="right")

            for widget in (box, row, dot, lbl, tag):
                widget.bind("<Button-1>", lambda _e, k=key: self._select_strategy(k))
            self._strategy_btns[key] = box
            self._strategy_titles[key] = lbl

        self.lbl_strategy_desc = tk.Label(
            parent,
            text="",
            font=("Segoe UI", 8),
            fg=MUTED,
            bg=SURFACE,
            justify="left",
            wraplength=238,
            anchor="w",
        )
        self.lbl_strategy_desc.pack(fill="x", pady=(4, 8))
        self._highlight_strategy_cards()

        # Playback controls
        _section_label(parent, "Playback", bg=SURFACE, color=GREEN).pack(fill="x", pady=(4, 4))
        pb = tk.Frame(parent, bg=SURFACE)
        pb.pack(fill="x", pady=2)

        self.btn_play = _style_button(
            pb, "▶ Play", self._toggle_play, bg="#16A34A", active_bg="#15803D", padx=8, pady=6
        )
        self.btn_play.pack(side="left", fill="x", expand=True, padx=(0, 3))

        _style_button(
            pb, "⏭ Step", self._step_once, bg="#2563EB", active_bg="#1D4ED8", padx=8, pady=6
        ).pack(side="left", fill="x", expand=True, padx=3)

        pb2 = tk.Frame(parent, bg=SURFACE)
        pb2.pack(fill="x", pady=(3, 4))
        _style_button(
            pb2, "⏩ +10", lambda: self._step_many(10), bg="#334155", active_bg="#475569", padx=8, pady=5
        ).pack(side="left", fill="x", expand=True, padx=(0, 3))
        _style_button(
            pb2, "↺ Reset", self._apply_and_reset, bg="#475569", active_bg="#64748B", padx=8, pady=5
        ).pack(side="left", fill="x", expand=True, padx=3)

        tk.Label(parent, text="Step Delay (ms)", font=("Segoe UI", 8), fg=MUTED, bg=SURFACE, anchor="w").pack(fill="x", pady=(4, 0))
        tk.Scale(
            parent,
            from_=80,
            to=1200,
            resolution=20,
            orient="horizontal",
            variable=self.var_speed,
            bg=SURFACE,
            fg=TEXT,
            troughcolor=CARD_ALT,
            highlightthickness=0,
            activebackground=SKY,
        ).pack(fill="x", pady=(0, 8))

        # Scenario & initial state
        _section_label(parent, "Scenario & State", bg=SURFACE, color=SKY).pack(fill="x", pady=(2, 4))
        self._labeled_combo(parent, "Traffic Scenario", self.var_scenario, tuple(SCENARIO_MEANS.keys()))
        self._labeled_combo(parent, "Start State", self.var_start_mode, ("shared_example", "empty"))
        self._labeled_spin(parent, "Seed", self.var_seed, 0, 9999, 1)

        # Parameters
        _section_label(parent, "Parameters", bg=SURFACE, color=AMBER).pack(fill="x", pady=(8, 4))
        self._labeled_spin(parent, "Road Capacity", self.var_road_cap, 1, 20, 1)
        self._labeled_spin(parent, "B.NS Queue Cap", self.var_b_cap, 1, 20, 1)
        self._labeled_spin(parent, "Fixed Phase Steps", self.var_phase, 1, 30, 1)
        self._labeled_spin(parent, "Belief α (0.05–1.0)", self.var_alpha, 0.05, 1.0, 0.05)
        self._labeled_spin(parent, "Explore ε (0.0–1.0)", self.var_epsilon, 0.0, 1.0, 0.05)
        self._labeled_spin(parent, "Initial P(NS)", self.var_init_p, 0.0, 1.0, 0.05)

        _style_button(
            parent,
            "Apply & Restart Run",
            self._apply_and_reset,
            bg="#0284C7",
            active_bg="#0369A1",
            padx=8,
            pady=6,
        ).pack(fill="x", pady=(8, 2))

    def _labeled_combo(self, parent: tk.Misc, label: str, var: tk.StringVar, values: tuple[str, ...]) -> None:
        row = tk.Frame(parent, bg=SURFACE)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label, font=("Segoe UI", 8), fg=MUTED, bg=SURFACE, anchor="w").pack(side="left")
        cb = ttk.Combobox(
            row, textvariable=var, values=values, state="readonly", width=13, style="Dark.TCombobox"
        )
        cb.pack(side="right")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._apply_and_reset())

    def _labeled_spin(
        self, parent: tk.Misc, label: str, var: tk.Variable, from_: float, to: float, inc: float
    ) -> None:
        row = tk.Frame(parent, bg=SURFACE)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label, font=("Segoe UI", 8), fg=MUTED, bg=SURFACE, anchor="w").pack(side="left")
        sp = tk.Spinbox(
            row,
            from_=from_,
            to=to,
            increment=inc,
            textvariable=var,
            width=8,
            bg=CARD_ALT,
            fg=TEXT,
            buttonbackground=CARD,
            insertbackground=TEXT,
            relief="flat",
            highlightbackground=BORDER,
            highlightthickness=1,
            font=FONT_MONO,
        )
        sp.pack(side="right")

    def _build_inspector(self, parent: tk.Frame) -> None:
        # 6 Compact KPI cards (2x3 grid)
        kpi_wrap = tk.Frame(parent, bg=BG)
        kpi_wrap.pack(fill="x", pady=(0, 8))
        self._kpi_labels: dict[str, tk.Label] = {}
        kpis = [
            ("step", "STEP", SKY),
            ("exits", "NETWORK EXITS", GREEN),
            ("avg_q", "AVG QUEUE", TEAL),
            ("transfers", "A→B TRANSFERS", "#60A5FA"),
            ("spillback", "BLOCKED / EVENTS", RED),
            ("coord", "GREEN WAVE (+4)", AMBER),
        ]
        for idx, (key, label, color) in enumerate(kpis):
            r, c = divmod(idx, 2)
            card = _card(kpi_wrap, bg=CARD, pad_x=10, pad_y=6)
            card.grid(row=r, column=c, sticky="ew", padx=(0 if c == 0 else 3, 3 if c == 0 else 0), pady=2)
            tk.Label(card, text=label, font=("Segoe UI", 7, "bold"), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")
            val = tk.Label(card, text="0", font=FONT_KPI, fg=color, bg=CARD, anchor="w")
            val.pack(fill="x")
            self._kpi_labels[key] = val
        kpi_wrap.grid_columnconfigure(0, weight=1)
        kpi_wrap.grid_columnconfigure(1, weight=1)

        # Payoff matrix card
        mat_card = _card(parent, bg=CARD, pad_x=10, pad_y=8)
        mat_card.pack(fill="x", pady=(0, 8))
        _section_label(mat_card, "Live 2×2 Payoff Matrix (A, B)", bg=CARD, color=SKY).pack(fill="x", pady=(0, 5))

        mat_grid = tk.Frame(mat_card, bg=CARD)
        mat_grid.pack(fill="x")
        tk.Label(mat_grid, text="A \\ B", font=FONT_MONO, fg=MUTED, bg=CARD, width=6).grid(row=0, column=0, padx=2, pady=2)
        tk.Label(mat_grid, text="NS", font=FONT_BOLD, fg=TEXT, bg=CARD, width=12).grid(row=0, column=1, padx=2, pady=2)
        tk.Label(mat_grid, text="EW", font=FONT_BOLD, fg=TEXT, bg=CARD, width=12).grid(row=0, column=2, padx=2, pady=2)

        self._mat_cells: dict[tuple[int, int], tk.Label] = {}
        for i, act_a in enumerate(("NS", "EW")):
            tk.Label(mat_grid, text=act_a, font=FONT_BOLD, fg=TEXT, bg=CARD, width=6).grid(
                row=i + 1, column=0, padx=2, pady=2
            )
            for j in range(2):
                cell = tk.Label(
                    mat_grid,
                    text="(0, 0)",
                    font=FONT_MONO,
                    fg=TEXT,
                    bg=CARD_ALT,
                    width=13,
                    pady=7,
                    highlightbackground=BORDER,
                    highlightthickness=1,
                )
                cell.grid(row=i + 1, column=j + 1, padx=2, pady=2, sticky="ew")
                self._mat_cells[(i, j)] = cell
        mat_grid.grid_columnconfigure(1, weight=1)
        mat_grid.grid_columnconfigure(2, weight=1)

        self.lbl_gt_summary = tk.Label(
            mat_card,
            text="",
            font=("Consolas", 8),
            fg="#CBD5E1",
            bg=CARD,
            justify="left",
            anchor="w",
        )
        self.lbl_gt_summary.pack(fill="x", pady=(6, 0))

        # Beliefs card
        bel_card = _card(parent, bg=CARD, pad_x=10, pad_y=8)
        bel_card.pack(fill="x", pady=(0, 8))
        _section_label(bel_card, "Agent Beliefs & Expected Payoffs", bg=CARD, color=VIOLET).pack(fill="x", pady=(0, 4))

        self.belief_canvas = tk.Canvas(bel_card, bg=CARD, height=94, highlightthickness=0)
        self.belief_canvas.pack(fill="x")

        self.lbl_expected = tk.Label(
            bel_card,
            text="",
            font=("Consolas", 8),
            fg="#CBD5E1",
            bg=CARD,
            justify="left",
            anchor="w",
        )
        self.lbl_expected.pack(fill="x", pady=(2, 0))

        # Live queue trend chart
        trend_card = _card(parent, bg=CARD, pad_x=10, pad_y=8)
        trend_card.pack(fill="both", expand=True)
        _section_label(trend_card, "Live Queue & Road Trend", bg=CARD, color=TEAL).pack(fill="x", pady=(0, 4))

        self.trend_canvas = tk.Canvas(trend_card, bg=CARD_ALT, height=138, highlightthickness=1, highlightbackground=BORDER)
        self.trend_canvas.pack(fill="both", expand=True)
        self.trend_canvas.bind("<Configure>", lambda _e: self._draw_trend())

    # ── Tab 2: Compare Strategies ────────────────────────────────────────────
    def _build_cmp_tab(self) -> None:
        bar = _card(self._cmp_tab, bg=SURFACE, pad_x=14, pad_y=10)
        bar.pack(fill="x", padx=14, pady=(12, 8))

        tk.Label(bar, text="Scenario:", font=FONT_BOLD, fg=MUTED, bg=SURFACE).pack(side="left")
        cb = ttk.Combobox(
            bar, textvariable=self.var_cmp_scenario, values=tuple(SCENARIO_MEANS.keys()),
            state="readonly", width=10, style="Dark.TCombobox",
        )
        cb.pack(side="left", padx=(6, 16))

        tk.Label(bar, text="Seed:", font=FONT_BOLD, fg=MUTED, bg=SURFACE).pack(side="left")
        tk.Spinbox(
            bar, from_=0, to=9999, textvariable=self.var_cmp_seed, width=7,
            bg=CARD_ALT, fg=TEXT, relief="flat", highlightbackground=BORDER,
            highlightthickness=1, font=FONT_MONO,
        ).pack(side="left", padx=(6, 16))

        tk.Label(bar, text="Steps:", font=FONT_BOLD, fg=MUTED, bg=SURFACE).pack(side="left")
        ttk.Combobox(
            bar, textvariable=self.var_cmp_steps, values=(100, 200, 250, 500),
            state="readonly", width=7, style="Dark.TCombobox",
        ).pack(side="left", padx=(6, 16))

        _style_button(
            bar,
            "Run Side-by-Side Comparison",
            self._run_comparison,
            bg="#2563EB",
            active_bg="#1D4ED8",
            padx=14,
            pady=6,
        ).pack(side="left")

        tk.Label(
            bar,
            text="All 4 simultaneous strategies share identical random arrivals",
            font=("Segoe UI", 8),
            fg=MUTED,
            bg=SURFACE,
        ).pack(side="right")

        # Comparison table card
        self._cmp_table_card = _card(self._cmp_tab, bg=CARD, pad_x=12, pad_y=10)
        self._cmp_table_card.pack(fill="x", padx=14, pady=(0, 8))
        _section_label(self._cmp_table_card, "Strategy Performance Summary (Best in Each Column Highlighted)", bg=CARD, color=AMBER).pack(fill="x", pady=(0, 6))
        self._cmp_table_body = tk.Frame(self._cmp_table_card, bg=CARD)
        self._cmp_table_body.pack(fill="x")

        # Charts row
        charts_row = tk.Frame(self._cmp_tab, bg=BG)
        charts_row.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        left_c = _card(charts_row, bg=CARD, pad_x=12, pad_y=10)
        left_c.pack(side="left", fill="both", expand=True, padx=(0, 5))
        _section_label(left_c, "Total Queue Length Over Time", bg=CARD, color=SKY).pack(fill="x", pady=(0, 4))
        self.cmp_line_canvas = tk.Canvas(left_c, bg=CARD_ALT, highlightthickness=1, highlightbackground=BORDER)
        self.cmp_line_canvas.pack(fill="both", expand=True)
        self.cmp_line_canvas.bind("<Configure>", lambda _e: self._draw_cmp_charts())

        right_c = _card(charts_row, bg=CARD, pad_x=12, pad_y=10)
        right_c.pack(side="right", fill="both", expand=True, padx=(5, 0))
        _section_label(right_c, "Composite Score (0–100) & Exits", bg=CARD, color=GREEN).pack(fill="x", pady=(0, 4))
        self.cmp_bar_canvas = tk.Canvas(right_c, bg=CARD_ALT, highlightthickness=1, highlightbackground=BORDER)
        self.cmp_bar_canvas.pack(fill="both", expand=True)
        self.cmp_bar_canvas.bind("<Configure>", lambda _e: self._draw_cmp_charts())

    # ── Actions & Simulation Loop ────────────────────────────────────────────
    def _read_config(self) -> SimulationConfig:
        cfg = SimulationConfig(
            strategy=self.var_strategy.get(),
            scenario=self.var_scenario.get(),
            seed=int(self.var_seed.get()),
            start_mode=self.var_start_mode.get(),
            alpha=float(self.var_alpha.get()),
            epsilon=float(self.var_epsilon.get()),
            initial_prob_ns=float(self.var_init_p.get()),
            phase_length=int(self.var_phase.get()),
            road_capacity=int(self.var_road_cap.get()),
            b_queue_capacity=int(self.var_b_cap.get()),
        )
        cfg.validate()
        return cfg

    def _select_strategy(self, key: str) -> None:
        self.var_strategy.set(key)
        self._highlight_strategy_cards()
        self._apply_and_reset()

    def _highlight_strategy_cards(self) -> None:
        active = self.var_strategy.get()
        for key, box in self._strategy_btns.items():
            color = STRATEGY_SPECS[key]["color"]
            if key == active:
                box.configure(highlightbackground=color, highlightthickness=2)
                self._strategy_titles[key].configure(fg=color)
            else:
                box.configure(highlightbackground=BORDER, highlightthickness=1)
                self._strategy_titles[key].configure(fg=TEXT)
        self.lbl_strategy_desc.configure(text=STRATEGY_SPECS[active]["description"])

    def _apply_and_reset(self) -> None:
        self._pause()
        try:
            cfg = self._read_config()
        except Exception as exc:
            messagebox.showerror("Invalid Configuration", str(exc), parent=self)
            return
        self._highlight_strategy_cards()
        snap = self.engine.reset(cfg)
        self._refresh_all(snap)

    def _step_once(self) -> None:
        snap = self.engine.step()
        self._refresh_all(snap)

    def _step_many(self, n: int) -> None:
        snap = self.engine.step_many(n)
        self._refresh_all(snap)

    def _toggle_play(self) -> None:
        if self._playing:
            self._pause()
        else:
            self._playing = True
            self.btn_play.configure(text="⏸ Pause", bg=AMBER, fg="#0B1120", activebackground="#D97706")
            self._schedule_tick()

    def _pause(self) -> None:
        self._playing = False
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        self.btn_play.configure(text="▶ Play", bg="#16A34A", fg="#FFFFFF", activebackground="#15803D")

    def _schedule_tick(self) -> None:
        if not self._playing:
            return
        self._step_once()
        delay = max(60, int(self.var_speed.get()))
        self._after_id = self.after(delay, self._schedule_tick)

    def _on_close(self) -> None:
        self._pause()
        self.destroy()

    # ── UI Refresh ───────────────────────────────────────────────────────────
    def _refresh_all(self, snap: StepSnapshot | None) -> None:
        if snap is None:
            return
        # KPIs
        self._kpi_labels["step"].configure(text=f"{snap.step}")
        self._kpi_labels["exits"].configure(text=f"{snap.total_network_exits}")
        self._kpi_labels["avg_q"].configure(text=f"{snap.avg_queue_length:.2f}")
        self._kpi_labels["transfers"].configure(text=f"{snap.total_transfers}")
        self._kpi_labels["spillback"].configure(text=f"{snap.total_blocked} / {snap.spillback_events}")
        self._kpi_labels["coord"].configure(text=f"{snap.coordination_events} (+{snap.coordination_reward})")

        self.lbl_explanation.configure(text=snap.explanation)

        # Payoff matrix
        pure_set = set(snap.pure_equilibria)
        chosen = (snap.actions["A"], snap.actions["B"]) if snap.actions else None
        for i, act_a in enumerate(("NS", "EW")):
            for j, act_b in enumerate(("NS", "EW")):
                pa = snap.payoff_A[i, j]
                pb = snap.payoff_B[i, j]
                is_chosen = chosen == (act_a, act_b)
                is_ne = (act_a, act_b) in pure_set
                marker = " ★" if is_ne else ""
                bg = "#1E3A5F" if is_chosen else ("#1F2937" if is_ne else CARD_ALT)
                border = AMBER if is_chosen else (GREEN if is_ne else BORDER)
                cell = self._mat_cells[(i, j)]
                cell.configure(
                    text=f"({pa:g}, {pb:g}){marker}",
                    bg=bg,
                    fg="#FFFFFF" if is_chosen else TEXT,
                    highlightbackground=border,
                    highlightthickness=2 if (is_chosen or is_ne) else 1,
                )

        eq_str = ", ".join(f"({a},{b})" for a, b in snap.pure_equilibria) or "None"
        mx = snap.mixed_result
        if mx.get("interior"):
            mx_str = f"P(A=NS)={mx['p_A_NS']:.2f}, P(B=NS)={mx['p_B_NS']:.2f}"
        else:
            mx_str = f"No interior ({mx.get('type', 'none')})"
        seq = snap.sequential_result
        seq_str = f"{seq['outcome']} ({seq['payoff_A']:g}, {seq['payoff_B']:g})"
        self.lbl_gt_summary.configure(
            text=(
                f"★ Pure NE : {eq_str}\n"
                f"  Mixed NE: {mx_str}\n"
                f"  Seq (BI): {seq_str}"
            )
        )

        self._draw_beliefs(snap)
        self._draw_traffic(snap)
        self._draw_trend()

    def _draw_beliefs(self, snap: StepSnapshot) -> None:
        c = self.belief_canvas
        c.delete("all")
        w = max(280, c.winfo_width() or 320)

        beliefs = snap.beliefs_after or snap.beliefs_before
        if beliefs is None:
            c.create_text(
                w / 2, 46,
                text="Belief tracking is active in the 'Beliefs' strategy.\nSelect Beliefs to watch A & B learn over time.",
                fill=MUTED,
                font=("Segoe UI", 8),
                justify="center",
            )
            self.lbl_expected.configure(text="")
            return

        rows = [
            ("A believes B plays NS", beliefs["A"]["NS"], VIOLET, 12),
            ("B believes A plays NS", beliefs["B"]["NS"], SKY, 56),
        ]
        bar_x1, bar_x2 = 8, w - 10
        bar_w = max(80, bar_x2 - bar_x1)
        for label, p_ns, col, y in rows:
            c.create_text(bar_x1, y, text=label, fill=TEXT, font=("Segoe UI", 8, "bold"), anchor="w")
            c.create_text(
                bar_x2, y,
                text=f"NS {p_ns * 100:.1f}%  |  EW {(1 - p_ns) * 100:.1f}%",
                fill=MUTED,
                font=("Consolas", 8),
                anchor="e",
            )
            c.create_rectangle(bar_x1, y + 12, bar_x2, y + 28, fill=CARD_ALT, outline=BORDER)
            split = bar_x1 + bar_w * max(0.0, min(1.0, p_ns))
            c.create_rectangle(bar_x1 + 1, y + 13, max(bar_x1 + 1, split), y + 27, fill=col, outline="")

        if snap.expected_payoffs is not None:
            va = snap.expected_payoffs["A"]
            vb = snap.expected_payoffs["B"]
            self.lbl_expected.configure(
                text=(
                    f"Pre-step E[u]:  A(NS={va['NS']:.2f}, EW={va['EW']:.2f})  |  "
                    f"B(NS={vb['NS']:.2f}, EW={vb['EW']:.2f})"
                )
            )
        else:
            self.lbl_expected.configure(text="")

    def _draw_cars(
        self, c: tk.Canvas, count: int, x: float, y: float, dx: float, dy: float,
        cw: float, ch: float, color: str, max_draw: int = 8,
    ) -> None:
        shown = min(count, max_draw)
        for i in range(shown):
            cx = x + i * dx
            cy = y + i * dy
            c.create_rectangle(
                cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2,
                fill=color, outline="#0B1120", width=1,
            )

    def _draw_light(self, c: tk.Canvas, x: float, y: float, is_green: bool, label: str) -> None:
        col = GREEN if is_green else RED
        glow = GREEN_DARK if is_green else RED_DARK
        c.create_oval(x - 13, y - 13, x + 13, y + 13, fill=glow, outline=col, width=2)
        c.create_oval(x - 6, y - 6, x + 6, y + 6, fill=col, outline="#FFFFFF", width=1)
        c.create_text(x, y + 20, text=label, fill=col, font=("Consolas", 7, "bold"))

    def _draw_traffic(self, snap: StepSnapshot | None) -> None:
        if snap is None:
            return
        c = self.traffic_canvas
        c.delete("all")
        w = max(460, c.winfo_width() or 600)
        h = max(440, c.winfo_height() or 560)

        st = snap.post_state
        actions = snap.actions
        info = snap.info
        arrivals = snap.arrivals

        cx = w / 2
        ay = h * 0.28
        by = h * 0.72
        rw = min(84, max(62, w * 0.13))
        rh = rw

        # Status banners
        if info and info.get("coordination_events", 0) > 0:
            _draw_rounded(c, 16, 12, w - 16, 42, 8, fill=AMBER_DARK, outline=AMBER, width=1.6)
            c.create_text(
                cx, 27,
                text="⚡ GREEN WAVE COORDINATION (+4)  —  Both chose NS with active NS flow",
                fill="#FDE68A", font=FONT_BOLD,
            )
        elif info and info.get("blocked", 0) > 0:
            blk = info["blocked"]
            _draw_rounded(c, 16, 12, w - 16, 42, 8, fill=RED_DARK, outline=RED, width=1.6)
            c.create_text(
                cx, 27,
                text=f"⚠ SPILLBACK AT A  —  {blk} vehicle(s) blocked on full road (-{blk * 2} penalty)",
                fill="#FECACA", font=FONT_BOLD,
            )
        else:
            cfg = self.engine.config
            mode_txt = f"{STRATEGY_SPECS[cfg.strategy]['label']}  •  {cfg.scenario}  •  Seed {cfg.seed}"
            c.create_text(cx, 24, text=mode_txt, fill=MUTED, font=FONT_BOLD)

        # Roads
        # Vertical NS corridor
        c.create_rectangle(cx - rw / 2, 54, cx + rw / 2, h - 22, fill=ROAD, outline="")
        # Connecting road highlight
        occ = st["road_occupancy"]
        cap = st["road_capacity"]
        ratio = occ / cap if cap > 0 else 0.0
        conn_outline = GREEN if ratio < 0.5 else (AMBER if ratio < 0.99 else RED)
        if info and info.get("coordination_events", 0) > 0:
            conn_outline = AMBER
        c.create_rectangle(
            cx - rw / 2, ay + rh / 2, cx + rw / 2, by - rh / 2,
            fill="#172033", outline=conn_outline, width=2.4,
        )
        # Horizontal EW roads
        c.create_rectangle(24, ay - rh / 2, w - 24, ay + rh / 2, fill=ROAD, outline="")
        c.create_rectangle(24, by - rh / 2, w - 24, by + rh / 2, fill=ROAD, outline="")

        # Lane dashed dividers
        c.create_line(cx, 58, cx, h - 26, fill=LANE_LINE, dash=(6, 6))
        c.create_line(30, ay, w - 30, ay, fill=LANE_LINE, dash=(6, 6))
        c.create_line(30, by, w - 30, by, fill=LANE_LINE, dash=(6, 6))

        # Intersection boxes
        for y, title in ((ay, "A"), (by, "B")):
            act = actions[title] if actions else None
            box_col = "#38BDF8" if title == "A" else "#A78BFA"
            c.create_rectangle(
                cx - rw / 2, y - rh / 2, cx + rw / 2, y + rh / 2,
                fill="#273449", outline=box_col, width=2,
            )
            c.create_text(cx, y - 6, text=f"INT {title}", fill=TEXT, font=("Segoe UI", 10, "bold"))
            sub = f"Active: {act}" if act else "Ready"
            sub_col = GREEN if act else MUTED
            c.create_text(cx, y + 12, text=sub, fill=sub_col, font=("Consolas", 8, "bold"))

            # Traffic lights
            is_ns = (act == "NS") if act else False
            is_ew = (act == "EW") if act else False
            self._draw_light(c, cx + rw / 2 + 24, y - rh / 2 - 20, is_ns, "NS")
            self._draw_light(c, cx - rw / 2 - 24, y + rh / 2 + 16, is_ew, "EW")

        # Draw queues
        # A.NS (above A)
        self._draw_cars(c, st["A"]["NS"], cx - 14, ay - rh / 2 - 14, 0, -14, 16, 9, "#38BDF8", max_draw=5)
        self._draw_cars(c, max(0, st["A"]["NS"] - 5), cx + 14, ay - rh / 2 - 14, 0, -14, 16, 9, "#38BDF8", max_draw=5)
        # A.EW (left of A)
        self._draw_cars(c, st["A"]["EW"], cx - rw / 2 - 16, ay - 12, -16, 0, 11, 14, "#14B8A6", max_draw=8)
        # B.NS (inside upper approach of B, capped visually)
        self._draw_cars(c, st["B"]["NS"], cx - 14, by - rh / 2 - 12, 0, -13, 16, 9, "#A78BFA", max_draw=5)
        self._draw_cars(c, max(0, st["B"]["NS"] - 5), cx + 14, by - rh / 2 - 12, 0, -13, 16, 9, "#A78BFA", max_draw=5)
        # B.EW (left of B)
        self._draw_cars(c, st["B"]["EW"], cx - rw / 2 - 16, by - 12, -16, 0, 11, 14, "#14B8A6", max_draw=8)

        # Connecting road cars (centered in corridor)
        conn_mid = (ay + by) / 2
        self._draw_cars(c, occ, cx, conn_mid - 20, 0, 14, 24, 9, conn_outline, max_draw=6)

        # Queue count badges
        def badge(bx, by_, text, col):
            _draw_rounded(c, bx - 46, by_ - 13, bx + 46, by_ + 13, 6, fill="#0B1120", outline=col, width=1.2)
            c.create_text(bx, by_, text=text, fill=TEXT, font=("Consolas", 8, "bold"))

        badge(cx - rw / 2 - 58, ay - rh / 2 - 22, f"A.NS: {st['A']['NS']}", "#38BDF8")
        badge(78, ay - rh / 2 - 20, f"A.EW: {st['A']['EW']}", "#14B8A6")
        badge(cx - rw / 2 - 58, by - rh / 2 - 22, f"B.NS: {st['B']['NS']}/{st['B_queue_capacity']}", "#A78BFA")
        badge(78, by - rh / 2 - 20, f"B.EW: {st['B']['EW']}", "#14B8A6")

        # Connecting road gauge panel (right of corridor)
        gx = cx + rw / 2 + 18
        gw = min(155, max(116, w - gx - 16))
        _draw_rounded(c, gx, conn_mid - 42, gx + gw, conn_mid + 42, 8, fill=CARD, outline=conn_outline, width=1.5)
        c.create_text(gx + gw / 2, conn_mid - 26, text="CONNECTING ROAD", fill=conn_outline, font=("Segoe UI", 7, "bold"))
        c.create_text(gx + gw / 2, conn_mid - 10, text=f"{occ} / {cap} cars", fill=TEXT, font=("Consolas", 9, "bold"))
        # Gauge bar
        c.create_rectangle(gx + 12, conn_mid + 4, gx + gw - 12, conn_mid + 18, fill=CARD_ALT, outline=BORDER)
        fill_w = (gw - 26) * max(0.0, min(1.0, ratio))
        if fill_w > 0:
            c.create_rectangle(gx + 13, conn_mid + 5, gx + 13 + fill_w, conn_mid + 17, fill=conn_outline, outline="")
        c.create_text(gx + gw / 2, conn_mid + 30, text="One-way A → B", fill=MUTED, font=("Segoe UI", 7))

        # Direction & exit / arrival annotations
        c.create_text(cx + rw / 2 + 24, 66, text="↓ NS In", fill=MUTED, font=("Segoe UI", 8))
        c.create_text(cx, h - 11, text="↓ Network Exit (B.NS)", fill=GREEN, font=("Segoe UI", 8, "bold"))
        c.create_text(w - 72, ay + rh / 2 + 14, text="Exit (A.EW) →", fill=GREEN, font=("Segoe UI", 8, "bold"))
        c.create_text(w - 72, by + rh / 2 + 14, text="Exit (B.EW) →", fill=GREEN, font=("Segoe UI", 8, "bold"))

        if arrivals:
            c.create_text(cx - rw / 2 - 42, 66, text=f"+{arrivals['A']['NS']} arr", fill="#7DD3FC", font=("Consolas", 8))
            c.create_text(78, ay + rh / 2 + 14, text=f"+{arrivals['A']['EW']} arr", fill="#5EEAD4", font=("Consolas", 8))
            c.create_text(cx - rw / 2 - 58, by - rh / 2 - 4, text=f"+{arrivals['B']['NS']} ext", fill="#C4B5FD", font=("Consolas", 8))
            c.create_text(78, by + rh / 2 + 14, text=f"+{arrivals['B']['EW']} arr", fill="#5EEAD4", font=("Consolas", 8))

        if info:
            c.create_text(w - 72, ay - 2, text=f"✓ {info['served_A_EW']}", fill=GREEN, font=("Consolas", 9, "bold"))
            c.create_text(w - 72, by - 2, text=f"✓ {info['served_B_EW']}", fill=GREEN, font=("Consolas", 9, "bold"))
            c.create_text(cx + rw / 2 + 34, by + rh / 2 + 14, text=f"✓ {info['served_B_NS']}", fill=GREEN, font=("Consolas", 9, "bold"))
            if info["transfers"] > 0:
                c.create_text(cx, ay + rh / 2 + 16, text=f"↓ {info['transfers']} moved", fill="#7DD3FC", font=("Consolas", 8, "bold"))
            if info["received"] > 0:
                c.create_text(cx, by - rh / 2 - 48, text=f"↓ {info['received']} recv", fill="#C4B5FD", font=("Consolas", 8, "bold"))

    def _draw_trend(self) -> None:
        c = self.trend_canvas
        c.delete("all")
        w = max(220, c.winfo_width() or 320)
        h = max(110, c.winfo_height() or 138)
        pad_l, pad_r, pad_t, pad_b = 34, 10, 14, 22
        pw = max(40, w - pad_l - pad_r)
        ph = max(40, h - pad_t - pad_b)

        qh = self.engine.queue_history
        rh = self.engine.road_history
        if not qh:
            return
        max_y = max(6, max(qh), max(rh) if rh else 0)
        max_x = max(1, len(qh) - 1)

        # Grid
        for frac in (0.0, 0.5, 1.0):
            yy = pad_t + ph * (1 - frac)
            c.create_line(pad_l, yy, w - pad_r, yy, fill="#1E293B")
            c.create_text(pad_l - 5, yy, text=f"{int(round(max_y * frac))}", fill=DIM, font=("Consolas", 7), anchor="e")

        def plot_series(data, color, width=1.8):
            if len(data) < 2:
                return
            pts = []
            for idx, val in enumerate(data):
                x = pad_l + (idx / max_x) * pw
                y = pad_t + ph * (1 - val / max_y)
                pts.extend((x, y))
            c.create_line(*pts, fill=color, width=width, smooth=False)

        plot_series(qh, SKY, width=2.0)
        plot_series(rh, AMBER, width=1.5)

        c.create_text(pad_l + 4, 8, text="— Total Queue", fill=SKY, font=("Segoe UI", 7, "bold"), anchor="w")
        c.create_text(pad_l + 96, 8, text="— Road Occ.", fill=AMBER, font=("Segoe UI", 7, "bold"), anchor="w")
        c.create_text(w - pad_r, h - 10, text=f"Step {len(qh) - 1}", fill=DIM, font=("Consolas", 7), anchor="e")

    # ── Comparison Runner & Drawing ──────────────────────────────────────────
    def _run_comparison(self) -> None:
        try:
            scenario = self.var_cmp_scenario.get()
            seed = int(self.var_cmp_seed.get())
            steps = int(self.var_cmp_steps.get())
            self._compare_results = compare_strategies(
                scenario,
                seed,
                steps=steps,
                alpha=float(self.var_alpha.get()),
                epsilon=float(self.var_epsilon.get()),
                phase_length=int(self.var_phase.get()),
                road_capacity=int(self.var_road_cap.get()),
                b_queue_capacity=int(self.var_b_cap.get()),
            )
        except Exception as exc:
            messagebox.showerror("Comparison Error", str(exc), parent=self)
            return

        self._render_cmp_table()
        self._draw_cmp_charts()

    def _render_cmp_table(self) -> None:
        for w in self._cmp_table_body.winfo_children():
            w.destroy()
        results = self._compare_results
        if not results:
            return

        cols = [
            ("label", "Strategy", None),
            ("total_network_exits", "Network Exits", "max"),
            ("avg_queue_length", "Avg Queue", "min"),
            ("total_transfers", "Transfers", "max"),
            ("total_blocked", "Blocked", "min"),
            ("spillback_events", "Spillback Ev.", "min"),
            ("coordination_events", "Coord. Ev.", "max"),
            ("composite_score", "Score (0–100)", "max"),
        ]

        best_vals: dict[str, float] = {}
        for key, _hdr, mode in cols:
            if mode == "max":
                best_vals[key] = max(float(r[key]) for r in results)
            elif mode == "min":
                best_vals[key] = min(float(r[key]) for r in results)

        for c_idx, (_k, hdr, _m) in enumerate(cols):
            tk.Label(
                self._cmp_table_body, text=hdr, font=("Segoe UI", 8, "bold"),
                fg=MUTED, bg=CARD, anchor="w" if c_idx == 0 else "center",
                padx=8, pady=4,
            ).grid(row=0, column=c_idx, sticky="ew")
            self._cmp_table_body.grid_columnconfigure(c_idx, weight=2 if c_idx == 0 else 1)

        for r_idx, row in enumerate(results, start=1):
            row_bg = CARD_ALT if r_idx % 2 == 1 else "#172033"
            for c_idx, (key, _hdr, mode) in enumerate(cols):
                val = row[key]
                if key == "avg_queue_length":
                    txt = f"{val:.2f}"
                elif key == "composite_score":
                    txt = f"{val:.1f}"
                else:
                    txt = str(val)
                is_best = mode is not None and abs(float(val) - best_vals[key]) <= 1e-9
                fg = row["color"] if c_idx == 0 else (GREEN if is_best else TEXT)
                font = FONT_BOLD if (c_idx == 0 or is_best) else FONT_MONO
                tk.Label(
                    self._cmp_table_body,
                    text=txt + (" ★" if (is_best and key == "composite_score") else ""),
                    font=font,
                    fg=fg,
                    bg=row_bg,
                    anchor="w" if c_idx == 0 else "center",
                    padx=8,
                    pady=6,
                ).grid(row=r_idx, column=c_idx, sticky="ew", pady=1)

    def _draw_cmp_charts(self) -> None:
        results = self._compare_results
        if not results:
            return

        # Line chart: total queue length over time
        lc = self.cmp_line_canvas
        lc.delete("all")
        lw = max(300, lc.winfo_width() or 520)
        lh = max(200, lc.winfo_height() or 320)
        pl, pr, pt, pb = 42, 16, 30, 30
        pw, ph = max(60, lw - pl - pr), max(60, lh - pt - pb)

        max_q = max(10, max(max(r["queue_history"]) for r in results))
        n_pts = max(1, max(len(r["queue_history"]) for r in results) - 1)

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = pt + ph * (1 - frac)
            lc.create_line(pl, yy, lw - pr, yy, fill="#1E293B")
            lc.create_text(pl - 6, yy, text=f"{int(round(max_q * frac))}", fill=DIM, font=("Consolas", 7), anchor="e")

        lx = pl
        for r in results:
            lc.create_text(lx, 14, text=f"● {r['short']}", fill=r["color"], font=("Segoe UI", 8, "bold"), anchor="w")
            lx += 94
            pts = []
            for idx, val in enumerate(r["queue_history"]):
                x = pl + (idx / n_pts) * pw
                y = pt + ph * (1 - val / max_q)
                pts.extend((x, y))
            if len(pts) >= 4:
                lc.create_line(*pts, fill=r["color"], width=1.9)

        lc.create_text(pl + pw / 2, lh - 12, text="Simulation Step", fill=MUTED, font=("Segoe UI", 8))

        # Bar chart: Composite Score (0-100) + Exits label
        bc = self.cmp_bar_canvas
        bc.delete("all")
        bw = max(300, bc.winfo_width() or 520)
        bh = max(200, bc.winfo_height() or 320)
        b_pl, b_pr, b_pt, b_pb = 42, 20, 30, 44
        b_pw, b_ph = max(60, bw - b_pl - b_pr), max(60, bh - b_pt - b_pb)

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = b_pt + b_ph * (1 - frac)
            bc.create_line(b_pl, yy, bw - b_pr, yy, fill="#1E293B")
            bc.create_text(b_pl - 6, yy, text=f"{int(round(100 * frac))}", fill=DIM, font=("Consolas", 7), anchor="e")

        slot = b_pw / len(results)
        bar_w = min(68, slot * 0.56)
        for idx, r in enumerate(results):
            cx = b_pl + slot * (idx + 0.5)
            score = r["composite_score"]
            top_y = b_pt + b_ph * (1 - score / 100.0)
            bot_y = b_pt + b_ph
            bc.create_rectangle(cx - bar_w / 2, top_y, cx + bar_w / 2, bot_y, fill=r["color"], outline="")
            bc.create_text(cx, top_y - 10, text=f"{score:.1f}", fill=TEXT, font=("Consolas", 9, "bold"))
            bc.create_text(cx, bot_y + 13, text=r["short"], fill=TEXT, font=("Segoe UI", 8, "bold"))
            bc.create_text(cx, bot_y + 27, text=f"{r['total_network_exits']} exits", fill=MUTED, font=("Consolas", 7))


def launch_app() -> None:
    app = SmartTrafficGUI()
    app.mainloop()
