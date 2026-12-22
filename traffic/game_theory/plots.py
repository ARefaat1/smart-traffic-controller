"""Visualizations for all game-theory concepts in the traffic model."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from traffic.agents.agents import SimultaneousAgents
from traffic.agents.sequential import backward_induction
from traffic.environment.environment import TrafficEnvironment
from traffic.game_theory.best_response import best_responses
from traffic.game_theory.iesds import iesds
from traffic.game_theory.mixed_nash import mixed_nash
from traffic.game_theory.normal_form import ACTIONS, build_payoffs
from traffic.game_theory.pure_nash import pure_nash
from traffic.simulation.experiments import INITIAL_STATE, SCENARIOS

SHARED_EXAMPLE_STATE = {
    "A": {"NS": 6, "EW": 4},
    "B": {"NS": 2, "EW": 5},
    "road_occupancy": 2,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

DOMINANCE_EXAMPLE_STATE = {
    "A": {"NS": 6, "EW": 1},
    "B": {"NS": 5, "EW": 1},
    "road_occupancy": 0,
    "road_capacity": 6,
    "B_queue_capacity": 6,
}

GAME_THEORY_CHART_FILES = (
    "extensive_form_tree.png",
    "normal_form_pure_nash.png",
    "best_response_mixed_nash.png",
    "dominance_iesds.png",
    "beliefs_learning_dynamics.png",
    "game_theory_regimes.png",
)


def plot_extensive_form_tree(figures_dir, state=None):
    """Plot the sequential extensive-form game tree and SPNE path."""
    state = SHARED_EXAMPLE_STATE if state is None else state
    payoff_A, payoff_B = build_payoffs(state)
    result = backward_induction(payoff_A, payoff_B, first_mover="A")
    spne_A, spne_B = result["outcome"]

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    root = (1.4, 3.5)
    b_nodes = {"NS": (4.6, 5.2), "EW": (4.6, 1.8)}
    leaves = {
        ("NS", "NS"): (8.0, 6.0),
        ("NS", "EW"): (8.0, 4.4),
        ("EW", "NS"): (8.0, 2.6),
        ("EW", "EW"): (8.0, 1.0),
    }

    # Draw A -> B edges
    for a_act, b_pos in b_nodes.items():
        is_spne = a_act == spne_A
        color = "#2CA02C" if is_spne else "#7F7F7F"
        lw = 3.0 if is_spne else 1.5
        ax.plot([root[0], b_pos[0]], [root[1], b_pos[1]], color=color, lw=lw, zorder=1)
        mid_x = (root[0] + b_pos[0]) / 2 - 0.15
        mid_y = (root[1] + b_pos[1]) / 2 + (0.28 if a_act == "NS" else -0.35)
        ax.text(
            mid_x,
            mid_y,
            f"A: {a_act}",
            fontsize=10,
            fontweight="bold" if is_spne else "normal",
            color=color,
            ha="center",
        )

    # Draw B -> Leaf edges
    for a_act in ACTIONS:
        b_pos = b_nodes[a_act]
        chosen_b = result["best_responses"]["B"][a_act][0]
        for b_act in ACTIONS:
            leaf_pos = leaves[(a_act, b_act)]
            is_best_b = b_act == chosen_b
            is_spne_edge = is_best_b and (a_act == spne_A)
            if is_spne_edge:
                color, lw, ls = "#2CA02C", 3.0, "-"
            elif is_best_b:
                color, lw, ls = "#1F77B4", 2.2, "--"
            else:
                color, lw, ls = "#B0B0B0", 1.3, "-"

            ax.plot(
                [b_pos[0], leaf_pos[0]],
                [b_pos[1], leaf_pos[1]],
                color=color,
                lw=lw,
                ls=ls,
                zorder=1,
            )
            mid_x = (b_pos[0] + leaf_pos[0]) / 2
            mid_y = (b_pos[1] + leaf_pos[1]) / 2 + (0.22 if b_act == "NS" else -0.28)
            ax.text(
                mid_x,
                mid_y,
                f"B: {b_act}",
                fontsize=9.5,
                fontweight="bold" if is_best_b else "normal",
                color=color,
                ha="center",
            )

            i = ACTIONS.index(a_act)
            j = ACTIONS.index(b_act)
            ua, ub = payoff_A[i, j], payoff_B[i, j]
            box_fc = "#E8F5E9" if (a_act, b_act) == (spne_A, spne_B) else "#F7F7F7"
            box_ec = "#2CA02C" if (a_act, b_act) == (spne_A, spne_B) else "#666666"
            ax.text(
                leaf_pos[0] + 0.15,
                leaf_pos[1],
                f"({ua:.0f}, {ub:.0f})",
                fontsize=10,
                fontweight="bold" if (a_act, b_act) == (spne_A, spne_B) else "normal",
                va="center",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.35", fc=box_fc, ec=box_ec, lw=1.5),
            )

    # Draw decision nodes
    ax.scatter([root[0]], [root[1]], s=650, color="#1F77B4", zorder=3)
    ax.text(root[0], root[1], "A", color="white", fontsize=12, fontweight="bold", ha="center", va="center", zorder=4)
    for a_act, b_pos in b_nodes.items():
        ax.scatter([b_pos[0]], [b_pos[1]], s=550, color="#FF7F0E", zorder=3)
        ax.text(b_pos[0], b_pos[1], "B", color="white", fontsize=11, fontweight="bold", ha="center", va="center", zorder=4)

    ax.set_title(
        f"Extensive Form Game Tree (A Moves First) — SPNE: ({spne_A}, {spne_B}) "
        f"with Payoffs ({result['payoff_A']:.0f}, {result['payoff_B']:.0f})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.text(
        5.0,
        0.15,
        "Green solid: Subgame-Perfect Nash Equilibrium (backward induction) | Blue dashed: B's optimal response in off-path subgame",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    out_path = Path(figures_dir) / "extensive_form_tree.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_normal_form_pure_nash(figures_dir, state=None):
    """Plot the 2x2 normal-form payoff matrix, best responses, and pure Nash equilibria."""
    state = SHARED_EXAMPLE_STATE if state is None else state
    payoff_A, payoff_B = build_payoffs(state)
    eq_list = set(pure_nash(payoff_A, payoff_B))
    br = best_responses(payoff_A, payoff_B)

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    joint = payoff_A + payoff_B
    im = ax.imshow(joint, cmap="YlGnBu", alpha=0.35)

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"B: {a}" for a in ACTIONS], fontsize=11, fontweight="bold")
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"A: {a}" for a in ACTIONS], fontsize=11, fontweight="bold")
    ax.set_xlabel("Intersection B (Downstream)", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Intersection A (Upstream)", fontsize=11, fontweight="bold", labelpad=10)

    for i, act_A in enumerate(ACTIONS):
        for j, act_B in enumerate(ACTIONS):
            is_ne = (act_A, act_B) in eq_list
            is_br_A = act_A in br["A"][act_B]
            is_br_B = act_B in br["B"][act_A]

            ua_str = f"{payoff_A[i, j]:.0f}" + ("*" if is_br_A else "")
            ub_str = f"{payoff_B[i, j]:.0f}" + ("*" if is_br_B else "")
            label = f"({ua_str}, {ub_str})\nJoint: {joint[i, j]:.0f}"
            if is_ne:
                label += "\n[Pure NE]"
                rect = FancyBboxPatch(
                    (j - 0.45, i - 0.45),
                    0.9,
                    0.9,
                    boxstyle="round,pad=0.02",
                    fill=False,
                    edgecolor="#2CA02C",
                    linewidth=3.0,
                )
                ax.add_patch(rect)

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold" if is_ne else "normal",
                color="#1B5E20" if is_ne else "#111111",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Joint Payoff (u_A + u_B)", fontsize=10)
    ax.set_title(
        "Normal Form Payoff Matrix & Pure Nash Equilibria\n"
        "(* denotes best response; green border denotes Pure Nash Equilibrium)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )

    out_path = Path(figures_dir) / "normal_form_pure_nash.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_best_response_mixed_nash(figures_dir, state=None):
    """Plot best-response correspondences and mixed-strategy Nash equilibrium."""
    state = SHARED_EXAMPLE_STATE if state is None else state
    payoff_A, payoff_B = build_payoffs(state)
    mixed = mixed_nash(payoff_A, payoff_B)
    p_star = mixed["p_A_NS"]
    q_star = mixed["p_B_NS"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Left: Best-response correspondence in (p = P(A=NS), q = P(B=NS))
    # BR_A(q): A prefers NS if q > q_star, EW if q < q_star, indifferent at q = q_star
    ax1.plot([1, 1], [q_star, 1], color="#1F77B4", lw=3, label="BR_A(q): A's best response")
    ax1.plot([0, 1], [q_star, q_star], color="#1F77B4", lw=3)
    ax1.plot([0, 0], [0, q_star], color="#1F77B4", lw=3)

    # BR_B(p): B prefers NS if p > p_star, EW if p < p_star, indifferent at p = p_star
    ax1.plot([p_star, 1], [1, 1], color="#FF7F0E", lw=3, ls="--", label="BR_B(p): B's best response")
    ax1.plot([p_star, p_star], [0, 1], color="#FF7F0E", lw=3, ls="--")
    ax1.plot([0, p_star], [0, 0], color="#FF7F0E", lw=3, ls="--")

    # Mark equilibria
    ax1.scatter([p_star], [q_star], color="#D62728", s=110, zorder=5, label=f"Mixed NE (p*={p_star:.2f}, q*={q_star:.2f})")
    ax1.scatter([0, 1], [0, 1], color="#2CA02C", s=95, zorder=5, label="Pure NE (0,0) & (1,1)")

    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_xlabel("p = P(A chooses NS)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("q = P(B chooses NS)", fontsize=10.5, fontweight="bold")
    ax1.set_title("Best-Response Correspondences & Mixed NE", fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Right: Expected payoff of A vs q = P(B=NS)
    qs = np.linspace(0.0, 1.0, 100)
    eu_A_ns = qs * payoff_A[0, 0] + (1 - qs) * payoff_A[0, 1]
    eu_A_ew = qs * payoff_A[1, 0] + (1 - qs) * payoff_A[1, 1]
    ax2.plot(qs, eu_A_ns, color="#2CA02C", lw=2.5, label="E[u_A(NS, q)]")
    ax2.plot(qs, eu_A_ew, color="#9467BD", lw=2.5, label="E[u_A(EW, q)]")
    indiff_val = q_star * payoff_A[0, 0] + (1 - q_star) * payoff_A[0, 1]
    ax2.scatter([q_star], [indiff_val], color="#D62728", s=90, zorder=5, label=f"Indifference q*={q_star:.2f}")
    ax2.axvline(q_star, color="#D62728", ls=":", alpha=0.7)
    ax2.set_xlabel("q = P(B chooses NS)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Expected Payoff for A", fontsize=10.5, fontweight="bold")
    ax2.set_title("Mixed Strategy Indifference Condition (Player A)", fontsize=11, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Mixed Strategies, Best Responses & Mixed Nash Equilibrium",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = Path(figures_dir) / "best_response_mixed_nash.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dominance_iesds(figures_dir, state=None):
    """Plot Dominance & Iterated Elimination of Strictly Dominated Strategies (IESDS)."""
    state = DOMINANCE_EXAMPLE_STATE if state is None else state
    payoff_A, payoff_B = build_payoffs(state)
    iesds_res = iesds(payoff_A, payoff_B)
    elim_order = iesds_res["elimination_order"]
    surv_A = iesds_res["surviving_actions"]["A"]
    surv_B = iesds_res["surviving_actions"]["B"]

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.imshow(np.zeros((2, 2)), cmap="Greys", vmin=0, vmax=1, alpha=0.08)

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"B: {a}" for a in ACTIONS], fontsize=11, fontweight="bold")
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"A: {a}" for a in ACTIONS], fontsize=11, fontweight="bold")

    elim_lookup = {(e["player"], e["action"]): e for e in elim_order}

    for i, act_A in enumerate(ACTIONS):
        for j, act_B in enumerate(ACTIONS):
            in_surv = act_A in surv_A and act_B in surv_B
            fc = "#E8F5E9" if in_surv else "#FFEBEE"
            ec = "#2CA02C" if in_surv else "#E57373"
            rect = FancyBboxPatch(
                (j - 0.46, i - 0.46),
                0.92,
                0.92,
                boxstyle="round,pad=0.02",
                facecolor=fc,
                edgecolor=ec,
                linewidth=2.5 if in_surv else 1.5,
            )
            ax.add_patch(rect)

            note_lines = [f"({payoff_A[i, j]:.0f}, {payoff_B[i, j]:.0f})"]
            if ("A", act_A) in elim_lookup:
                e = elim_lookup[("A", act_A)]
                note_lines.append(f"Round {e['round']}:\nA.{act_A} dominated by {e['dominated_by']}")
            if ("B", act_B) in elim_lookup:
                e = elim_lookup[("B", act_B)]
                note_lines.append(f"Round {e['round']}:\nB.{act_B} dominated by {e['dominated_by']}")
            if in_surv:
                note_lines.append("[IESDS Survivor]")

            ax.text(
                j,
                i,
                "\n".join(note_lines),
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold" if in_surv else "normal",
                color="#1B5E20" if in_surv else "#B71C1C",
            )

    ax.set_title(
        "Dominance & Iterated Elimination of Strictly Dominated Strategies (IESDS)\n"
        f"State A=(6,1), B=(5,1), road=0 -> Surviving Profile: ({surv_A[0]}, {surv_B[0]})",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )

    out_path = Path(figures_dir) / "dominance_iesds.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_beliefs_learning_dynamics(figures_dir, steps=150, seed=0):
    """Plot belief trajectories of SimultaneousAgents across traffic scenarios."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)

    for ax, scenario_name in zip(axes, ("Light", "Heavy", "Uneven")):
        env = TrafficEnvironment(
            INITIAL_STATE,
            arrival_rates=dict(SCENARIOS[scenario_name]),
            seed=seed,
        )
        agents = SimultaneousAgents(alpha=0.2, initial_prob_ns=0.5, seed=seed)

        p_A_about_B = [agents.beliefs["A"]["NS"]]
        p_B_about_A = [agents.beliefs["B"]["NS"]]

        state = env.state
        for _ in range(steps):
            actions = agents.choose(state)
            next_state, _, info = env.step(actions)
            agents.observe(actions, info)
            p_A_about_B.append(agents.beliefs["A"]["NS"])
            p_B_about_A.append(agents.beliefs["B"]["NS"])
            state = next_state

        xs = np.arange(len(p_A_about_B))
        ax.plot(xs, p_A_about_B, label="A's belief P(B=NS)", color="#1F77B4", lw=2)
        ax.plot(xs, p_B_about_A, label="B's belief P(A=NS)", color="#FF7F0E", lw=2, ls="--")
        ax.set_title(f"{scenario_name} Traffic", fontsize=11, fontweight="bold")
        ax.set_xlabel("Simulation Step", fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8.5)

    axes[0].set_ylabel("Belief Probability P(Neighbour = NS)", fontsize=10.5, fontweight="bold")
    fig.suptitle(
        "Belief Evolution & Learning Dynamics Across Traffic Scenarios (alpha=0.2)",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    out_path = Path(figures_dir) / "beliefs_learning_dynamics.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_game_theory_regimes(figures_dir):
    """Plot equilibrium regimes across A.NS and A.EW queue sizes."""
    a_ns_vals = np.arange(0, 10)
    a_ew_vals = np.arange(0, 10)
    regime_grid = np.zeros((len(a_ew_vals), len(a_ns_vals)), dtype=int)

    # 0: Unique Pure NE (solved by IESDS)
    # 1: Unique Pure NE (not IESDS-solvable)
    # 2: Multiple Pure NE + Interior Mixed NE
    for r, a_ew in enumerate(a_ew_vals):
        for c, a_ns in enumerate(a_ns_vals):
            st = {
                "A": {"NS": int(a_ns), "EW": int(a_ew)},
                "B": {"NS": 2, "EW": 5},
                "road_occupancy": 2,
                "road_capacity": 6,
                "B_queue_capacity": 6,
            }
            pA, pB = build_payoffs(st)
            iesds_res = iesds(pA, pB)
            p_ne = pure_nash(pA, pB)
            m_ne = mixed_nash(pA, pB)
            if len(iesds_res["surviving_actions"]["A"]) == 1 and len(iesds_res["surviving_actions"]["B"]) == 1:
                regime_grid[r, c] = 0
            elif m_ne["interior"] and len(p_ne) > 1:
                regime_grid[r, c] = 2
            else:
                regime_grid[r, c] = 1

    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    cmap = matplotlib.colors.ListedColormap(["#54A24B", "#4C78A8", "#F58518"])
    ax.imshow(regime_grid, origin="lower", cmap=cmap, vmin=0, vmax=2, alpha=0.85)

    ax.set_xticks(a_ns_vals)
    ax.set_yticks(a_ew_vals)
    ax.set_xlabel("Intersection A North-South Queue (A.NS)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Intersection A East-West Queue (A.EW)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Strategic Regime Map Across Upstream Queue States\n"
        "(B.NS=2, B.EW=5, road_occupancy=2)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#54A24B", label="Unique Pure NE (Dominance / IESDS)"),
        Patch(facecolor="#4C78A8", label="Unique Pure NE (Best Response)"),
        Patch(facecolor="#F58518", label="Multiple Pure NE + Interior Mixed NE"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8.5, framealpha=0.95)

    out_path = Path(figures_dir) / "game_theory_regimes.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_game_theory_plots(figures_dir):
    """Generate all game-theory concept plots into *figures_dir*."""
    figures_path = Path(figures_dir)
    figures_path.mkdir(parents=True, exist_ok=True)
    return {
        "extensive_form_tree": plot_extensive_form_tree(figures_path),
        "normal_form_pure_nash": plot_normal_form_pure_nash(figures_path),
        "best_response_mixed_nash": plot_best_response_mixed_nash(figures_path),
        "dominance_iesds": plot_dominance_iesds(figures_path),
        "beliefs_learning_dynamics": plot_beliefs_learning_dynamics(figures_path),
        "game_theory_regimes": plot_game_theory_regimes(figures_path),
    }

