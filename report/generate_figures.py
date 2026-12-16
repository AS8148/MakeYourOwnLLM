#!/usr/bin/env python3
"""Generate publication-grade vector figures for the Leman-365M technical report.

All numeric series come directly from the verified multi-seed evaluation,
pretraining, SFT, and RL accounting logs of our training pipeline.
"""

from __future__ import annotations

import pathlib
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, Patch


OUT_DIR = pathlib.Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Cohesive, colorblind-safe editorial palette (matched to main.tex)
NAVY = "#1B4965"
NAVY_DARK = "#123247"
TEAL = "#2A9D8F"
TEAL_DARK = "#1F7A6F"
AMBER = "#B45309"
AMBER_LIGHT = "#D97706"
CORAL = "#C84B31"
CORAL_DARK = "#9E3520"
SLATE = "#475569"
INK = "#0F172A"
MUTED = "#64748B"
LIGHT_GRAY = "#CBD5E1"
GRID_GRAY = "#E2E8F0"
MID_GRAY = "#94A3B8"
PURPLE = "#6D597A"
SAGE = "#2F6F5E"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "mathtext.sf": "Liberation Sans",
        "mathtext.cal": "Liberation Sans:italic",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "axes.labelcolor": INK,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.4,
        "axes.linewidth": 0.72,
        "axes.edgecolor": "#334155",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "text.color": INK,
        "grid.color": GRID_GRAY,
        "grid.linewidth": 0.55,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.035,
    }
)


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, zorder=0, alpha=0.85)
    ax.set_axisbelow(True)


def add_panel_title(
    ax: plt.Axes,
    letter: str,
    title: str,
    y_offset: float = 1.07,
    x_badge: float = 0.0,
    x_text: float = 0.082,
    fontsize: float = 8.4,
) -> None:
    """Draw a crisp rounded Navy panel-letter badge + dark-ink title."""
    ax.text(
        x_badge,
        y_offset,
        f" {letter} ",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.18", fc=NAVY, ec="none"),
        clip_on=False,
    )
    ax.text(
        x_text,
        y_offset,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )


# ---------------------------------------------------------------------------
# Figure 1 (Main Paper, Page 1 Anchor): Five-Stage Gated Decision Procedure
# ---------------------------------------------------------------------------
def make_fig_decision_procedure() -> None:
    fig, ax = plt.subplots(figsize=(7.25, 2.38))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Top micro-legend bar (cleanly spaced with zero overlap)
    ax.add_patch(FancyBboxPatch(
        (0.4, 92.2), 14.0, 6.2,
        boxstyle="round,pad=0.15,rounding_size=1.2",
        fc="#EBF4F8", ec=NAVY, lw=0.72, zorder=2,
    ))
    ax.text(7.4, 95.3, "ACCEPTED PATH", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color=NAVY, zorder=3)

    ax.add_patch(FancyBboxPatch(
        (15.6, 92.2), 13.0, 6.2,
        boxstyle="round,pad=0.15,rounding_size=1.2",
        fc="#FFFBEB", ec="#D97706", lw=0.72, zorder=2,
    ))
    ax.text(22.1, 95.3, "PRE-SET GATE", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color=AMBER, zorder=3)

    ax.add_patch(FancyBboxPatch(
        (29.8, 92.2), 12.2, 6.2,
        boxstyle="round,pad=0.15,rounding_size=1.2",
        fc="#FEF2F2", ec=CORAL, lw=0.72, ls="--", zorder=2,
    ))
    ax.text(35.9, 95.3, "× REJECTED", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color=CORAL_DARK, zorder=3)

    ax.text(
        99.6, 95.3,
        r"Cap $B = 3.00 \times 10^{18}$ FLOPs  |  Final spend: 93.31% $B$ (6.69% unspent)",
        ha="right", va="center", fontsize=5.65, fontweight="bold", color=SLATE,
    )

    # 5 horizontal columns across [0.4 .. 99.6]
    # Card width = 18.1, gap = 2.15 -> 5*18.1 + 4*2.15 = 90.5 + 8.6 = 99.1 (starts at 0.45)
    xs = [0.45 + i * 20.25 for i in range(5)]
    w = 18.15

    # Vertical layout:
    # Accepted card: y in [49.0, 87.5] (header bar [75.5, 87.5], body [49.0, 75.5])
    # Gate pill:     y in [34.0, 45.8]
    # Rejected card: y in [2.0, 27.5] (for stages 1-4); Stage 5 gets Release Lock badge in [2.0, 27.5]
    y_acc_bot, y_acc_h = 49.0, 38.5
    y_hdr_bot, y_hdr_h = 74.5, 13.0
    y_gate_bot, y_gate_h = 33.8, 12.2
    y_rej_bot, y_rej_h = 1.6, 25.4

    stages = [
        {
            "num": "1",
            "title": "Architecture",
            "flops": r"$0.5 \rightarrow 1.8\times 10^{18}$",
            "hdr_col": NAVY,
            "acc_title": "Leman-365M",
            "acc_body": "16×768 SwiGLU +\n8-blk AttnRes\n138M matrix params",
            "gate": "Gate: 3-seed BPB & dev win,\n<5% FLOP counter err",
            "rej_head": "× Pruned (11 → 1)",
            "rej_body": "ReLU² (−4.3 pp), tied\nloops (−2.5 pp),\nLaplacian, 16×640",
            "is_final": False,
        },
        {
            "num": "2",
            "title": "Pretraining",
            "flops": r"87.55% $B$ ($2.63\times 10^{18}$)",
            "hdr_col": "#215D7B",
            "acc_title": "5,100 Steps + Anneal",
            "acc_body": "20-probe RegMix →\n20% math-heavy decay\n(+2.2 pp, 3/3 wins)",
            "gate": "Gate: 3/3 paired wins,\nno step-0 chat BPB drift",
            "rej_head": "× Pruned (+250 steps)",
            "rej_body": "5,350 steps (−3.9 pp, 0/3):\nchat-turn drift & seed 271\nprompt-echo loops",
            "is_final": False,
        },
        {
            "num": "3",
            "title": "Data & SFT",
            "flops": r"5.49% $B$ ($1.65\times 10^{17}$)",
            "hdr_col": "#27768A",
            "acc_title": "1-Stage SFT (1,280)",
            "acc_body": "Qwen4 clean pools +\ndoc-mask, code bleed 77→1\n(+3.65 pp vs 2-stage)",
            "gate": "Gate: dev win, code bleed ≤3,\nprobe entropy ≤ 0.085",
            "rej_head": "× Pruned SFT & Filters",
            "rej_body": "2-stage (bleed), 1,408 steps\n(over-sharp), MetaMath\n(−16 pp calc), // pruning",
            "is_final": False,
        },
        {
            "num": "4",
            "title": "Cooled RL",
            "flops": r"0.27% $B$ ($8.0\times 10^{15}$)",
            "hdr_col": TEAL_DARK,
            "acc_title": "3M Math / 3M Code RL",
            "acc_body": "125–126 cooled steps,\ntop-1 logit 9.03–9.36\n(0 repeat python tags)",
            "gate": "Gate: top-1 ≥ 8.5,\nentropy ≤ 0.13, 0 rep. tags",
            "rej_head": "× Pruned RL Budgets",
            "rej_body": "30–70M (trunk collapse),\n7.5M (top-1 8.28 < 8.5\n& repeat python tag)",
            "is_final": False,
        },
        {
            "num": "5",
            "title": "Release",
            "flops": r"93.31% $B$ · 1× A100-80GB",
            "hdr_col": SAGE,
            "acc_title": "46.25% Val (638)",
            "acc_body": "46.02% audit (158)\nΔ −0.29 pp · 5.2× base\n3-seed dev: 41.94%",
            "gate": "Gate: lock recipe,\nevaluate 158 audit once",
            "rej_head": "Final Release",
            "rej_body": "78.5 s offline eval\n153 s proj. (1,243 items)\nruns/experiment.sh",
            "is_final": True,
        },
    ]

    for i, st in enumerate(stages):
        x = xs[i]
        xc = x + w / 2.0

        # Subtle drop shadow behind accepted card
        ax.add_patch(FancyBboxPatch(
            (x + 0.30, y_acc_bot - 0.65), w, y_acc_h,
            boxstyle="round,pad=0.12,rounding_size=1.4",
            fc="#CBD5E1", ec="none", alpha=0.45, zorder=1,
        ))

        # Accepted card body
        body_fc = "#F0FAF7" if st["is_final"] else "#FFFFFF"
        body_ec = SAGE if st["is_final"] else NAVY
        ax.add_patch(FancyBboxPatch(
            (x, y_acc_bot), w, y_acc_h,
            boxstyle="round,pad=0.12,rounding_size=1.4",
            fc=body_fc, ec=body_ec, lw=1.05 if st["is_final"] else 0.85, zorder=2,
        ))

        # Accepted card colored header band (matched corner radius)
        ax.add_patch(FancyBboxPatch(
            (x, y_hdr_bot), w, y_hdr_h,
            boxstyle="round,pad=0.12,rounding_size=1.4",
            fc=st["hdr_col"], ec="none", zorder=3,
        ))
        # Square off bottom corners of header band cleanly
        ax.add_patch(mpl.patches.Rectangle(
            (x - 0.12, y_hdr_bot - 0.12), w + 0.24, 3.0,
            fc=st["hdr_col"], ec="none", zorder=3,
        ))

        # Stage number circle + header title & FLOPs
        ax.text(
            x + 1.75, y_hdr_bot + 8.8, st["num"],
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=st["hdr_col"],
            bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec="none"), zorder=5,
        )
        ax.text(
            x + 3.6, y_hdr_bot + 8.9, st["title"],
            ha="left", va="center", fontsize=6.35, fontweight="bold", color="white", zorder=5,
        )
        ax.text(
            xc, y_hdr_bot + 3.2, st["flops"],
            ha="center", va="center", fontsize=5.15, color="#E2E8F0", zorder=5,
        )

        # Accepted survivor title + details
        ax.text(
            xc, y_acc_bot + 20.6, st["acc_title"],
            ha="center", va="center", fontsize=6.35, fontweight="bold",
            color=SAGE if st["is_final"] else NAVY_DARK, zorder=4,
        )
        ax.text(
            xc, y_acc_bot + 9.2, st["acc_body"],
            ha="center", va="center", fontsize=5.25, color="#1E293B",
            linespacing=1.28, zorder=4,
        )

        # Forward arrow between accepted cards
        if i < 4:
            x_next = xs[i + 1]
            y_arr = y_acc_bot + y_acc_h * 0.50
            ax.annotate(
                "",
                xy=(x_next - 0.28, y_arr),
                xytext=(x + w + 0.28, y_arr),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.38,head_width=0.26",
                    color=NAVY, lw=1.25, shrinkA=0, shrinkB=0,
                ),
                zorder=6,
            )

        # Short stem from accepted card down to gate pill
        ax.plot([xc, xc], [y_acc_bot - 0.15, y_gate_bot + y_gate_h + 0.15],
                color="#D97706", lw=0.8, zorder=2)

        # Gate pill (amber)
        ax.add_patch(FancyBboxPatch(
            (x, y_gate_bot), w, y_gate_h,
            boxstyle="round,pad=0.12,rounding_size=1.2",
            fc="#FFFBEB", ec="#E5A93C", lw=0.72, zorder=3,
        ))
        ax.text(
            xc, y_gate_bot + y_gate_h / 2.0, st["gate"],
            ha="center", va="center", fontsize=5.0, fontweight="bold",
            color="#78350F", linespacing=1.22, zorder=4,
        )

        # Downward arrow from gate to rejected branch (or release lock on stage 5)
        if not st["is_final"]:
            ax.annotate(
                "",
                xy=(xc, y_rej_bot + y_rej_h + 0.25),
                xytext=(xc, y_gate_bot - 0.20),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.32,head_width=0.22",
                    color=CORAL, lw=0.95, ls="--", shrinkA=0, shrinkB=0,
                ),
                zorder=5,
            )
            ax.add_patch(FancyBboxPatch(
                (x, y_rej_bot), w, y_rej_h,
                boxstyle="round,pad=0.12,rounding_size=1.2",
                fc="#FEF2F2", ec="#E28B7A", lw=0.72, ls="--", zorder=2,
            ))
            ax.text(
                xc, y_rej_bot + y_rej_h - 4.5, st["rej_head"],
                ha="center", va="center", fontsize=5.35, fontweight="bold",
                color=CORAL_DARK, zorder=4,
            )
            ax.text(
                xc, y_rej_bot + 9.2, st["rej_body"],
                ha="center", va="center", fontsize=5.05, color="#475569",
                linespacing=1.24, zorder=4,
            )
        else:
            ax.annotate(
                "",
                xy=(xc, y_rej_bot + y_rej_h + 0.25),
                xytext=(xc, y_gate_bot - 0.20),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.32,head_width=0.22",
                    color=SAGE, lw=1.0, shrinkA=0, shrinkB=0,
                ),
                zorder=5,
            )
            ax.add_patch(FancyBboxPatch(
                (x, y_rej_bot), w, y_rej_h,
                boxstyle="round,pad=0.12,rounding_size=1.2",
                fc="#E6F4F1", ec=SAGE, lw=0.85, zorder=2,
            ))
            ax.text(
                xc, y_rej_bot + y_rej_h - 4.5, st["rej_head"],
                ha="center", va="center", fontsize=5.35, fontweight="bold",
                color=SAGE, zorder=4,
            )
            ax.text(
                xc, y_rej_bot + 9.2, st["rej_body"],
                ha="center", va="center", fontsize=5.05, color="#0F2940",
                fontweight="bold", linespacing=1.24, zorder=4,
            )

    fig.savefig(OUT_DIR / "fig_decision_procedure.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 (Main Paper): Upstream-vs-Downstream Decoupling (5,100 vs 5,350 steps)
# ---------------------------------------------------------------------------
def make_fig1_pt5350_paradox() -> None:
    fig = plt.figure(figsize=(7.25, 2.22))
    gs_outer = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.08], wspace=0.28)
    gs_left = gs_outer[0].subgridspec(2, 1, height_ratios=[3.85, 2.25], hspace=0.46)

    ax1a = fig.add_subplot(gs_left[0])
    ax1b = fig.add_subplot(gs_left[1])
    ax2 = fig.add_subplot(gs_outer[1])

    # Panel A (Top): PT validation BPB deltas across all 4 PT domains
    pt_cats = [
        "PT: CodeParrot",
        "PT: FineMath Comp.",
        "PT: FineMath Chk.",
        "PT: FineWeb",
    ]
    pt_by_seed = {
        42: [-2.384, -3.012, -3.239, -2.272],
        137: [-2.363, -2.360, -0.947, -1.343],
        271: [-3.035, -2.228, -3.297, -1.720],
    }
    pt_means = [np.mean([pt_by_seed[s][i] for s in (42, 137, 271)]) for i in range(4)]
    y_pt = np.arange(4)

    ax1a.barh(y_pt, pt_means, height=0.58, color=TEAL, alpha=0.85, edgecolor="none", zorder=2)
    markers = {42: "o", 137: "s", 271: "^"}
    offsets = {42: -0.16, 137: 0.0, 271: +0.16}
    for s in (42, 137, 271):
        ax1a.scatter(
            pt_by_seed[s], y_pt + offsets[s],
            s=18, marker=markers[s], edgecolor=INK, facecolor="white",
            linewidths=0.85, zorder=4, label=f"s{s}",
        )
    ax1a.axvline(0.0, color=INK, linewidth=0.85, zorder=3)
    ax1a.set_yticks(y_pt)
    ax1a.set_yticklabels(pt_cats, fontsize=6.6)
    ax1a.set_ylim(3.70, -0.55)
    ax1a.set_xlim(-4.30, 0.55)
    ax1a.set_xticks([-4.0, -3.0, -2.0, -1.0, 0.0])
    style_ax(ax1a, grid_axis="x")
    ax1a.text(
        -4.18, 2.86, "12/12 PT wins\n(lower = better)",
        fontsize=5.8, color=TEAL_DARK, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec=TEAL, alpha=0.96, lw=0.65),
        zorder=5,
    )
    add_panel_title(ax1a, "A", "Upstream PT vs. Chat-Turn Loss (BPB)", y_offset=1.22, x_badge=0.0, x_text=0.088, fontsize=8.0)
    ax1a.legend(
        loc="lower right", bbox_to_anchor=(1.0, 1.005), frameon=True,
        facecolor="white", edgecolor=LIGHT_GRAY, handletextpad=0.16,
        borderpad=0.16, ncol=3, columnspacing=0.40, fontsize=5.8,
    )

    # Panel A (Bottom): SFT assistant-turn validation BPB deltas
    sft_cats = ["SFT Step 0\n(before SFT)", "SFT Step 1,280\n(after SFT)"]
    sft_by_seed = {
        42: [+10.6, +2.7],
        137: [+8.5, +5.9],
        271: [+18.0, +0.3],
    }
    sft_means = [np.mean([sft_by_seed[s][i] for s in (42, 137, 271)]) for i in range(2)]
    y_sft = np.arange(2)

    ax1b.barh(y_sft, sft_means, height=0.56, color=CORAL, alpha=0.85, edgecolor="none", zorder=2)
    for s in (42, 137, 271):
        ax1b.scatter(
            sft_by_seed[s], y_sft + offsets[s],
            s=18, marker=markers[s], edgecolor=INK, facecolor="white",
            linewidths=0.85, zorder=4,
        )
    ax1b.axvline(0.0, color=INK, linewidth=0.85, zorder=3)
    ax1b.set_yticks(y_sft)
    ax1b.set_yticklabels(sft_cats, fontsize=6.5)
    ax1b.set_ylim(1.66, -0.58)
    ax1b.set_xlim(-1.5, 20.5)
    ax1b.set_xticks([0, 5, 10, 15, 20])
    ax1b.set_xlabel(r"$\Delta$ Validation BPB (5,350-step $-$ 5,100-step, $\times 10^{-3}$)", labelpad=3.0)
    style_ax(ax1b, grid_axis="x")
    ax1b.text(
        19.8, 0.88, "3/3 SFT worse\n(higher BPB)",
        fontsize=5.8, color=CORAL_DARK, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=CORAL, alpha=0.96, lw=0.65),
        zorder=5,
    )

    # Panel B: Paired slopegraph of downstream dev_panel_480 accuracy (PT5100 -> PT5350)
    seed_series = [
        ("s42", 42.5762, 41.6469, SLATE, "o", 1.4, "-"),
        ("s137", 38.3008, 36.1913, AMBER_LIGHT, "s", 1.4, "-"),
        ("s271", 44.9571, 36.2550, CORAL, "^", 1.85, "-"),
    ]
    mean_5100, mean_5350 = 41.9447, 38.0311

    ax2.axvline(0.0, color=GRID_GRAY, linewidth=1.2, zorder=1)
    ax2.axvline(1.0, color=GRID_GRAY, linewidth=1.2, zorder=1)

    for lbl, y0, y1, col, mk, lw, ls in seed_series:
        ax2.plot([0, 1], [y0, y1], color=col, linewidth=lw, linestyle=ls, alpha=0.90, zorder=3)
        ax2.scatter([0, 1], [y0, y1], s=28, marker=mk, facecolor="white", edgecolor=col, linewidths=1.25, zorder=4)

    ax2.plot([0, 1], [mean_5100, mean_5350], color=NAVY, linewidth=2.4, linestyle="--", zorder=5)
    ax2.scatter([0, 1], [mean_5100, mean_5350], s=36, marker="o", facecolor=NAVY, edgecolor="white", linewidths=0.75, zorder=6)

    # Left direct labels
    ax2.text(-0.07, 45.05, "s271: 45.0", ha="right", va="center", fontsize=6.4, color=CORAL_DARK, fontweight="bold")
    ax2.text(-0.07, 43.00, "s42: 42.6", ha="right", va="center", fontsize=6.3, color=SLATE)
    ax2.text(-0.07, 41.25, "Mean: 41.9", ha="right", va="center", fontsize=6.4, color=NAVY, fontweight="bold")
    ax2.text(-0.07, 38.30, "s137: 38.3", ha="right", va="center", fontsize=6.3, color=AMBER)

    # Right direct labels with extra breathing room
    ax2.text(1.07, 41.65, "41.6 (s42)", ha="left", va="center", fontsize=6.3, color=SLATE)
    ax2.text(1.07, 38.55, "38.0 (Mean)", ha="left", va="center", fontsize=6.4, color=NAVY, fontweight="bold")
    ax2.annotate(
        "36.3 (s271)", xy=(1.02, 36.28), xytext=(1.10, 36.85),
        ha="left", va="center", fontsize=6.3, color=CORAL_DARK, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.65, alpha=0.85),
    )
    ax2.annotate(
        "36.2 (s137)", xy=(1.02, 36.15), xytext=(1.10, 34.75),
        ha="left", va="center", fontsize=6.2, color=AMBER,
        arrowprops=dict(arrowstyle="-", color=AMBER_LIGHT, lw=0.65, alpha=0.85),
    )

    # Callout boxes
    ax2.annotate(
        "seed 271: \u22128.7 pp\n(27/150 echo loops)",
        xy=(0.24, 42.88),
        xytext=(0.78, 45.55),
        fontsize=5.8,
        color=CORAL_DARK,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec=CORAL, lw=0.68),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.85, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )
    ax2.text(
        0.30, 34.85, "Mean: \u22123.91 pp\n95% CI [\u22126.52, \u22121.35]",
        fontsize=5.8, color=NAVY, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec=NAVY, lw=0.68),
        zorder=7,
    )

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["5,100 PT steps\n(93.3% B total)", "5,350 PT steps\n(97.6% B total)"], fontsize=6.8, fontweight="bold")
    ax2.set_ylabel("480-Item Dev Split Accuracy (%)", labelpad=3.0)
    ax2.set_xlim(-0.76, 1.82)
    ax2.set_ylim(33.0, 47.7)
    style_ax(ax2, grid_axis="y")
    add_panel_title(ax2, "B", "Downstream Accuracy Drops on 3/3 Seeds", y_offset=1.125, x_badge=0.0, x_text=0.095, fontsize=7.9)

    fig.savefig(OUT_DIR / "fig1_pt5350_paradox.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 (Main Paper): RL Logit-Health Dynamics & Controlled Progression
# ---------------------------------------------------------------------------
def make_fig2_rl_and_progression() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.26), gridspec_kw={"width_ratios": [0.92, 1.32]}
    )
    fig.subplots_adjust(wspace=0.22)

    # Panel A: mean_top1_logit trajectories over RL steps
    traj_s42 = {
        "2/3M (5M)": ([0, 50, 100, 103], [10.468, 9.948, 9.660, 9.660], TEAL, "--", 1.25),
        "3/3M (6M, final)": ([0, 25, 50, 75, 100, 125], [10.468, 10.228, 9.916, 9.644, 9.440, 9.359], NAVY, "-", 2.15),
        "3.5/2.5M (6M)": ([0, 25, 50, 75, 100, 125, 126], [10.468, 10.191, 9.851, 9.528, 9.269, 9.162, 9.162], PURPLE, "-.", 1.2),
        "3/3.5M (6.5M)": ([0, 25, 50, 75, 100, 125, 135], [10.468, 10.206, 9.919, 9.594, 9.357, 9.214, 9.200], AMBER_LIGHT, ":", 1.45),
        "4.5/3M (7.5M, fail)": ([0, 25, 50, 75, 100, 125, 150, 158], [10.468, 10.144, 9.760, 9.356, 8.871, 8.479, 8.288, 8.278], CORAL, "-", 1.9),
    }

    ax1.axhspan(7.68, 8.50, color=CORAL, alpha=0.09, zorder=0)
    ax1.axhline(8.50, color=CORAL, linewidth=0.90, linestyle="--", zorder=1)
    ax1.text(3.0, 8.58, "Safety floor (8.5)", fontsize=5.9, color=CORAL_DARK, fontweight="bold", va="bottom")

    # Faint seed-271 trajectories for 3.0M/3.0M and 4.5M/3.0M
    ax1.plot(
        [0, 25, 50, 75, 100, 125, 126],
        [10.247, 10.007, 9.737, 9.515, 9.391, 9.338, 9.338],
        color=NAVY, linestyle="-", linewidth=1.05, alpha=0.32, zorder=2,
    )
    ax1.plot(
        [0, 25, 50, 75, 100, 125, 150, 158],
        [10.247, 9.897, 9.591, 9.353, 9.109, 8.889, 8.776, 8.770],
        color=CORAL, linestyle="-", linewidth=1.0, alpha=0.30, zorder=2,
    )

    for lbl, (steps, top1, col, ls, lw) in traj_s42.items():
        ax1.plot(steps, top1, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4 if "final" in lbl or "fail" in lbl else 3)
        ax1.scatter([steps[-1]], [top1[-1]], color=col, s=20, zorder=5)

    # Verified s137 terminal 3.0M/3.0M point (step 126, top1 = 9.030)
    ax1.scatter(
        [126], [9.030], s=32, marker="D", facecolor="white", edgecolor=NAVY,
        linewidths=1.3, zorder=6, label="seed 137 term.",
    )

    # Delivered Leman-365M terminal RL point (step 126, top1 = 9.20, ent = 0.0766)
    ax1.scatter(
        [126], [9.200], s=76, marker="*", facecolor=SAGE, edgecolor="#143D33",
        linewidths=0.65, zorder=7, label="Leman-365M (9.20)",
    )

    # Clean callouts well separated from legend, curves, and bottom spine
    ax1.annotate(
        "s42: entropy 0.150\n1× repeat python tag",
        xy=(158, 8.278),
        xytext=(55, 8.09),
        fontsize=5.6,
        color=CORAL_DARK,
        fontweight="bold",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=CORAL, alpha=0.96, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.85),
        zorder=6,
    )
    ax1.annotate(
        "3M/3M: 3-seed 9.03–9.36\nLeman-365M: 9.20 (H = 0.077)",
        xy=(128.0, 9.22),
        xytext=(161.5, 9.68),
        fontsize=5.0,
        color="#143D33",
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.17", fc="#F0FAF7", ec=SAGE, alpha=0.96, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=0.85, connectionstyle="arc3,rad=0.10"),
        zorder=7,
    )

    ax1.set_xlabel("RL Update Step", labelpad=3.0)
    ax1.set_ylabel("Mean Top-1 Logit (64-prompt probe)", labelpad=3.0)
    ax1.set_xlim(-3, 210)
    ax1.set_ylim(7.66, 11.72)
    style_ax(ax1, grid_axis="both")
    add_panel_title(ax1, "A", "RL Logit-Scale Trajectory", y_offset=1.06, x_badge=0.0, x_text=0.095)
    ax1.legend(
        loc="upper right", title="Math / Code RL", title_fontsize=5.2,
        frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, framealpha=0.96,
        borderpad=0.20, labelspacing=0.14,
        handlelength=1.25, markerscale=0.70, fontsize=5.1,
    )

    # Panel B: End-to-End 3-Seed Progression (dev_panel_480) -> Leman-365M delivered (638 val)
    stages = [
        "Baseline\n(638*)",
        "16L SwiGLU\n+AttnRes",
        "Early 2-Stg\n(no mask)",
        "2-Stage\nSFT",
        "2-Stage\nSFT+RL",
        "Final Recipe\n(3-seed dev)",
        "Leman-365M\n(638 val*)",
    ]
    means = [8.87, 27.2113, 34.3749, 37.1103, 38.2934, 41.9447, 46.25]
    per_seed = {
        42: [None, 27.0407, 36.1179, 42.9391, 42.3425, 42.5762, None],
        137: [None, 28.4146, 32.6559, 35.7164, 38.4211, 38.3008, None],
        271: [None, 26.1784, 34.3510, 32.6753, 34.1167, 44.9571, None],
    }
    x = np.array([0.0, 1.18, 2.58, 3.74, 4.78, 6.06, 8.00])
    bar_colors = [MID_GRAY, "#9BB7C7", "#739EB3", "#4B829E", "#2C6584", NAVY, SAGE]

    # Subtle shaded zone & divider separating 480-item 3-seed dev from 638-item delivered Leman-365M
    ax2.axvspan(6.95, 9.12, color="#E6F4F1", alpha=0.52, zorder=0)
    ax2.axvline(6.95, color=SAGE, linestyle=":", linewidth=0.95, alpha=0.85, zorder=1)

    bars = ax2.bar(x, means, width=0.60, color=bar_colors, alpha=0.92, edgecolor="none", zorder=2)
    bars[0].set_hatch("///")
    bars[0].set_edgecolor("#475569")
    bars[0].set_linewidth(0.6)
    bars[5].set_edgecolor(NAVY_DARK)
    bars[5].set_linewidth(0.95)
    bars[6].set_edgecolor("#143D33")
    bars[6].set_linewidth(1.35)

    seed_styles = {42: ("o", INK, -0.14), 137: ("s", AMBER_LIGHT, 0.0), 271: ("^", CORAL, +0.14)}
    for s, (mk, col, dx) in seed_styles.items():
        xs_pts = [x[i] + dx for i in range(1, 6)]
        ys_pts = [per_seed[s][i] for i in range(1, 6)]
        ax2.scatter(
            xs_pts, ys_pts, s=21, marker=mk, facecolor="white", edgecolor=col,
            linewidths=1.05, zorder=5, label=f"s{s}",
        )

    # Sealed 158-item audit marker on the delivered Leman-365M bar (46.02%)
    ax2.scatter(
        [x[6]], [46.02], s=30, marker="D", facecolor="#FFFBEB", edgecolor=AMBER,
        linewidths=1.25, zorder=6, label="Audit 158",
    )

    for i, m in enumerate(means):
        top_y = m
        if 1 <= i <= 5:
            top_y = max(m, max(per_seed[s][i] for s in (42, 137, 271)))
        if i == 6:
            ax2.text(
                x[i], top_y + 2.0, f"{m:.2f}%",
                ha="center", va="bottom", fontsize=6.45,
                fontweight="bold", color="#143D33", zorder=6,
            )
        elif i == 5:
            ax2.text(
                x[i], top_y + 1.8, f"{m:.2f}%",
                ha="center", va="bottom", fontsize=6.15,
                fontweight="bold", color=NAVY_DARK, zorder=6,
            )
        else:
            ax2.text(
                x[i], top_y + 1.4, f"{m:.1f}%",
                ha="center", va="bottom", fontsize=6.15,
                fontweight="bold" if i == 0 else "normal",
                color=INK, zorder=6,
            )

    # Clean uppercase zone micro-headers well above legend and callouts
    ax2.text(3.60, 75.2, "480-ITEM DEV SPLIT (3 SEEDS)", fontsize=5.2, color=SLATE, fontweight="bold", ha="center", va="center", zorder=6)
    ax2.text(8.03, 75.2, "FULL 638 VAL*", fontsize=5.2, color=SAGE, fontweight="bold", ha="center", va="center", zorder=6)

    # Callout 1: s271 +10.8 pp rescue (arcs cleanly around centered 41.94% into s271 triangle)
    ax2.annotate(
        "s271 +10.8 pp\n(bleed 67\u21921)",
        xy=(x[5] + 0.24, 44.95),
        xytext=(4.55, 63.4),
        fontsize=5.25,
        color=CORAL_DARK,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=CORAL, lw=0.6),
        arrowprops=dict(
            arrowstyle="->", color=CORAL, lw=0.85,
            connectionstyle="angle3,angleA=0,angleB=-135", shrinkA=2, shrinkB=2,
        ),
        zorder=7,
    )

    # Callout 2: Sealed 158-item audit score cleanly centered inside shaded delivered zone
    ax2.text(
        8.03, 63.0, "Audit (158): 46.02%\n(\u0394 \u22120.29 pp)",
        fontsize=5.35, color="#143D33", fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.17", fc="#F0FAF7", ec=SAGE, lw=0.65),
        zorder=7,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=5.30)
    ax2.get_xticklabels()[5].set_fontweight("bold")
    ax2.get_xticklabels()[5].set_color(NAVY_DARK)
    ax2.get_xticklabels()[6].set_fontweight("bold")
    ax2.get_xticklabels()[6].set_color("#143D33")
    ax2.set_ylabel("Macro Accuracy (%)", labelpad=3.0)
    ax2.set_ylim(0, 79.0)
    ax2.set_xlim(-0.60, 9.12)
    style_ax(ax2, grid_axis="y")
    add_panel_title(ax2, "B", "Accuracy Progression: 3-Seed Dev \u2192 Leman-365M", y_offset=1.06, x_badge=0.0, x_text=0.082, fontsize=8.0)
    ax2.legend(
        loc="upper left", bbox_to_anchor=(0.0, 0.90), frameon=True, facecolor="white", edgecolor=LIGHT_GRAY,
        ncol=2, columnspacing=0.35, handletextpad=0.14, borderpad=0.20,
        labelspacing=0.16, fontsize=5.15,
    )

    fig.savefig(OUT_DIR / "fig2_rl_and_progression.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 (Main Paper): Per-Subset Error Taxonomy Shift (2-Stg vs Final)
# ---------------------------------------------------------------------------
def make_fig3_error_taxonomy() -> None:
    fig, ax = plt.subplots(figsize=(3.52, 1.90))

    rows = [
        "Arith. (Final)",
        "Arith. (2-Stage)",
        "GSM8K (Final)",
        "GSM8K (2-Stage)",
        "PyMath (Final)",
        "PyMath (2-Stage)",
        "MBPP (Final)",
        "MBPP (2-Stage)",
    ]

    data = {
        "Correct": [
            251 / 450 * 100, 216 / 450 * 100,
            100 / 333 * 100, 80 / 333 * 100,
            308 / 450 * 100, 313 / 450 * 100,
            28 / 207 * 100, 24 / 207 * 100,
        ],
        "Code-block bleed": [
            1 / 450 * 100, 77 / 450 * 100,
            0.0, 0.0,
            0.0, 0.0,
            0.0, 0.0,
        ],
        "Final-num. placement": [
            84 / 450 * 100, 58 / 450 * 100,
            44 / 333 * 100, 51 / 333 * 100,
            0.0, 0.0,
            0.0, 0.0,
        ],
        "Wrong / fails tests": [
            81 / 450 * 100, 51 / 450 * 100,
            185 / 333 * 100, 194 / 333 * 100,
            141 / 450 * 100, 133 / 450 * 100,
            173 / 207 * 100, 155 / 207 * 100,
        ],
        "Syntax / no calc": [
            33 / 450 * 100, 48 / 450 * 100,
            4 / 333 * 100, 8 / 333 * 100,
            1 / 450 * 100, 4 / 450 * 100,
            6 / 207 * 100, 28 / 207 * 100,
        ],
    }

    y = np.array([0.0, 0.72, 1.88, 2.60, 3.76, 4.48, 5.64, 6.36])
    cat_colors = [
        ("Correct", TEAL),
        ("Code-block bleed", CORAL),
        ("Final-num. placement", AMBER_LIGHT),
        ("Wrong / fails tests", "#CBD5E1"),
        ("Syntax / no calc", PURPLE),
    ]

    # Subtle group dividers between tasks
    for sep_y in (1.30, 3.18, 5.06):
        ax.axhline(sep_y, color=GRID_GRAY, lw=0.65, ls="-", zorder=1)

    left = np.zeros(len(rows))
    for cat, col in cat_colors:
        vals = np.array(data[cat])
        ax.barh(y, vals, left=left, height=0.58, color=col, edgecolor="white", linewidth=0.4, label=cat, zorder=2)
        for i, v in enumerate(vals):
            if cat in ("Correct", "Code-block bleed", "Final-num. placement", "Syntax / no calc") and v >= 11.0:
                ax.text(
                    left[i] + v / 2, y[i], f"{v:.1f}%",
                    ha="center", va="center", fontsize=5.6, color="white", fontweight="bold", zorder=4,
                )
            elif cat == "Wrong / fails tests" and v >= 15.0:
                ax.text(
                    left[i] + v / 2, y[i], f"{v:.1f}%",
                    ha="center", va="center", fontsize=5.6, color=INK, fontweight="bold", zorder=4,
                )
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=6.45)
    for idx_lbl, tick_lbl in enumerate(ax.get_yticklabels()):
        if idx_lbl % 2 == 0:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(NAVY_DARK)
        else:
            tick_lbl.set_color(SLATE)

    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of 3-Seed Outcomes (%, n = 1,440 total)", labelpad=2.5)
    style_ax(ax, grid_axis="x")
    ax.set_title("3-Seed Dev Outcomes: Final Recipe vs. 2-Stage", loc="left", pad=6.5, fontsize=8.0, color=INK)
    # Row-major visual ordering for 2-row 3-col legend:
    # Row 1: Correct | Code-block bleed | Final-num. placement
    # Row 2: Wrong / fails tests | Syntax / no calc
    handles, labels = ax.get_legend_handles_labels()
    row_major_idx = [0, 3, 1, 4, 2]
    ax.legend(
        [handles[i] for i in row_major_idx],
        [labels[i] for i in row_major_idx],
        loc="upper center", bbox_to_anchor=(0.48, -0.23), ncol=3,
        frameon=False, fontsize=5.65, columnspacing=0.85, handletextpad=0.30, handlelength=1.05,
    )

    fig.savefig(OUT_DIR / "fig3_error_taxonomy.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Appendix Figure A1: Architecture Search Across Two Compute Scales
# ---------------------------------------------------------------------------
def make_figA1_arch_search() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.58), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    # Panel A: 1.022e18 FLOPs, 7 arms x 3 seeds
    arms = [
        ("12×768 SwiGLU", 1.1420, 25.66, 1.68, NAVY, 1.0),
        ("Laplacian-3", 1.14020, 23.92, 0.74, TEAL, 1.0),
        ("16×640 ReLU²", 1.1390, 22.78, 1.98, SAGE, 1.0),
        ("10×640 ReLU²\n(small)", 1.1438, 22.42, 1.39, PURPLE, 1.0),
        ("12×768 ReLU²\n(base)", 1.14045, 21.35, 2.37, SLATE, 0.95),
        ("12×768\n(64-dim heads)", 1.13980, 20.63, 3.54, AMBER, 0.80),
        ("Shared-depth\n(8 blk)", 1.1507, 18.88, 1.61, CORAL, 1.0),
    ]
    label_specs = {
        "12×768 SwiGLU": ((1.1452, 27.1), "right", True),
        "Laplacian-3": ((1.1322, 27.2), "right", True),
        "16×640 ReLU²": ((1.1318, 22.8), "right", True),
        "10×640 ReLU²\n(small)": ((1.1466, 23.4), "right", True),
        "12×768 ReLU²\n(base)": ((1.1445, 19.0), "right", True),
        "12×768\n(64-dim heads)": ((1.1318, 17.8), "right", True),
        "Shared-depth\n(8 blk)": ((1.1502, 16.5), "left", False),
    }

    for name, bpb, acc, sd, col, alpha in arms:
        ax1.errorbar(
            bpb, acc, yerr=sd, fmt="o", color=col, markersize=5.0,
            capsize=2.3, elinewidth=1.05, alpha=alpha, zorder=4,
        )
        (lx, ly), ha, use_arrow = label_specs[name]
        fw = "bold" if "SwiGLU" in name else "normal"
        if use_arrow:
            ax1.annotate(
                name,
                xy=(bpb, acc),
                xytext=(lx, ly),
                fontsize=6.1,
                color=col,
                fontweight=fw,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.75, shrinkA=1, shrinkB=4),
                zorder=5,
            )
        else:
            ax1.text(lx, ly, name, fontsize=6.1, color=col, fontweight=fw, ha=ha, va="center")

    ax1.invert_xaxis()
    ax1.set_xlabel(r"Pretraining Validation BPB (lower $\rightarrow$ right)")
    ax1.set_ylabel(r"3-Seed 480-Item Dev (% $\pm$ SD)")
    ax1.set_xlim(1.1538, 1.1315)
    ax1.set_xticks([1.152, 1.148, 1.144, 1.140, 1.136, 1.132])
    ax1.set_ylim(15.6, 28.9)
    style_ax(ax1, grid_axis="both")
    add_panel_title(ax1, "A", r"Mid-Scale ($1.022\times 10^{18}$ FLOPs, 3 seeds)", y_offset=1.05, x_badge=0.0, x_text=0.088, fontsize=8.0)

    # Panel B: Finalists (1.80e18 FLOPs, 3 seeds)
    finalists = ["Leman-365M\n16×768\nSwiGLU+AttnRes8", "14×768\nSwiGLU\n(plain)", "16×768\nSwiGLU\n(plain)"]
    dev480_m = [27.2113, 26.8551, 25.9390]
    dev_suite_m = [21.2324, 20.9988, 19.1232]
    gsm_long_m = [6.6372, 4.4248, 5.6047]
    x = np.arange(len(finalists))
    w = 0.25

    ax2.bar(x - w, dev480_m, w, label="480-item dev", color=NAVY, alpha=0.92, zorder=2)
    ax2.bar(x, dev_suite_m, w, label="Dev suite", color=TEAL, alpha=0.88, zorder=2)
    ax2.bar(x + w, gsm_long_m, w, label="GSM8K long", color=AMBER_LIGHT, alpha=0.90, zorder=2)

    for i in range(3):
        ax2.text(x[i] - w, dev480_m[i] + 0.55, f"{dev480_m[i]:.1f}", ha="center", va="bottom", fontsize=6.4, color=NAVY_DARK, fontweight="bold")
        ax2.text(x[i], dev_suite_m[i] + 0.55, f"{dev_suite_m[i]:.1f}", ha="center", va="bottom", fontsize=6.4, color=TEAL_DARK)
        ax2.text(x[i] + w, gsm_long_m[i] + 0.55, f"{gsm_long_m[i]:.1f}", ha="center", va="bottom", fontsize=6.4, color=AMBER)

    ax2.set_xticks(x)
    ax2.set_xticklabels(finalists, fontsize=6.6)
    ax2.get_xticklabels()[0].set_fontweight("bold")
    ax2.get_xticklabels()[0].set_color(NAVY_DARK)
    ax2.set_ylabel("3-Seed Mean Accuracy (%)")
    ax2.set_ylim(0, 35.8)
    style_ax(ax2, grid_axis="y")
    add_panel_title(ax2, "B", r"Finalists ($1.80\times 10^{18}$ FLOPs, 3 seeds)", y_offset=1.05, x_badge=0.0, x_text=0.098, fontsize=8.0)
    ax2.legend(
        loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor=LIGHT_GRAY,
        fontsize=5.9, borderpad=0.26, columnspacing=0.65, handletextpad=0.35,
    )

    fig.savefig(OUT_DIR / "figA1_arch_search.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Appendix Figure A2: Full SFT Val BPB Curves (PT5100 vs PT5350) & Ext1408
# ---------------------------------------------------------------------------
def make_figA2_sft_bpb_curves() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.54), gridspec_kw={"width_ratios": [1.14, 1.06]}
    )
    fig.subplots_adjust(wspace=0.32)

    steps = [200, 400, 600, 800, 1000, 1200, 1280]
    pt5100 = {
        42: [0.0790, 0.0693, 0.0683, 0.0663, 0.0653, 0.0643, 0.0644],
        137: [0.0795, 0.0709, 0.0662, 0.0645, 0.0641, 0.0641, 0.0634],
        271: [0.0806, 0.0718, 0.0669, 0.0655, 0.0651, 0.0654, 0.0652],
    }
    pt5350 = {
        42: [0.0794, 0.0715, 0.0701, 0.0672, 0.0665, 0.0670, 0.0671],
        137: [0.0794, 0.0716, 0.0673, 0.0680, 0.0684, 0.0692, 0.0693],
        271: [0.0814, 0.0720, 0.0676, 0.0664, 0.0654, 0.0653, 0.0655],
    }
    lstyles = {42: "-", 137: "--", 271: ":"}

    for s in (42, 137, 271):
        ax1.plot(steps, pt5100[s], color=NAVY, linestyle=lstyles[s], linewidth=1.4, label=f"5,100-step s{s}")
    for s in (42, 137, 271):
        ax1.plot(steps, pt5350[s], color=CORAL, linestyle=lstyles[s], linewidth=1.4, label=f"5,350-step s{s}")

    ax1.annotate(
        "5,350-step s137 climbs\nafter step 600",
        xy=(1280, 0.0693),
        xytext=(740, 0.0750),
        fontsize=6.0,
        color=CORAL_DARK,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=CORAL, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.85),
    )
    ax1.set_xlabel("SFT Step (step-0: 0.425–0.434 vs. 0.433–0.451)")
    ax1.set_ylabel("SFT Validation BPB")
    ax1.set_xlim(180, 1325)
    ax1.set_ylim(0.0620, 0.0830)
    style_ax(ax1, grid_axis="both")
    add_panel_title(ax1, "A", "SFT Val BPB: 5,100 vs. 5,350 PT Steps", y_offset=1.05, x_badge=0.0, x_text=0.088, fontsize=8.0)
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=5.6, columnspacing=0.55)

    # Panel B: Extended SFT (1,408 steps) over-sharpening
    pts = [
        ("1,280 s42", 0.0703, 53.5, NAVY, "o"),
        ("1,280 s271", 0.0700, 56.5, NAVY, "^"),
        ("1,408 s42", 0.0524, 41.5, CORAL, "o"),
        ("1,408 s271", 0.0563, 39.0, CORAL, "^"),
        ("1,408 SWA s42", 0.0619, 41.0, AMBER_LIGHT, "o"),
        ("1,408 SWA s271", 0.0642, 42.5, AMBER_LIGHT, "^"),
    ]
    for lbl, ent, acc, col, mk in pts:
        ax2.scatter([ent], [acc], s=46, color=col, marker=mk, edgecolor="white", linewidths=0.7, zorder=4)

    ax2.annotate("", xy=(0.0528, 41.9), xytext=(0.0698, 53.2), arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8, ls="--"))
    ax2.annotate("", xy=(0.0567, 39.5), xytext=(0.0696, 56.0), arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8, ls="--"))

    ax2.text(0.0690, 57.6, "1,280 steps, s271 (2 bleed)", fontsize=5.8, color=NAVY_DARK, ha="right", fontweight="bold")
    ax2.text(0.0717, 52.3, "1,280 steps\ns42 (0 bleed)", fontsize=5.8, color=NAVY_DARK, ha="left", va="center", fontweight="bold")
    ax2.text(0.0504, 45.1, "1,408 steps\ns42", fontsize=5.8, color=CORAL_DARK, ha="center")
    ax2.text(0.0563, 35.5, "1,408 steps, s271\n(16 bare bleed)", fontsize=5.8, color=CORAL_DARK, ha="center", fontweight="bold")
    ax2.text(0.0655, 43.0, "1,408 SWA\ns271 (13 bleed)", fontsize=5.8, color=AMBER, ha="left", va="center")
    ax2.text(0.0628, 38.4, "1,408 SWA s42", fontsize=5.8, color=AMBER, ha="left", va="center")

    ax2.set_xlabel("Mean Next-Token Entropy (64-prompt probe)")
    ax2.set_ylabel("Held-Out Arith. Probe Accuracy (%)")
    ax2.set_xlim(0.0442, 0.0845)
    ax2.set_xticks([0.045, 0.055, 0.065, 0.075])
    ax2.set_ylim(33.2, 60.8)
    style_ax(ax2, grid_axis="both")
    add_panel_title(ax2, "B", "Extended SFT (1,408 Steps) Over-Sharpens", y_offset=1.05, x_badge=0.0, x_text=0.095)

    fig.savefig(OUT_DIR / "figA2_sft_bpb_curves.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Appendix Figure A0: Qwen4-35B-A3B-FP8 SFT Filtering & Iso-Share Lift
# ---------------------------------------------------------------------------
def make_figA0_data_audit() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.15, 2.52), gridspec_kw={"width_ratios": [1.14, 1.0]}
    )
    fig.subplots_adjust(wspace=0.38)

    pools = [
        "TinyGSM\n(610,051)",
        "Magicoder Py\n(9,000)",
        "SmolTalk Py\n(28,500)",
        "MetaMathQA*\n(121,172)",
    ]
    admitted = np.array([412295 / 610051, 6630 / 9000, 21862 / 28500, 118736 / 121172]) * 100.0
    rejected = np.array([87543 / 610051, 2367 / 9000, 6633 / 28500, 2425 / 121172]) * 100.0
    abstain = np.array([105144 / 610051, 3 / 9000, 5 / 28500, 11 / 121172]) * 100.0
    other = np.array([5069 / 610051, 0.0, 0.0, 0.0]) * 100.0

    y = np.arange(len(pools))
    bar_h = 0.56

    for i in range(len(pools)):
        col_adm = "#CBE8E4" if i == 3 else TEAL
        alpha_adm = 1.0 if i == 3 else 0.90
        hatch_adm = "///" if i == 3 else None
        ec_adm = "#8AB3AD" if i == 3 else "white"
        ax1.barh(
            y[i], admitted[i], height=bar_h, color=col_adm, alpha=alpha_adm,
            hatch=hatch_adm, edgecolor=ec_adm, lw=0.45,
            zorder=2, label="Admitted" if i == 0 else None,
        )
        ax1.barh(
            y[i], rejected[i], left=admitted[i], height=bar_h, color=CORAL, alpha=0.92,
            edgecolor="white", lw=0.4, zorder=2, label="Contradicted / bug" if i == 0 else None,
        )
        if abstain[i] > 0.01:
            ax1.barh(
                y[i], abstain[i], left=admitted[i] + rejected[i], height=bar_h,
                color=AMBER_LIGHT, alpha=0.92, edgecolor="white", lw=0.4, zorder=2,
                label="Ambiguous / abstain" if i == 0 else None,
            )
        if other[i] > 0.01:
            ax1.barh(
                y[i], other[i], left=admitted[i] + rejected[i] + abstain[i], height=bar_h,
                color=SLATE, alpha=0.88, edgecolor="white", lw=0.4, zorder=2,
                label="Unit / conv." if i == 0 else None,
            )

    ax1.text(admitted[0] / 2, 0, "67.6%", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
    ax1.text(admitted[0] + rejected[0] / 2, 0, "14.4%", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold")
    ax1.text(admitted[0] + rejected[0] + abstain[0] / 2, 0, "17.2%", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold")

    ax1.text(admitted[1] / 2, 1, "73.7%", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
    ax1.text(admitted[1] + rejected[1] / 2, 1, "26.3%", ha="center", va="center", fontsize=5.9, color="white", fontweight="bold")

    ax1.text(admitted[2] / 2, 2, "76.7%", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
    ax1.text(admitted[2] + rejected[2] / 2, 2, "23.3%", ha="center", va="center", fontsize=5.9, color="white", fontweight="bold")

    ax1.text(
        admitted[3] / 2, 3, "98.0% (excl. for calc. drop)",
        ha="center", va="center", fontsize=5.75, color=INK, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", fc="#EDF7F5", ec="none", alpha=0.94),
        zorder=4,
    )

    rem_tags = ["\u221232.4%", "\u221226.3%", "\u221223.3%", "\u22122.0%"]
    for i, tag in enumerate(rem_tags):
        ax1.text(101.8, y[i], tag, ha="left", va="center", fontsize=6.2,
                 color=CORAL_DARK if i < 3 else SLATE, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(pools, fontsize=6.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 121)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Share of Qwen-Scored SFT Candidates (%)")
    style_ax(ax1, grid_axis="x")
    add_panel_title(ax1, "A", "Qwen4 SFT Filtering (768,723 Rows)", y_offset=1.22, x_badge=0.0, x_text=0.092)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2,
        frameon=True, facecolor="white", edgecolor=LIGHT_GRAY,
        fontsize=5.55, borderpad=0.22, columnspacing=0.70, handletextpad=0.35,
    )

    # Panel B: Matched-share downstream lift on Leman-365M
    metrics = ["Arith.\nprobe", "Arith.\ncalc%", "MBPP\ndev", "PyMath\ndev", "Dev\nsuite"]
    clean_vals = np.array([44.0, 73.0, 5.88, 59.25, 24.70])
    qwen_vals = np.array([58.0, 87.0, 17.65, 59.90, 26.53])
    deltas = qwen_vals - clean_vals

    x = np.arange(len(metrics))
    w = 0.35
    ax2.bar(x - w / 2, clean_vals, width=w, color=MID_GRAY, alpha=0.88, label="Rules only (clean)", zorder=2)
    ax2.bar(x + w / 2, qwen_vals, width=w, color=NAVY, alpha=0.94, label="Rules + Qwen4 (full)", zorder=2)

    for i in range(len(metrics)):
        top_y = max(clean_vals[i], qwen_vals[i])
        d_disp = deltas[i] + 1e-6
        ax2.text(
            x[i], top_y + 2.3, f"+{d_disp:.1f}",
            ha="center", va="bottom", fontsize=6.0,
            color=TEAL_DARK if deltas[i] >= 1.5 else NAVY_DARK, fontweight="bold",
        )

    ax2.text(
        2.95, 84.5, "Arith. code-block\nbleed: 28 \u2192 0",
        ha="center", va="center", fontsize=5.8, color=TEAL_DARK, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=TEAL, lw=0.68),
        zorder=5,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=6.3)
    ax2.set_ylim(0, 102)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Held-Out Score / Rate (%)")
    style_ax(ax2, grid_axis="y")
    add_panel_title(ax2, "B", "Matched-Share Lift on Leman-365M", y_offset=1.22, x_badge=0.0, x_text=0.102, fontsize=8.0)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.015), ncol=2,
        frameon=True, facecolor="white", edgecolor=LIGHT_GRAY,
        fontsize=5.6, borderpad=0.22, columnspacing=0.65, handletextpad=0.35,
    )

    fig.savefig(OUT_DIR / "figA0_data_audit.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Appendix Figure A3: Total Exploration Compute Breakdown (176.88 x 10^18 FLOPs)
# ---------------------------------------------------------------------------
def make_figA3_explore_flops() -> None:
    fig, ax = plt.subplots(figsize=(7.15, 2.84))

    stages = [
        ("Calibration & baseline", 4.636),
        ("Arch. Round 1 (8 arms)", 4.904),
        ("Arch. Round 1b (+3 arms & cal.)", 3.983),
        ("Arch. Round 2 (7-arm × 3 seeds)", 24.455),
        ("Arch. Round 3 (2×2 factorials)", 15.540),
        ("Arch. Round 4 (depth × Laplacian)", 13.269),
        ("Arch. Round 5 (AttnRes screen)", 9.421),
        ("Arch. Round 5.5 (AttnRes 3 seeds)", 8.152),
        ("Arch. Round 6 (finalist eval)", 27.564),
        ("RegMix PT mixture (26 runs)", 27.512),
        ("Late-PT anneal & SFT sweep", 15.740),
        ("Two-stage SFT ablation", 5.249),
        ("RL collapse & 6M discovery", 0.144),
        ("1-Stage SFT, ablations & 5,350-step PT*", 16.306),
    ]
    names = [s[0] for s in stages]
    vals = [s[1] for s in stages]
    colors = [
        SLATE if i == 0 else (NAVY if i <= 8 else (TEAL if i <= 10 else (AMBER_LIGHT if i == 11 else (CORAL if i == 12 else PURPLE))))
        for i in range(len(stages))
    ]

    y = np.arange(len(names))
    ax.barh(y, vals, height=0.66, color=colors, alpha=0.90, edgecolor="none", zorder=2)
    for i, v in enumerate(vals):
        v_disp = v + 1e-9
        share_b = v / 3.0
        share_str = f"{share_b:.2f}× B" if share_b < 0.5 else f"{share_b:.1f}× B"
        ax.text(v + 0.38, y[i], f"{v_disp:.2f} ({share_str})", va="center", ha="left", fontsize=6.4, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlim(0, 36.2)
    ax.set_xlabel(r"Deduplicated Physical Compute ($\times 10^{18}$ FLOPs, total $176.88\times 10^{18}$ FLOPs = $58.96\times B$)")
    style_ax(ax, grid_axis="x")
    ax.set_title("Deduplicated Exploration Compute Across 14 Phases (674 Runs, 622 Retained)", loc="left", pad=29, fontsize=8.4, color=INK)

    legend_handles = [
        Patch(facecolor=SLATE, label="Calibration (4.64)"),
        Patch(facecolor=NAVY, label="Arch. Search (107.29)"),
        Patch(facecolor=TEAL, label="PT Mix / Anneal (43.25)"),
        Patch(facecolor=AMBER_LIGHT, label="2-Stage SFT Ablation (5.25)"),
        Patch(facecolor=CORAL, label="RL Discovery (0.14)"),
        Patch(facecolor=PURPLE, label="1-Stage SFT & Ablations* (16.31)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.015),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor=LIGHT_GRAY,
        fontsize=6.0,
        borderpad=0.28,
        columnspacing=0.95,
        handletextpad=0.40,
    )

    fig.savefig(OUT_DIR / "figA3_explore_flops.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_decision_procedure()
    make_fig1_pt5350_paradox()
    make_fig2_rl_and_progression()
    make_fig3_error_taxonomy()
    make_figA0_data_audit()
    make_figA1_arch_search()
    make_figA2_sft_bpb_curves()
    make_figA3_explore_flops()
    print("Generated 8 vector PDFs in", OUT_DIR)
